# -*- coding: utf-8 -*-
"""
Launcher file for the fine-tuning of embeddings models
"""

################################ Imports ################################
import torch
import torch.distributed as dist
#from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, IterableDataset, Dataset as TorchDataset
from sklearn.model_selection import train_test_split

import transformers
from transformers import pipeline, AutoTokenizer, AutoModel, AutoModelForCausalLM, TrainingArguments
from transformers import Trainer, LineByLineTextDataset, TextDataset, DataCollatorForLanguageModeling
from sentence_transformers import SentenceTransformer, losses, InputExample, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.training_args import BatchSamplers
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator, TripletEvaluator
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

import os, sys, copy, logging, random, time
import nltk
from pathlib import Path
from datetime import datetime, timedelta
from tqdm import tqdm
from dotenv import load_dotenv, dotenv_values

from datasets import Dataset as HFDataset, load_dataset, load_from_disk

# in interactive sessions, uncomment this line:
#sys.path.insert(0, r'/path/to/code/folder')
from logging_utils import setup_logging, display_CUDA_info, print_trainable_parameters, get_tb_callback, inference_test
from data import get_CHANGE_data, get_CHANGE_data_for_sentences
from models import load_model

################################### SETUP ######################################
## Load environment variables
env_file = '.env' # for interactive sessions change to the correct path
config  = dotenv_values(env_file)
for env_var in ['LOGS_FOLDER','SAVED_MODELS_DIR', 'HUGGINGFACE_TOKEN_FILE', 'DATA_STORAGE', 'EMBEDDING_MODEL']:
    assert env_var in config, f'Could not find variable {env_var} in .env file: {env_file}'
# extract Huggingface token
with open(config['HUGGINGFACE_TOKEN_FILE'], 'r') as file:
    hf_token = file.read().strip()
    config['HF_TOKEN'] = hf_token

## Setup logging
start_time = datetime.now()
root_logger = logging.getLogger()
transformers_logger = transformers.logging.get_logger()
setup_logging(config, root_logger, transformers_logger)

## Setup CUDA
# Increase timeout to cover long CPU preprocessing before ranks sync.
dist.init_process_group(backend='nccl', timeout=timedelta(hours=2))
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)

is_main_process = dist.get_rank() == 0

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# logs CUDA info with DEBUG level
display_CUDA_info(device)

logging.info("Setup finished, starting script\n\n")




############################### LOADING MODEL, TOKENIZER AND DATA ###############################

# get data files ("education" or "education_sample" ...)
data_set = 'education'

# Chose model (examples: "Lajavaness/bilingual-embedding-large", "sentence-transformers/all-mpnet-base-v2"...)
model_name = config['EMBEDDING_MODEL']

model = SentenceTransformer(
    model_name, 
    device=f'cuda:{local_rank}', 
    trust_remote_code=True,
    model_kwargs={'attn_implementation': 'eager'} if 'nemotron' in model_name else {}
)
# Set a max sequence length to avoid blowing up VRAM use
max_seq_length = 128
model.max_seq_length = max_seq_length
model.tokenizer.model_max_length = max_seq_length
logging.info(f"Using max_seq_length={max_seq_length} for model and tokenizer truncation")
#model = DistributedDataParallel(model, device_ids=[local_rank],find_unused_parameters=True)
#model.parallel_training = False


# set name where the trained model will be saved
instance_name = f"{model_name.replace('/','-')}_finetuned-on_{data_set}-scale{config['SAMPLE_SCALE']}_{start_time}"
logging.info(f'Model loaded: {model_name}')
logging.info(model)
logging.info(f'Output (fine-tuned) model will be saved with the name: {instance_name}')
display_CUDA_info(device)


## LOAD DATASET
logging.info(f'Loading data set: {data_set}')
processed_dataset_dir = os.path.expanduser(
    os.path.join('~', '.cache', 'huggingface', 'datasets', f'{data_set}_triplets')
)
os.makedirs(processed_dataset_dir, exist_ok=True)

# Build the dataset only once (rank 0) to avoid concurrent HF cache writes that can corrupt the
# arrow files when multiple torchrun workers process the same data simultaneously.
dataset_cache_file = os.path.join(processed_dataset_dir, 'dataset_dict.json')
ready_flag = os.path.join(processed_dataset_dir, '_READY')
if dist.get_rank() == 0:
    # commented out caching to always reprocess the data
    # if not os.path.exists(dataset_cache_file):
    dataset = get_CHANGE_data_for_sentences(data_set, config['DATA_STORAGE'], sample_scale=float(config['SAMPLE_SCALE']))
    dataset.save_to_disk(processed_dataset_dir)
    Path(ready_flag).touch()
    # 
    # else:
    #    logging.info(f'Found cached dataset at {processed_dataset_dir}, reusing it')
    #    Path(ready_flag).touch()

# Non-zero ranks wait (filesystem poll) until rank 0 finishes writing.
if dist.get_rank() != 0:
    while not os.path.exists(ready_flag):
        time.sleep(5)

# ensure all ranks wait until the dataset is available on disk
dist.barrier()
dataset = load_from_disk(processed_dataset_dir)

train_dataset = dataset["train"]
eval_dataset = dataset["dev"]
test_dataset = dataset["test"]



################################# TRAINING ########################################
logging.info("Dataset ready, prepare for training")

# for TensorBoard logging
tensorboard_callback = get_tb_callback(config,instance_name)

loss = losses.TripletLoss(
    model=model, 
    distance_metric=losses.TripletDistanceMetric.COSINE, 
    triplet_margin=0.5 # You may need to tune this margin
).to(torch.device(f'cuda:{local_rank}'))


dist.barrier()
# Create a smaller evaluator for frequent evals
eval_subset_size = 5000
eval_subset = (eval_dataset.shuffle(seed=42).select(
            range(min(eval_subset_size, len(eval_dataset)))
))
logging.info(f"Eval subset size for intermediate evals: {len(eval_subset)} (full eval set: {len(eval_dataset)})")
partial_dev_evaluator = None
if is_main_process:
    partial_dev_evaluator = TripletEvaluator(
        anchors=eval_subset["anchor"],
        positives=eval_subset["positive"],
        negatives=eval_subset["negative"],
        name=f"{data_set}_subset",
        batch_size=8,
    )
    partial_dev_evaluator(model)
    # Free memory before DDP reducer allocation
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
logging.info("Initialized loss and evaluator")

# Run the training
args = SentenceTransformerTrainingArguments(
    # Required parameter:
    output_dir=os.path.join(config['SAVED_MODELS_DIR'],f'checkpoint-{instance_name}'),
    # Optional training parameters:
    num_train_epochs=1,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_checkpointing=True, # trade computation time for memory
    gradient_checkpointing_kwargs={"use_reentrant": False},
    warmup_ratio=0.1,
    optim="adamw_bnb_8bit",
    bf16=True,
    batch_sampler=BatchSamplers.NO_DUPLICATES,  # MultipleNegativesRankingLoss benefits from no duplicates
    # Optional tracking/debugging parameters:
    eval_strategy="steps",
    eval_steps=1000,
    save_strategy="steps",
    save_steps=100,
    save_total_limit=2,
    logging_steps=100,
    gradient_accumulation_steps=8,  # Effectively same batch size but less memory
    dataloader_num_workers=0,       # Disable parallel data loading
    dataloader_pin_memory=False,    # Disable pinned memory
    dataloader_drop_last=True,      # Enable dropping last batch to avoid OOM with small batch sizes
)
trainer = SentenceTransformerTrainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    eval_dataset=eval_subset,
    loss=loss,
    evaluator=partial_dev_evaluator,
    callbacks=[tensorboard_callback],
)

logging.info(f"CUDA available: {torch.cuda.is_available()}")
logging.info(f"Current CUDA device: {torch.cuda.current_device()}")
logging.info(f"Device count: {torch.cuda.device_count()}")

display_CUDA_info(device)
train_start_time = datetime.now()
logging.info(f"{train_start_time} - Starting training")
try:
    trainer.train()
    train_end_time = datetime.now()
    logging.info(f"{train_end_time} - Training finished !")
    display_CUDA_info(device)
except Exception as e:
    train_end_time = datetime.now()
    logging.error(f"{train_end_time} - Training failed")
    logging.info(f"Time spent until training starts: {train_start_time - start_time}")
    logging.info(f"Time spent on training: {train_end_time - train_start_time}")
    display_CUDA_info(device)
    raise

# log some of the time spent
logging.info(f"Time spent until training starts: {train_start_time - start_time}")
logging.info(f"Time spent on training: {train_end_time - train_start_time}")

# Save the fine-tuned model
dist.barrier()
if is_main_process:
    model.save_pretrained(f"{config['SAVED_MODELS_DIR']}/{instance_name}")
    logging.info(f"model saved at {config['SAVED_MODELS_DIR']}/{instance_name}")
dist.barrier()

if is_main_process:
    logging.info("Running final evaluation on dev subset")
    partial_dev_evaluator(model)
dist.barrier()