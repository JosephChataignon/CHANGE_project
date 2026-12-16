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
from transformers import pipeline, AutoTokenizer, AutoModel, AutoModelForCausalLM, TrainingArguments, TrainerCallback
from transformers import Trainer, LineByLineTextDataset, TextDataset, DataCollatorForLanguageModeling
from sentence_transformers import SentenceTransformer, losses, InputExample, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.training_args import BatchSamplers
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator, TripletEvaluator
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

import os, sys, copy, logging, random, time, csv
import nltk
from pathlib import Path
from datetime import datetime, timedelta
from tqdm import tqdm
from dotenv import load_dotenv, dotenv_values

from datasets import Dataset as HFDataset, DatasetDict, load_dataset, load_from_disk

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

# Training data source: synthetic QA pairs (validation round 3) if
# SYNTHETIC_DATA_CSV is set in the environment, otherwise the round-2
# same-document-proximity triplets.
SYNTHETIC_DATA_CSV = (config.get('SYNTHETIC_DATA_CSV') or '').strip()
use_synthetic = len(SYNTHETIC_DATA_CSV) > 0

# Set a max sequence length to avoid blowing up VRAM use.
# Round-2 triplets used 6-sentence chunks, 128 tokens was enough. Synthetic QA
# pairs contain full 24-sentence chunks: use a larger default (MAX_SEQ_LENGTH
# in the environment overrides).
max_seq_length = int(float(config.get('MAX_SEQ_LENGTH') or (256 if use_synthetic else 128)))
model.max_seq_length = max_seq_length
model.tokenizer.model_max_length = max_seq_length
logging.info(f"Using max_seq_length={max_seq_length} for model and tokenizer truncation")
#model = DistributedDataParallel(model, device_ids=[local_rank],find_unused_parameters=True)
#model.parallel_training = False


# set name where the trained model will be saved
data_source = 'syntheticQA' if use_synthetic else 'triplets'
scale_tag = '' if use_synthetic else f"-scale{config['SAMPLE_SCALE']}"
instance_name = f"{model_name.replace('/','-')}_finetuned-on_{data_set}-{data_source}{scale_tag}_{start_time}"
logging.info(f'Model loaded: {model_name}')
logging.info(model)
logging.info(f'Output (fine-tuned) model will be saved with the name: {instance_name}')
display_CUDA_info(device)


## LOAD DATASET
def build_synthetic_dataset(csv_path):
    """Load synthetic (query, chunk) pairs from csv_path and split train/dev/test. """
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ['query', 'relevant_sentence'], f'Unexpected columns in {csv_path}: {reader.fieldnames}'
        pairs = [(row['query'].strip(), row['relevant_sentence'].strip()) for row in reader]
    logging.info(f'Loaded {len(pairs)} synthetic (query, chunk) pairs from {csv_path}')

    random.shuffle(pairs)
    n_dev = max(256, len(pairs) // 20)  # ~5% dev, ~5% test
    dev_pairs, test_pairs, train_pairs = pairs[:n_dev], pairs[n_dev:2 * n_dev], pairs[2 * n_dev:]
    logging.info(f'Split: {len(train_pairs)} train / {len(dev_pairs)} dev / {len(test_pairs)} test pairs')

    return DatasetDict({
        'train': HFDataset.from_list([{'anchor': q, 'positive': c} for q, c in train_pairs]),
        'dev': HFDataset.from_list([{'anchor': q, 'positive': c} for q, c in dev_pairs]),
        'test': HFDataset.from_list([{'anchor': q, 'positive': c} for q, c in test_pairs]),
    })

logging.info(f'Loading data set: {data_set} (source: '
             f'{"synthetic QA pairs" if use_synthetic else "same-document triplets"})')
suffix = 'syntheticQA' if use_synthetic else 'triplets'
processed_dataset_dir = os.path.expanduser(
    os.path.join('~', '.cache', 'huggingface', 'datasets', f'{data_set}_{suffix}')
)
os.makedirs(processed_dataset_dir, exist_ok=True)

# Build the dataset only once (rank 0) to avoid concurrent HF cache writes that can corrupt the
# arrow files when multiple torchrun workers process the same data simultaneously.
dataset_cache_file = os.path.join(processed_dataset_dir, 'dataset_dict.json')
ready_flag = os.path.join(processed_dataset_dir, '_READY')
if dist.get_rank() == 0:
    # commented out caching to always reprocess the data
    # if not os.path.exists(dataset_cache_file):
    if use_synthetic:
        dataset = build_synthetic_dataset(SYNTHETIC_DATA_CSV)
    else:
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

if use_synthetic:
    # Synthetic QA pairs are (query, chunk) pairs with no explicit negative:
    # MultipleNegativesRankingLoss trains the query to be closest to its chunk
    # among all chunks of the batch (in-batch negatives). IMPORTANT: the
    # per-device batch size is the number of candidates in the softmax, so keep
    # TRAIN_BATCH_SIZE as large as VRAM allows; gradient accumulation does NOT
    # add negatives.
    loss = losses.MultipleNegativesRankingLoss(model=model)
    logging.info('Using MultipleNegativesRankingLoss on (query, chunk) pairs with in-batch negatives')
else:
    loss = losses.TripletLoss(
        model=model, 
        distance_metric=losses.TripletDistanceMetric.COSINE, 
        triplet_margin=0.5 # may need to tune this margin
    ).to(torch.device(f'cuda:{local_rank}'))
    logging.info('Using TripletLoss on same-document triplets')


dist.barrier()
# Create a smaller evaluator for frequent evals
eval_subset_size = 5000
eval_subset = (eval_dataset.shuffle(seed=42).select(
            range(min(eval_subset_size, len(eval_dataset)))
))
logging.info(f"Eval subset size for intermediate evals: {len(eval_subset)} (full eval set: {len(eval_dataset)})")
partial_dev_evaluator = None
if is_main_process:
    if use_synthetic:
        # The synthetic pairs carry no explicit negative (training gets its
        # negatives in-batch from the MNRL loss). To reuse the round-2
        # TripletEvaluator on dev, take the next dev pair's chunk as negative:
        # the dev pairs are a seeded shuffle, so this is a random negative.
        positives = eval_subset["positive"]
        negatives = positives[1:] + positives[:1]
        partial_dev_evaluator = TripletEvaluator(
            anchors=eval_subset["anchor"],
            positives=positives,
            negatives=negatives,
            name=f"{data_set}_subset",
            batch_size=8,
        )
    else:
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

if use_synthetic:
    # In-batch negatives: the per-device batch size is the size of the candidate
    # pool in the MNRL softmax. Make it as large as VRAM allows.
    per_device_train_batch_size = int(float(config.get('TRAIN_BATCH_SIZE') or 8))
    # With a single epoch, small training sets mean few optimizer steps
    effective_batch = per_device_train_batch_size * dist.get_world_size() * 8  # batch * gpus * grad accumulation
    est_steps_per_epoch = max(1, len(train_dataset) // effective_batch)
    eval_steps = save_steps = max(10, min(100, est_steps_per_epoch // 5))
else:
    per_device_train_batch_size = 1
    eval_steps, save_steps = 1000, 100
logging.info(f'Training with per_device_train_batch_size={per_device_train_batch_size}')
if use_synthetic:
    logging.info(f'~{est_steps_per_epoch} optimizer steps per epoch, eval/save every {eval_steps} steps')

## Round-3 scale sweep: save models at 5k / 25k / min(100k, dataset size)
threshold_saver = None
if use_synthetic:
    examples_per_step = per_device_train_batch_size * dist.get_world_size() * 8  # batch * gpus * grad accumulation

    class SampleThresholdSaver(TrainerCallback):
        """Save the model each time training has consumed a target number of examples."""
        def __init__(self, thresholds, examples_per_step, save_dir):
            self.thresholds = thresholds
            self.examples_per_step = examples_per_step
            self.save_dir = save_dir
            self.next = 0
            self.is_main = dist.get_rank() == 0
        def on_step_end(self, args, state, control, **kwargs):
            # state.global_step counts optimizer steps (after gradient accumulation)
            examples_seen = state.global_step * self.examples_per_step
            while self.next < len(self.thresholds) and examples_seen >= self.thresholds[self.next]:
                t = self.thresholds[self.next]
                path = f"{self.save_dir}_at-{t}-samples"
                if self.is_main:
                    model.save_pretrained(path)
                    logging.info(f'Saved model after {t} training samples seen to: {path}')
                self.next += 1
            return control

    # thresholds equal to the full dataset are skipped: the final save covers them
    thresholds = sorted({t for t in (5000, 25000, min(100000, len(train_dataset))) if t < len(train_dataset)})
    threshold_saver = SampleThresholdSaver(
        thresholds, examples_per_step,
        os.path.join(config['SAVED_MODELS_DIR'], instance_name))
    logging.info(f'Intermediate models will be saved when {thresholds} training samples have been seen')

# Run the training
args = SentenceTransformerTrainingArguments(
    # Required parameter:
    output_dir=os.path.join(config['SAVED_MODELS_DIR'],f'checkpoint-{instance_name}'),
    # Optional training parameters:
    num_train_epochs=1,
    per_device_train_batch_size=per_device_train_batch_size,
    per_device_eval_batch_size=per_device_train_batch_size,
    gradient_checkpointing=True, # trade computation time for memory
    gradient_checkpointing_kwargs={"use_reentrant": False},
    warmup_ratio=0.1,
    optim="adamw_bnb_8bit",
    bf16=True,
    batch_sampler=BatchSamplers.NO_DUPLICATES,  # MultipleNegativesRankingLoss benefits from no duplicates
    # Optional tracking/debugging parameters:
    eval_strategy="steps",
    eval_steps=eval_steps,
    save_strategy="steps",
    save_steps=save_steps,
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
    callbacks=[tensorboard_callback] + ([threshold_saver] if threshold_saver else []),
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