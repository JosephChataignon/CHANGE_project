
import sys, logging, csv, re, tqdm, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from dotenv import dotenv_values
from any_llm import AnyLLM

from data import get_CHANGE_data_random_samples
from logging_utils import setup_logging



# Use bigger chunks than the default (chunk_size=6) so each generated question has more
# context to be answerable from. Adjust chunk_size here if needed.
SEGMENTATION_METHOD = {"method": "sentence", "chunk_size": 24, "overlap": 3}

def load_samples(sample_size: int):
    data_storage = config['DATA_STORAGE']
    assert data_storage is not None, "DATA_STORAGE environment variable not set"
    return get_CHANGE_data_random_samples(sample_size, data_storage, segmentation_method=SEGMENTATION_METHOD)

def _initialize_llm():
    provider = config.get('llm_provider')
    api_key = config.get('llm_api_key')
    api_base = config.get('llm_api_base')
    api_base = None if api_base == '' else api_base
    
    llm = AnyLLM.create(provider, api_key=api_key, api_base=api_base)
    return llm

# One LLM client per worker thread: clients are cheap, and this avoids any
# shared-state issue when processing samples in parallel.
_thread_local = threading.local()

def _get_llm():
    if getattr(_thread_local, 'llm', None) is None:
        _thread_local.llm = _initialize_llm()
    return _thread_local.llm

def _call_to_LLM(llm, prompt):
    model_name = config.get('llm_model')
    try:
        response = llm.completion(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are an expert in text classification and question generation."},
                {"role": "user", "content": prompt}
            ],
            stream=False,
        )
        return response.choices[0].message.content
    except Exception as e:
        logging.warning(f"LLM call failed, skipping this sample: {e}")
        return None

def filter_sample(llm, sample):
    response = _call_to_LLM(llm, f"""Is the following text a paragraph of text 
    related to education science, or contain facts about education in general ?
    Answer with 'yes' or 'no' only, do not include any explanations or punctuation. 
    <TEXT_START> {sample} <TEXT_END>""")
    if response is None:
        return False
    return response.replace("'","").strip().lower() == 'yes'

def filter_queries(llm, query, sample):
    response = _call_to_LLM(llm, f"""Is the following question answerable from the text below ?
    Answer with 'yes' or 'no' only, do not include any explanations or punctuation. 
    <TEXT_START> {sample} <TEXT_END>
    <QUESTION_START> {query} <QUESTION_END>""")
    if response is None:
        return False
    return response.replace("'","").strip().lower() == 'yes'

def generate_query(llm, sample):
    response = _call_to_LLM(llm, f"""Generate a question that could be answered
    by the following text: <TEXT_START> {sample} <TEXT_END>. 
    The question must beself-contained and answerable from the text, but not overly specific. Do not include the answer in the question.
    Do not introduce facts that are not in the text. The wording should not be exactly the same as in the text, but it should be clear that the answer can be found in the text.
    Do not refer to the text as "the passage", "the text", or "this extract"; write a self-contained question that makes sense without the source being mentioned.
    Avoid yes/no questions.
    The question you generate should be placed between <QUESTION_START> and <QUESTION_END> tags.""")
    if response is None:
        return None
    try:
        return response.split('<QUESTION_START>')[1].split('<QUESTION_END>')[0].split('</QUESTION_END>')[0].strip() #in practice, llm sometimes adds a </QUESTION_END> tag
    except IndexError:
        logging.warning("Could not parse QUERY tags from LLM response, skipping this sample")
        return None

def _word_ngrams(text, n=5):
    """Same word n-gram sets as the benchmarking scripts (overlap metric)."""
    tokens = re.findall(r"\w+", text.lower(), re.UNICODE)
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}

def load_holdout_grams(holdout_csv, n=5):
    """Precompute the word n-gram set of all holdout evaluation chunks.

    The benchmark evaluation set (validation rounds 2 and 3) is generated from
    the same corpus as this training data: chunks overlapping it must be
    excluded, so that models fine-tuned on this data are never evaluated on
    chunks they trained on. Same overlap metric as the benchmarking scripts:
    word n-gram containment.
    """
    with open(holdout_csv, newline='') as f:
        holdout_chunks = [row['relevant_sentence'] for row in csv.DictReader(f)]
    holdout_grams = set()
    for chunk in holdout_chunks:
        holdout_grams |= _word_ngrams(chunk, n)
    logging.info(f'Holdout: {len(holdout_chunks)} chunks from {holdout_csv}, '
                 f'{len(holdout_grams)} distinct {n}-grams')
    return holdout_grams

def is_in_holdout(chunk, holdout_grams, containment_threshold=0.5):
    """True if the chunk overlaps the holdout set enough to count as the same
    document (same threshold as the benchmarking scripts)."""
    grams = _word_ngrams(chunk)
    return bool(grams) and len(grams & holdout_grams) / len(grams) >= containment_threshold

def process_sample(sample):
    """Full generation pipeline for one sample: relevance filter, question
    generation, answerability check. Runs entirely inside one worker thread,
    so samples can be processed in parallel (3 LLM calls per sample)."""
    llm = _get_llm()
    if not filter_sample(llm, sample):
        return None
    query = generate_query(llm, sample)
    if query is None or len(query) <= 10:
        return None
    if not filter_queries(llm, query, sample):
        return None
    return (query, sample)

def generate_synthetic_data(size, workers=1, holdout_grams=None):
    logging.info("starting to load text samples")
    if holdout_grams is not None:
        samples = load_samples(size + max(1000, size // 20))
        n_loaded = len(samples)
        samples = [s for s in samples if not is_in_holdout(s, holdout_grams)]
        logging.info(f'Holdout pre-filter: dropped {n_loaded - len(samples)} of {n_loaded} '
                     f'chunks overlapping the evaluation set')
        samples = samples[:size]
        logging.info(f'{len(samples)} chunks will go through the LLM pipeline')
    else:
        samples = load_samples(size)
    data = []
    if workers <= 1: # sequential processing
        for sample in tqdm.tqdm(samples, desc="Generating samples"):
            result = process_sample(sample)
            if result is not None:
                data.append(result)
    else: # parallel processing: 
        logging.info(f"Generating samples with {workers} parallel workers")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(process_sample, sample) for sample in samples]
            for future in tqdm.tqdm(as_completed(futures), total=len(futures), desc="Generating samples"):
                try:
                    result = future.result()
                except Exception as e:
                    logging.warning(f"Worker failed on a sample, skipping it: {e}")
                    continue
                if result is not None:
                    data.append(result)
    return data



if __name__ == "__main__":
    ## Load arguments
    try:
        size = int(sys.argv[1]) 
        save_path_name = str(sys.argv[2])
        # number of parallel workers (each runs 3 LLM calls per sample); default 4
        workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    except (IndexError, ValueError):
        print("Usage: python script.py <size> <filename> [n_workers]")
        sys.exit(1)
    ## Load environment variables
    env_file = '.env' # for interactive sessions change to the correct path
    config  = dotenv_values(env_file)
    for env_var in ['LOGS_FOLDER','llm_provider', 'llm_api_key','llm_api_base','llm_model','DATA_STORAGE']:
        assert env_var in config, f'Could not find variable {env_var} in .env file: {env_file}'

    ## Setup logging
    start_time = datetime.now()
    root_logger = logging.getLogger()
    setup_logging(config, root_logger)
    
    # Optional holdout: chunks overlapping the benchmark evaluation set
    # (HOLDOUT_CSV in .env) are excluded BEFORE generation, so models fine-tuned
    # on this data are never evaluated on chunks they trained on.
    holdout_csv = (config.get('HOLDOUT_CSV') or '').strip()
    holdout_grams = None
    if holdout_csv:
        logging.info(f"Excluding chunks overlapping the holdout evaluation set: {holdout_csv}")
        holdout_grams = load_holdout_grams(holdout_csv)

    # Generate synthetic data
    logging.info(f"Starting generation of {size} synthetic data samples with {workers} workers...")
    synthetic_data = generate_synthetic_data(size, workers, holdout_grams)
    logging.info(f"Finished generation of synthetic data samples in {datetime.now() - start_time}.")
    logging.info(f"Generated {len(synthetic_data)} out of {size} synthetic data samples (difference is due to filtering incorrect samples)")
    
    # Save to csv in (query, relevant_sentence) format
    filepath = "validation_stage_3/"+save_path_name+".csv"
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['query', 'relevant_sentence'])
        for query, sentence in synthetic_data:
            writer.writerow([query, sentence]) 
    logging.info("Saved synthetic data to csv file: " + filepath)
