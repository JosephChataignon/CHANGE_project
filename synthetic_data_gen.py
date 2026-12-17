
import sys, logging, csv, os, re, tqdm, threading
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
    Same method as benchmarking.py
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

def run_llm_pipeline(samples, workers):
    """Run the LLM pipeline (filter -> generate -> verify) over the chunks,
    yielding successful (query, chunk) pairs."""
    if workers <= 1: # sequential processing
        for sample in tqdm.tqdm(samples, desc="Generating samples"):
            yield process_sample(sample)
    else: # parallel processing, one pipeline per worker thread
        logging.info(f"Generating samples with {workers} parallel workers")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(process_sample, sample) for sample in samples]
            for future in tqdm.tqdm(as_completed(futures), total=len(futures), desc="Generating samples"):
                try:
                    result = future.result()
                except Exception as e:
                    logging.warning(f"Worker failed on a sample, skipping it: {e}")
                    continue
                yield result

def generate_synthetic_data(target_pairs, workers=1, holdout_grams=None,
                             existing_pairs=None, on_new_pair=None):
    """Generate (query, chunk) pairs.
    Chunks overlapping the holdout set are dropped before the LLM calls.
    """
    pairs = list(existing_pairs or [])
    seen = set(pairs)
    while len(pairs) < target_pairs:
        remaining = target_pairs - len(pairs)
        attempts = int(remaining * 1.25) + 100 # estimated 20% samples don't pass filters
        if holdout_grams is not None:
            samples = load_samples(attempts + max(1000, attempts // 20))
            n_loaded = len(samples)
            samples = [s for s in samples if not is_in_holdout(s, holdout_grams)]
            logging.info(f'Holdout pre-filter: dropped {n_loaded - len(samples)} of {n_loaded} ')
        else:
            samples = load_samples(attempts)

        n_new = 0
        for result in run_llm_pipeline(samples, workers):
            if result is None:
                continue  # LLM call failed or the sample was filtered out
            if len(pairs) >= target_pairs:
                continue  # batch overshoot: discard extra pairs
            if result in seen:
                continue  # duplicate pair
            pairs.append(result)
            seen.add(result)
            n_new += 1
            if on_new_pair is not None:
                on_new_pair(result)
        logging.info(f'Batch done: {n_new} new pairs (dataset now holds {len(pairs)}/{target_pairs})')
        if n_new == 0:
            logging.warning('A full batch produced no new pairs, LLM server might be down')
    return pairs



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

    # resume from existing CSV in case of training interruption
    filepath = save_path_name
    existing_pairs = []
    if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
        with open(filepath, newline='') as f:
            reader = csv.DictReader(f)
            existing_pairs = [(row['query'], row['relevant_sentence']) for row in reader]
        existing_pairs = list(dict.fromkeys(existing_pairs))  # drop duplicates, keep order
        logging.info(f"Resume: {len(existing_pairs)} pairs already in {filepath}")

    # Generate synthetic data, saving each new pair to the CSV as it is produced
    logging.info(f"Generating up to {size} pairs ({len(existing_pairs)} already present) with {workers} workers...")
    need_header = not (os.path.exists(filepath) and os.path.getsize(filepath) > 0)
    with open(filepath, 'a', newline='') as f:
        writer = csv.writer(f)
        if need_header:
            writer.writerow(['query', 'relevant_sentence'])
        def save_pair(pair):
            writer.writerow(pair)
            f.flush()
        synthetic_data = generate_synthetic_data(size, workers, holdout_grams,existing_pairs, on_new_pair=save_pair)
    logging.info(f"Finished generation in {datetime.now() - start_time}.")
    logging.info(f"The dataset now holds {len(synthetic_data)} pairs (target {size}) in: {filepath}")
