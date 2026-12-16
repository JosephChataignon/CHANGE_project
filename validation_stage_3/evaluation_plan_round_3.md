# FRAG Evaluation plan
round 3

## Purpose

This evaluation is intended to be used in a paper. The question we're trying to answer is: does
the fine-tuning of embedding models on a dataset improve semantic search over that dataset ?
This is the same question as round 2 but with a different fine-tuning approach, using synthetic 
queries instead of same-document proximity.

## Setup

To answer this question we use the FRAG application as a search engine, and our dataset of documents
related to education science.
We will run both a quantitative evaluation with synthetic search data, and a qualitative evaluation 
by experts of the field

## I. Fine-tune embedding models

## I.A. Generate dataset

The code for synthetic data generation is ready, in `synthetic_data_gen.py`. It takes a document from
our education dataset and generates a question about it. We sample chunks the same way as the ingestion 
process did (20 sentences - 3 overlap) to get more context.
target ~100k pairs. 
Option: HOLDOUT_CSV in .env -> chunks overlapping the benchmark evaluation set (round 2) are dropped BEFORE the LLM pipeline (the overlap check costs seconds; the LLM calls cost ~20s per sample).
TODO: generate data

## I.B. Fine-tune models

Model to fine-tune: MiniLM
Scale sweep (5k / 25k / 100k) from a SINGLE training run per model: one epoch over the full
synthetic dataset, the model is saved when 5k / 25k / min(100k, available) training pairs have
been seen (checkpoints).
DONE: adapt code to load our synthetic data
New .env knobs: TRAIN_BATCH_SIZE (number of in-batch negatives - keep as large as VRAM allows),
MAX_SEQ_LENGTH (chunks are long, default 256).

## II. Quantitative evaluation

### II.A. Generate synthetic data

The code for synthetic data generation is ready, in `synthetic_data_gen.py`. It takes a document from
our education dataset and generates a question about it. We sample larger chunks (now 24 sentences
per chunk - ingestion was 20 sentences - 3 overlap) to get more context.
We do NOT export a document reference: matching a retrieved source back to the original will be done
by text overlap against the stored chunk (the `relevant_sentence` column), not by document id.
DONE: run the synthetic data script to make a few hundred samples. (done in round 2, stored in 
`/mnt/wbkolleg_dh_1/Projekt_Change_LLM/Eduscience_data/SyntheticQA/synthetic_data_qwen3-8-oct14.csv`).

### II.B. Evaluate search on synthetic data

Use the script `benchmarking.py` from validation_stage_3 (which reuses `benchmarking.py` from round 2).
Unlike round 2, the embedding model and vector database are now selected through the API call
(`embedding_model`, `vector_db_path`, `vector_db_collection`), so no server-side configuration change is
needed between runs: pass a list of configurations (see `runs.example.json`) and the script runs the
benchmark on each, one output directory per configuration (`result-<label>/`).
We take the synthetic question-document pairs, and submit the question to the FRAG search API.
We then check whether the original chunk is among the retrieved sources, and at which rank. Because
the documents returned by FRAG may be chunked differently from how we chunked them when generating
synthetic data, we match by text overlap between each retrieved source and the original
`relevant_sentence` rather than by document reference.
We chose 0.5 as the threshold for when overlap counts as the same document.
We should measure top-1, top-5 and top-10 matches. We will run this with various fine-tuned and 
non-fine-tuned models.
TODO: Fill in the configurations in `runs.example.json` (fine-tuned and non-fine-tuned models with their
vector databases) and run the benchmark on them - deduct which to use for human eval.

## III. Qualitative evaluation

### III.C. Run questionnaire through FRAG

Run all the questions through the FRAG system, save the answers to CSV. Run all 36 questions and just 2 
answers, one from system with base model, and the other with fine-tuned model. Use the best-performing 
models from quantitative analysis. Re-use code from round 1.

### III.D. Make survey

Convert the CSV of questions with answers into a LimeSurvey questionnaire.

### III.E. Run survey

Submit the survey to the experts, collect answers.
TODO: make sure limesurvey is installed and accessible from outside the University.
TODO: upload survey and test that it works
TODO: gather list of experts with André, see with Tobias if we should reward them.
TODO: send the survey link

### III.F. Analyze results

Collect results and analyze them.
