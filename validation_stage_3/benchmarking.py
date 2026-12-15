# -*- coding: utf-8 -*-
"""
Quantitative evaluation of FRAG semantic search, round 3
(evaluation_plan_round_3.md, step II.B)

Same evaluation as round 2, except that the embedding model and the vector
database are now selected per API call ("embedding_model", "vector_db_path",
"vector_db_collection" parameters) instead of being configured server-side.
This lets us benchmark any number of fine-tuned and non-fine-tuned models
without touching the server.

This is a thin wrapper: all the evaluation logic (data loading, overlap
scoring, hit rates, outputs) is reused from validation_stage_2.benchmarking.
This file only defines the configurations to run and loops over them, writing
one output directory (result-<label>/) per configuration.

Usage:
    python benchmarking.py [runs.json] [n_samples]

Arguments:
    runs.json  : JSON file with the list of configurations to run (see
                 runs.example.json). If omitted, the RUNS list below is used.
    n_samples  : number of synthetic question-document pairs to evaluate per
                 configuration (default: all)

Each configuration is an object with a unique "label" (used for the output
directory name) plus the API parameters to forward, e.g.:
    {
        "label": "MiniLM-0.0001-FT",
        "embedding_model": "/home/change/finetuned-models/...",
        "vector_db_path": "data/eduscience_data_....db",
        "vector_db_collection": "documents"
    }
Non-fine-tuned models are addressed by their plain model name
(e.g. "sentence-transformers/all-MiniLM-L6-v2").
"""

import json
import logging
import os
import sys

# The reused code lives in the sibling validation_stage_2 package. Anchor the
# import to the repo root (the parent of this folder) so that the dependency
# is explicit and visible to IDEs.
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, REPO_ROOT)

from validation_stage_2.benchmarking import load_synthetic_data, run_benchmark  # noqa: E402

# One entry per (embedding model, vector database) combination to evaluate.
# Same format as the JSON file described above. Leave empty and use the JSON
# file instead if preferred.
RUNS = [
    # {
    #     "label": "MiniLM-0.0001-FT",
    #     "embedding_model": "/home/change/finetuned-models/sentence-transformers-all-MiniLM-L6-v2_finetuned-on_education-...",
    #     "vector_db_path": "data/eduscience_data_....db",
    #     "vector_db_collection": "documents",
    # },
    # {
    #     "label": "MiniLM-nonFT",
    #     "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    #     "vector_db_path": "data/eduscience_data_....db",
    #     "vector_db_collection": "documents",
    # },
]

# Fields of a run that are forwarded to the search API. Everything else
# (currently only "label") is bookkeeping.
API_FIELDS = ("embedding_model", "vector_db_path", "vector_db_collection")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s : %(message)s")
    runs_file = sys.argv[1] if len(sys.argv) > 1 else None
    n_samples = int(sys.argv[2]) if len(sys.argv) > 2 else None

    ## Load the configurations to run
    if runs_file:
        with open(runs_file) as f:
            runs = json.load(f)
        logging.info(f"Loaded {len(runs)} run configurations from {runs_file}")
    else:
        runs = RUNS
    if not runs:
        sys.exit("No run configurations: add entries to RUNS in this file "
                 "or pass a JSON file as first argument.")

    ## Load the synthetic data once, shared by all runs
    pairs = load_synthetic_data(n_samples=n_samples)
    logging.info(f"Loaded {len(pairs)} synthetic question-document pairs")

    ## One benchmark run per configuration
    for run in runs:
        label = run["label"]
        extra_payload = {field: run[field] for field in API_FIELDS if field in run}
        output_dir = os.path.join(HERE, f"result-{label}")
        logging.info(f"=== Run '{label}': {extra_payload} ===")
        try:
            run_benchmark(pairs, output_dir, extra_payload=extra_payload)
        except Exception as e:  # a broken configuration must not stop the other runs
            logging.error(f"Run '{label}' failed: {e}")
        else:
            logging.info(f"=== Run '{label}' done, results in {output_dir} ===")


if __name__ == "__main__":
    main()
