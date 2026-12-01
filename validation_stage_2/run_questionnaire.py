# -*- coding: utf-8 -*-
"""
(Evaluation round 2, step III.C)

Run the 36-question test battery (the same one as validation_stage_1) through
the FRAG chat API and save the answers to an Excel file, one file per server
configuration.

The embedding model is NOT selected through the API: it is configured
server-side (ragchange/config/local.yaml on dhserver02). So the workflow is:

  1. Make sure the server runs the fine-tuned model, then run:
        python run_questionnaire.py MiniLM-0.1-FT
  2. Change the model on the server to the base (non-fine-tuned) model,
     restart the service, then run:
        python run_questionnaire.py MiniLM-nonFT

This is a thin wrapper: everything is reused from validation_stage_1
(validate_questions from run_benchmark_questions.py, load_test_batterie and
query_frag_api from utils.py). Progress is saved after every question and an
interrupted run resumes automatically from the existing output file.
"""

import os
import sys
import pandas as pd

# The reused code lives one folder up, in the sibling validation_stage_1
# package. Anchor the import to the repo root (the parent of this folder) so
# that the dependency is explicit and visible to IDEs.
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, REPO_ROOT)

from validation_stage_1.utils import load_test_batterie                    # noqa: E402
from validation_stage_1.run_benchmark_questions import validate_questions  # noqa: E402

N_RESULTS = 12  # same setting as validation stage 1 (use_docs=12)
QUERY_AUGMENTATION = True  # the server-side query augmentation must be ON for this evaluation
OUTPUT_TEMPLATE = os.path.join(HERE, 'Testbatterie_FRAG_Rel&Val_with_LLM_response_{label}.xlsx')


def main():
    if len(sys.argv) != 2:
        sys.exit(f"Usage: python {sys.argv[0]} <config_label>\n"
                 f"The label goes into the output file name and identifies the "
                 f"server configuration (embedding model) used for the run.")

    label = sys.argv[1]
    output_file = OUTPUT_TEMPLATE.format(label=label)

    # Resume from the existing output file if there is one
    if os.path.exists(output_file):
        print(f"Found existing output file '{output_file}', resuming it.")
        df = pd.read_excel(output_file)
    else:
        df = load_test_batterie(os.path.join(REPO_ROOT, 'validation_stage_1',
                                              'Testbatterie_FRAG_Rel&Val.xlsx'))
        print(f"Loaded {len(df)} questions for validation.")

    df = validate_questions(df, responder='frag_api', use_docs=N_RESULTS,
                            output_file=output_file,
                            query_augmentation=QUERY_AUGMENTATION)

    print(f"Done. Answers saved to: {output_file}")


if __name__ == '__main__':
    main()
