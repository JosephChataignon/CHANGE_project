# -*- coding: utf-8 -*-
"""
(Evaluation round 2, step III.D)

Turn the FRAG answers produced by run_questionnaire.py into a LimeSurvey
survey for expert evaluation: German language, 1-6 rating scale, the two
configurations shown as rows of an array question, their names obfuscated
(SQ001/SQ002) and their order randomized per question.

This is a thin wrapper: all the LSS/XML-building logic is reused from
validation_stage_1/make_survey_2.py (which was written for 4 model
configurations; here we compare exactly 2: fine-tuned vs base embedding
model). The two response files are given as arguments (or the defaults below).

Usage:
    python make_survey.py [response_file_1.xlsx response_file_2.xlsx]
Outputs:
    llm_evaluation_survey_round2.lss
"""

import os
import sys
import pandas as pd
import xml.etree.ElementTree as ET

# The reused code lives one folder up, in the sibling validation_stage_1
# package. Anchor the import to the repo root (the parent of this folder) so
# that the dependency is explicit and visible to IDEs.
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, REPO_ROOT)

from validation_stage_1 import make_survey_2 as ms2  # noqa: E402

PREFIX = 'Testbatterie_FRAG_Rel&Val_with_LLM_response_'
SUFFIX = '.xlsx'
DEFAULT_RESPONSE_FILES = [os.path.join(HERE, PREFIX + 'MiniLM-0.1-FT' + SUFFIX),
                          os.path.join(HERE, PREFIX + 'MiniLM-nonFT' + SUFFIX)]
TEMPLATE_FILE = os.path.join(REPO_ROOT, 'validation_stage_1', 'limesurvey_survey_example.lss')
OUTPUT_FILE = os.path.join(HERE, 'llm_evaluation_survey_round2.lss')
SURVEY_TITLE = 'Bewertung von KI-Antworten (Runde 2)'


def resolve(path):
    """Resolve a path as given, and if it doesn't exist, relative to this
    script's folder (so the script works from any working directory)."""
    if os.path.exists(path):
        return path
    candidate = os.path.join(HERE, path)
    return candidate if os.path.exists(candidate) else path


def load_response_files(files):
    """Load the response files into {config_name: DataFrame}, reusing the
    thinking-tag removal and markdown-to-HTML conversion from make_survey_2.
    The config names are only internal keys (never shown to the experts)."""
    data_frames = {}
    for filename in files:
        if not os.path.exists(filename):
            sys.exit(f"Response file not found: {filename}")
        base = os.path.basename(filename)
        name = base[len(PREFIX):-len(SUFFIX)] if base.startswith(PREFIX) else base
        df = pd.read_excel(filename)
        df['frag_api_response'] = df['frag_api_response'].apply(ms2.remove_thinking)
        df['frag_api_response'] = df['frag_api_response'].apply(ms2.markdown_to_html)
        data_frames[name] = df
    return data_frames


def main():
    files = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_RESPONSE_FILES
    if len(files) != 2:
        sys.exit("Expected exactly 2 response files (fine-tuned and base model).\n"
                 f"Usage: python {sys.argv[0]} [finetuned.xlsx base.xlsx]")

    print("Loading data files...")
    data_frames = load_response_files([resolve(f) for f in files])
    print(f"Loaded {len(data_frames)} model response files")

    print("Creating LSS template...")
    tree, root = ms2.create_LSS_template(TEMPLATE_FILE, os.path.join(HERE, 'temp_survey.lss'))

    # Round-2 survey title (the language is already switched to 'de' there)
    title_elem = root.find('.//surveys_languagesettings/rows/row/surveyls_title')
    if title_elem is not None:
        title_elem.text = SURVEY_TITLE

    print("Populating survey with data...")
    tree, root = ms2.populate_survey(tree, root, data_frames)

    print("Saving final survey...")
    ET.indent(tree, space=' ')
    tree.write(OUTPUT_FILE, encoding='utf-8', xml_declaration=True)

    print(f"\n✓ Survey created successfully: {OUTPUT_FILE}")
    print(f"  - Groups: {len(root.findall('.//groups/rows/row'))}")
    print(f"  - Questions: {len(root.findall('.//questions/rows/row'))}")
    print(f"  - Subquestions: {len(root.findall('.//subquestions/rows/row'))}")
    print(f"  - Answers: {len(root.findall('.//answers/rows/row'))}")


if __name__ == '__main__':
    main()
