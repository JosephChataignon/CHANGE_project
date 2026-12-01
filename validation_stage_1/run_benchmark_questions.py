from dotenv import load_dotenv
import os
import pandas as pd

# Import the helpers from utils.py. When this file is imported as part of the
# validation_stage_1 package (e.g. from validation_stage_2 wrappers), the first
# import works; when it is run directly as a script from inside
# validation_stage_1, the package is not importable and we fall back to the
# plain module import.
try:
    from validation_stage_1.utils import (load_test_batterie, query_frag_api,
                                           query_anyllm, query_ollama, search_frag_documents)
except ImportError:
    from utils import (load_test_batterie, query_frag_api,
                        query_anyllm, query_ollama, search_frag_documents)


def load_environment():
    '''Load environment variables from the .env file and check that OLLAMA_HOST
    is set (needed by the non-FRAG responders only).
    '''
    env_file = '../.env' 
    load_dotenv(env_file)
    # Check if OLLAMA_HOST is loaded in the environment
    assert os.getenv('OLLAMA_HOST') is not None, "OLLAMA_HOST is not set in the environment"

prompt_template = """
DOCUMENTS:

{data}


QUESTION:
{query}


INSTRUCTIONS:
Answer the users QUESTION using the DOCUMENTS text above.
Keep your answer ground in the facts of the DOCUMENT.
If the DOCUMENT doesn't contain the facts to answer the QUESTION return NO Answer found.
"""

def validate_questions(df, responder='frag_api', use_docs=0, output_file=None,
                       query_augmentation=False):
    ''' Reads the battery of test questions and submit them to the selected responder,
    then adds the responses to a new column in the dataframe.
    Args:
        df (pd.DataFrame): DataFrame containing the test questions.
        responder (str): The responder to use ('frag_api', 'deepseekR1', ...).
        use_docs (int): Number of documents to retrieve from FRAG for context. If set to 0, skips document retrieval.
        output_file (str): Optional. If given, the dataframe is saved to this
            Excel file after every question, and questions that already have an
            answer in the given column are skipped. This allows an interrupted
            run to be resumed.
        query_augmentation (bool): Whether FRAG should augment the query before
            retrieval (server-side feature, off by default).
    Returns:
        pd.DataFrame: DataFrame with an additional column for responses.
    '''
    available_responders = ['frag_api', 'gpt5', 'deepseekR1'] 
    assert responder in available_responders, f"Unknown  responder {responder}"
    
    newcolumn = f'{responder}_response'
    # Initialize the new column with None values, unless it already exists
    # (existing answers are kept so an interrupted run can be resumed)
    if newcolumn not in df.columns:
        df[newcolumn] = None
    # if use_docs:
    #     df['context_documents'] = None  # Optional: store retrieved documents
    
    for index, row in df.iterrows():
        # Skip questions that already have an answer (resume support)
        if pd.notna(df.at[index, newcolumn]):
            print(f"Skipping question {index}/{len(df)}: ID {row['Frage_ID']} (already answered)")
            continue
        print(f"Processing question {index}/{len(df)}: ID {row['Frage_ID']}")
        frage = row['Frage']

        # Query the API with the question
        if responder == 'frag_api':
            api_response = query_frag_api(frage, n_results=use_docs,
                                           query_augmentation=query_augmentation)
            response_text = api_response.get('response', str(api_response))
        else:
            if use_docs:
                documents = search_frag_documents(frage, n_results=use_docs)  
                augmented_prompt = prompt_template.format(data=documents['formatted_data'], query=frage) 
                frage = augmented_prompt
            
            api_response = query_anyllm(frage, responder) 
            response_text = api_response.get('response', str(api_response))
    
        # Store the response in the new column
        df.at[index, newcolumn] = response_text
        print(f"Response: {response_text}\n")
        
        # Save progress after every question, if an output file was given
        if output_file:
            df.to_excel(output_file, index=False)
    return df


def main():
    load_environment()
    # Run the validation
    df = load_test_batterie()
    print(f"Loaded {len(df)} questions for validation.")
    # In the end we use all with FRAG. Model has to be changed in FRAG config, not through API
    for responder in ['frag_api']: # can use ['frag_api', 'gpt5', 'deepseekR1']
        print(f"Validating questions using responder: {responder}")
        df = validate_questions(df,responder=responder,use_docs=12)  # update df with new column

    # Save the updated DataFrame to a new Excel file
    output_file = 'Testbatterie_FRAG_Rel&Val_with_LLM_response.xlsx'
    df.to_excel(output_file, index=False)


if __name__ == '__main__':
    main()


