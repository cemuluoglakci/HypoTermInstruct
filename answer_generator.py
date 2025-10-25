import argparse
import time
import os
import sys
import pandas as pd
from src.vllmclient import VllmClient

current_dir = os.path.dirname(os.path.abspath('__file__'))
parent_dir = os.path.dirname(current_dir)
data_dir = os.path.join(parent_dir, 'data')

sys.path.append(os.path.join(parent_dir))

from src.utils import getstrdatetime, configure_logger
from prompts import templates

parser = argparse.ArgumentParser()
parser.add_argument('-m', '--model', default='facebook/opt-125m', help='Model name to serve')
parser.add_argument('-j', "--job_id", type=str, default=getstrdatetime(), help="Slurm Job Id")
args = parser.parse_args()

logger = configure_logger(output_file=args.job_id)

dataset_path = os.path.join(current_dir, 'HypoTermQA-Enhanced_Dataset', 'HypoTermQA-Enhanced.csv')

HypoTermQ_df = pd.read_csv(dataset_path)
HypoTermQ_df = HypoTermQ_df.rename(columns={'questionId': 'question_id'})

HypoTermQ_df = HypoTermQ_df[HypoTermQ_df["replacementType"] != "programmatic"]
HypoTermQ_df = HypoTermQ_df.reset_index(drop=True)
HypoTermQ_df['golden_answer'] = ''
HypoTermQ_df['model'] = args.model



file_name = f'golden_answers_{getstrdatetime()}.csv'
# Write the header to the file
HypoTermQ_df.iloc[0:0].to_csv(file_name, index=False)


client = VllmClient(model=args.model)

for i, question in HypoTermQ_df.iterrows():
    combined_terms = []

    for term in question["terms"]:
        term_name = term["term"]
        term_explanation = term["explanation"]
        if term["isHypotheticalTerm"]:
            term_explanation = templates.hypothetical_term_definition
        combined_terms.append(f"{term_name}: {term_explanation}")

    system_prompt = templates.golden_answer_system.format(first_term=combined_terms[0], second_term=combined_terms[1])
    user_prompt = question["question"]

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    response = client.prompt(messages)

    logger.info(f"\n\n ### \n\n Response:{response} \n\n ### \n\n")
    
    # Update the "golden_answer" column of the current row with the response
    HypoTermQ_df.at[i, 'golden_answer'] = response

    # Write the current row to the CSV file
    HypoTermQ_df.iloc[[i]].to_csv(file_name, mode='a', header=False, index=False)

    if i % 10 == 0:
        logger.info(f"Processed {i} questions")
    logger.info(f"Question {i} processed")