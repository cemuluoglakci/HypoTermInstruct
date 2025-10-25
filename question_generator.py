import argparse
import time
import os
import sys
import ast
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
parser.add_argument('-b', "--base_url", type=str, default="http://localhost:8000/v1", help="Base URL for the API")
args = parser.parse_args()

logger = configure_logger(output_file=args.job_id)
logger.info(f"Starting question generation with model: {args.model}")
logger.info(f"Base URL: {args.base_url}")
logger.info(f"Job ID: {args.job_id}")

csv_path = os.path.join(current_dir, 'HypoTermQA-Enhanced_Dataset', 'data', 'expanded_triplets.csv')
logger.info(f"Reading from {csv_path}")

terms_df = pd.read_csv(csv_path)
logger.info(f"Read {len(terms_df)} rows")

terms_df
terms_df['message'] = terms_df['message'].apply(
    lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
logger.info(f"Expanded triplets: {terms_df.columns}")

terms_df["questions"] = ""

file_name = f'hypothetical_questions_{getstrdatetime()}.csv'
# Write the header to the file
terms_df.iloc[0:0].to_csv(file_name, index=False)

logger.info(f"Writing to {file_name}")

client = VllmClient(model=args.model, base_url=args.base_url, logger_name=args.job_id)

logger.info(f"client created")
logger.info(f"client model: {client.model}")
logger.info(f"client base_url: {client.base_url}")

logger.info(f"client attributes: {client.__dict__}")

for i, row in terms_df.iterrows():
    messages = row["message"]

    logger.info(f"messages: {messages}")

    if not isinstance(messages, list):
        response = ""
    else:
        response = client.prompt(messages)

    logger.info(f"\n\n ### \n\n Response:{response} \n\n ### \n\n")
    terms_df.at[i, 'questions'] = response


    terms_df.iloc[[i]].to_csv(file_name, mode='a', header=False, index=False)

    if i % 10 == 0:
        logger.info(f"Processed {i} questions\n\n")