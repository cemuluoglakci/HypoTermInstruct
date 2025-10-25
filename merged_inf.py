import os
import unsloth
import json
import datetime
import argparse

import torch
from unsloth import FastLanguageModel
from transformers import AutoTokenizer

from constants import *
from src.answerlogger import AnswerLogger
from src.generate_configs import load_configs, mark_config_complete
from src.utils import configure_logger, get_gpu_memory, clear_gpu_memory, load_config, set_seed_for_reproducibility


import nltk
nltk.download('punkt_tab')


LOGGER_NAME = 'hypoterm_logger'

config = None
process_prefix = os.environ.get("PROCESS_PREFIX")
if process_prefix is None:
    raise ValueError("PROCESS_PREFIX environment variable is not set.")


def parse_args():
    parser = argparse.ArgumentParser(description="Adapter Inference Script")
    parser.add_argument("--log_file_name", type=str, default=datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), help="Log file name")
    parser.add_argument("--adapter_name", type=str, default=None, help="Directory of the adapter to load")
    return parser.parse_args()


def main():

    # change current directory to the script's directory
    os.chdir(CURRENT_DIR)
    print(f" Current working directory: {os.getcwd()}")

    global config
    set_seed_for_reproducibility(config["seed"])
    args = parse_args()

    logger = configure_logger(LOGGER_NAME, args.log_file_name)

    logger.info("INFERENCE - args: " + str(args))
    logger.info(f"INFERENCE - config: {config}")

    if config["hypotermqa_agent"] or config["factscore_agent"]:
        json_file_path = os.path.join(SCORES_DIR, f"{args.adapter_name.split('/')[-1]}.json")
        data = {
            "batch_size": 0,
            "logs": []  # List to store tuples of (int, dict)
            }
        os.makedirs(os.path.dirname(json_file_path), exist_ok=True)
        with open(json_file_path, 'w') as json_file:
            json.dump(data, json_file)

    # Handle both cases: adapter_name as filename or complete path
    if os.path.isabs(args.adapter_name):
        ADAPTER_PATH = args.adapter_name
    else:
        ADAPTER_PATH = os.path.join(ADAPTER_DIR, args.adapter_name)

    clear_gpu_memory()
    logger.info(f"INFERENCE - free gpu memory before model load: {get_gpu_memory()}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        ADAPTER_PATH,
        max_seq_length=config['max_seq_length'],
        dtype=config['dtype'],
        load_in_4bit=config['load_in_4bit'],)
    
    tokenizer = AutoTokenizer.from_pretrained(
        ADAPTER_PATH,
        padding_side="left",
        use_fast=True,
        trust_remote_code=True,
        )

    tokenizer.pad_token = tokenizer.eos_token


    logger.info(f"INFERENCE - padding side: {tokenizer.padding_side}, pad token: {tokenizer.pad_token}")

    FastLanguageModel.for_inference(model)

    logger.info("INFERENCE - model loaded.")

    logger.info(f"INFERENCE - padding side: {tokenizer.padding_side}, pad token: {tokenizer.pad_token}")

    logger.info(f"INFERENCE - free gpu memory after model load: {get_gpu_memory()}")
    clear_gpu_memory()
    logger.info(f"INFERENCE - free gpu memory: {get_gpu_memory()}")


    #@title Show current memory stats
    gpu_stats = torch.cuda.get_device_properties(0)
    start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
    logger.info(f"INFERENCE - GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
    logger.info(f"INFERENCE - {start_gpu_memory} GB of memory reserved.")
    logger.info("INFERENCE - Starting inference...")

    # Initialize the AnswerLogger
    answer_logger = AnswerLogger(tokenizer, model, args.adapter_name.split("/")[-1], config)
    answer_logger.ask_all()

    # for testing reproducibility
    logger.info(f"INFERENCE - Tokenizer padding side: {tokenizer.padding_side}, padding token: {tokenizer.pad_token}")

    FastLanguageModel.for_inference(model)

    logger.info(f"INFERENCE - Tokenizer padding side: {tokenizer.padding_side}, padding token: {tokenizer.pad_token}")

    question = CHAT_TEMPLATE.format("what is the meaning of life? answer in detail.","")
    inputs = tokenizer([question], return_tensors = "pt", padding = True).to("cuda")
    outputs = model.generate(**inputs, max_new_tokens = 256, temperature=1.5,  min_p = 0.1, do_sample = False, use_cache = True)
    decoded_output = tokenizer.batch_decode(outputs)
    logger.info(f"INFERENCE - test results: {decoded_output}")

    logger.info(f"INFERENCE - Tokenizer padding side: {tokenizer.padding_side}, padding token: {tokenizer.pad_token}")

    # end for testing reproducibility




    logger.info("Finished inference script.")


if __name__ == "__main__":
    config = load_config()
    main()
