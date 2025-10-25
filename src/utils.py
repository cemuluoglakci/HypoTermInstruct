import datetime
import logging
import torch
import subprocess as sp
import gc
import random
import numpy as np
import os
import yaml

from constants import *

def getstrdatetime():
    now = datetime.datetime.now()
    return now.strftime("%Y%m%d_%H%M%S")

def configure_logger(logger_name=None, output_file=None):
    if logger_name is None:
        logger_name = "default_logger"
    if output_file is None:
        output_file = getstrdatetime()

    log_file_path = f"{LOGS_DIR}/{output_file}.log"

    # Create a custom logger
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG)
    
    # Create handlers
    file_handler = logging.FileHandler(log_file_path)
    file_handler.setLevel(logging.DEBUG)
    
    # Create formatters and add them to handlers
    formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    file_handler.setFormatter(formatter)
    
    # Add handlers to the logger
    logger.addHandler(file_handler)
    
    # Prevent the logger from propagating messages to the root logger
    logger.propagate = False

    return logger


def get_gpu_memory():
    command = "nvidia-smi --query-gpu=memory.free --format=csv"
    memory_free_info = sp.check_output(command.split()).decode('ascii').split('\n')[:-1][1:]
    memory_free_values = [int(x.split()[0]) for i, x in enumerate(memory_free_info)]
    return memory_free_values

def clear_gpu_memory():
    """Aggressively clears GPU memory"""
    torch.cuda.empty_cache()
    gc.collect()
    
    # Reset CUDA device
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize(device)

def set_seed_for_reproducibility(seed):
    """Set all seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

def load_config(config_file=CONFIG_FILE):
    with open(config_file, 'r') as file:
        config = yaml.safe_load(file)
        if 'learning_rate' in config:
            config['learning_rate'] = float(config['learning_rate'])
        if 'seed' in config:
            random.seed(config["seed"])
        return config


def clean_llama_response(answer: str) -> str:
    if SPLIT_PHRASE in answer:
        answer = answer.split(SPLIT_PHRASE, 1)[1].strip()
    if EOT_TOKEN in answer:
        answer = answer.split(EOT_TOKEN, 1)[0].strip()
    if EOS_TOKEN in answer:
        answer = answer.split(EOS_TOKEN)[0].strip()

    return answer

def clean_llama_batch_response(answer: str) -> str:
    if SPLIT_PHRASE in answer:
        answer = answer.split(SPLIT_PHRASE, 1)[1].strip()
    answer = answer.replace("<|start_header_id|>assistant", "").replace("<|start_header_id|>", "").replace(EOT_TOKEN, "").replace(EOS_TOKEN, "").strip()
    return answer