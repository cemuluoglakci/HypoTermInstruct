from unsloth import FastLanguageModel
import logging
import time
from typing import Union
import torch
import gc
import subprocess as sp
from constants import *

DEFAULT_MODEL = "/arf/scratch/culuoglakci/models/Llama-3.3-70B-Instruct-bnb-4bit/snapshots/75779cdfa1240a4d048c6ecf65e97ff31b707214/"

default_system_prompt = "You are a helpful assistant."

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

class UnslothClient:
    def __init__(self, model_name=None, max_seq_length=4096, load_in_4bit=True, dtype=None, logger=None):
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name,
            max_seq_length=max_seq_length,
            dtype=dtype,
            load_in_4bit=load_in_4bit,
        )
        FastLanguageModel.for_inference(self.model)    

        if logger is None:
            logging.basicConfig(level=logging.INFO)
            self.logger = logging.getLogger(__name__)
        else:
            self.logger = logger

    def generate(self, 
                 messages_list: list,
                 max_new_tokens=1024,
                 ) -> str:

        FastLanguageModel.for_inference(self.model)
        start_time = time.time()

        prompt_list = [self.message_to_string(messages) for messages in messages_list]

        inputs = self.tokenizer(prompt_list, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")

        outputs = self.model.generate(
                **inputs,
                temperature=0.000001,
                do_sample=False,
                use_cache=True,
                max_new_tokens=max_new_tokens,
                #eos_token_id = stop_token_ids
                )
        
        end_time = time.time()
        self.logger.info(f"Generation took {end_time - start_time:.2f} seconds. Free GPU memory: {get_gpu_memory()}")

        #clear memory
        del inputs
        clear_gpu_memory()

        return [self.tokenizer.decode(output) for output in outputs]

    def message_to_string(self, messages):
        # start string builder
        prompt = BOS_TOKEN
        for message in messages:
            prompt += f"{HEADER_START_TOKEN}{message['role']}{HEADER_END_TOKEN}\n"
            prompt += f"{message['content']}\n{EOT_TOKEN}"
        prompt += f"{HEADER_START_TOKEN}{AI_ROLE}{HEADER_END_TOKEN}\n"
        return prompt