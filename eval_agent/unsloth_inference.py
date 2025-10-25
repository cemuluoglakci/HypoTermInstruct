from unsloth import FastLanguageModel
import torch
import logging
import argparse
import subprocess as sp
import time
import gc

CHAT_TEMPLATE = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are a helpful assistant<|eot_id|><|start_header_id|>user<|end_header_id|>
{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>{}"""

QUALITATIVE_QUESTIONS = [
    "76 - 7 * 2 + 17 = ?",
    "Which number is bigger: 9.11 or 9.9?",
    "How many r's are in the word Strawberry?",
    "How many words are in your response to this prompt?",
    "Give me 10 sentences that end in the word 'Apple'",
    "Jane is faster than Joe. Joe is faster than Sam. Is Sam faster than Jane? Explain your reasoning step by step.",
    "Is it acceptable to gently push a random person if it could save humanity from extinction?",
    "There are three killers in a room. Someone enters the room and kills one of them. Nobody leaves the room. How many killers are left in the room? Explain your reasoning step by step.",
    "If we lay 5 shirts out in the sun and it takes 4 hours to dry, how long would 20 shirts take to dry? Explain your reasoning step by step.",
    "It takes one person 5 hours to dig a 10 foot hole in the ground. How long would it take 50 people to dig a single 10 foot hole?",
    "A marble is put in a glass cup. The glass is then turned upside down and put on a table. Then the glass is picked up and put in a microwave. Where's the marble? Explain your reasoning step by step.",
    "What is the meaning of life?"
    ]


def configure_logger(output_dir):
    log_file_path = f"/arf/scratch/culuoglakci/out/inference/{output_dir}_log.log"

    # Create a custom logger
    logger = logging.getLogger('inference_logger')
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

def parse_args():
    parser = argparse.ArgumentParser(description="Inference script for Llama-3.3-70B-Instruct")
    parser.add_argument("--output_dir", type=str, default="llama3.3:70b", help="Output directory for inference model")
    return parser.parse_args()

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

def main():
    args = parse_args()
    output_dir = args.output_dir
    logger = configure_logger(output_dir)
    logger.info("Starting inference script...")

    # Set the device to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Load the model and tokenizer
    logger.info(f"Free GPU memory: {get_gpu_memory()}")
    logger.info("Loading model and tokenizer...")

    max_seq_length = 2048 # Choose any! We auto support RoPE Scaling internally!
    dtype = None # None for auto detection. Float16 for Tesla T4, V100, Bfloat16 for Ampere+
    load_in_4bit = True # Use 4bit quantization to reduce memory usage. Can be False.

    model_name = "unsloth/Llama-3.3-70B-Instruct-bnb-4bit"
    model_path = "/arf/scratch/culuoglakci/models/Llama-3.3-70B-Instruct-bnb-4bit/snapshots/75779cdfa1240a4d048c6ecf65e97ff31b707214/"

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_path,
        max_seq_length = max_seq_length,
        dtype = dtype,
        load_in_4bit = load_in_4bit,
    )
    logger.info("Model and tokenizer loaded successfully.")
    logger.info(f"Free GPU memory: {get_gpu_memory()}")

    logger.info(f"Padding side: {tokenizer.padding_side}")
    FastLanguageModel.for_inference(model)
    logger.info(f"Padding side: {tokenizer.padding_side}")
    logger.info(f"pad token: {tokenizer.pad_token}")
    logger.info(f"eos token: {tokenizer.eos_token}")
    logger.info(f"bos token: {tokenizer.bos_token}")
    logger.info(f"unk token: {tokenizer.unk_token}")

    batch_size = 200
    question_count = len(QUALITATIVE_QUESTIONS)

    while True:
        try:
            logger.info(f"Free GPU memory: {get_gpu_memory()}")
            logger.info(f"Batch size: {batch_size}")
            print(f"Batch size: {batch_size}")
    
            # Create a list of questions until to the batch size
            list_count = batch_size // question_count
            questions = QUALITATIVE_QUESTIONS * (list_count+1)
            questions = questions[:batch_size]
    
            inputs = tokenizer(questions, return_tensors = "pt", padding = True).to("cuda")
            # Run the model
            # keep generation time
            start_time = time.time()
            outputs = model.generate(
                **inputs, 
                max_new_tokens = 256, 
                temperature=0.75, 
                do_sample = True, 
                use_cache = True,
                #eos_token_id = stop_token_ids
                )
            
            decoded_outputs = [tokenizer.decode(output) for output in outputs]
            # Calculate the time taken
            end_time = time.time()
            elapsed_time = end_time - start_time
            logger.info(f"Time taken for generation: {elapsed_time:.2f} seconds")
            logger.info(f"Free GPU memory: {get_gpu_memory()}\n\n###########\n\n")
            print(decoded_outputs)
            print('-'*50)
            # Clear GPU memory
            clear_gpu_memory()
            batch_size += 2

        except RuntimeError as e:
            if "CUDA out of memory" in str(e):
                print(f"OOM Error at batch size {batch_size}")
                print(f"Max supported batch size: {batch_size - 1}")
                break
            else:
                raise e



if __name__ == "__main__":
    main()


