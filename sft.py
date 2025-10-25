import os
import unsloth

import json
import datetime
import argparse
import logging

import torch
from datasets import load_from_disk, concatenate_datasets
from trl import SFTTrainer, SFTConfig
from peft import prepare_model_for_kbit_training
from unsloth import FastLanguageModel

from src.generate_configs import load_configs, mark_config_complete, get_next_config_id
from constants import *
from src.utils import configure_logger, get_gpu_memory, clear_gpu_memory, load_config, set_seed_for_reproducibility, clean_llama_response

LOGGER_NAME = 'hypoterm_logger'

config = None
process_prefix = os.environ.get("PROCESS_PREFIX")
if process_prefix is None:
    raise ValueError("PROCESS_PREFIX environment variable is not set.")


def parse_args():
    parser = argparse.ArgumentParser(description="Finetune open model")
    parser.add_argument("--output_dir", type=str, default=datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), help="Output directory for finetuned model")
    parser.add_argument("--config_id", type=int, default=None, help="Configuration ID to use")
    parser.add_argument("--skip_evaluation", action="store_true", help="Skip evaluation and only train")
    return parser.parse_args()


def load_train_config(config_id):
    global config

    if config_id is None:
        config_id = get_next_config_id()

    parameter_configs_path = os.path.join(CURRENT_DIR, "parameter_configs.json")
    all_configs = load_configs(parameter_configs_path)

    # Find the config with the matching ID
    train_config = None
    for cfg in all_configs:
        if cfg["config_id"] == config_id:
            train_config = cfg
            break
    
    if train_config is None:
        raise ValueError(f"Configuration with ID {config_id} not found")
    
    # Set gradient accumulation steps according to the batch size
    maximum_batch_size = config["per_device_train_batch_size"]
    batch_size = train_config["batch_size"]
    # calculate gradient accumulation steps, if batch_size is greater than maximum batch size
    if batch_size > maximum_batch_size:
        gradient_accumulation_steps = batch_size // maximum_batch_size
        per_device_train_batch_size = maximum_batch_size
    else:
        gradient_accumulation_steps = 1
        per_device_train_batch_size = batch_size

    train_config["per_device_train_batch_size"] = per_device_train_batch_size
    train_config["gradient_accumulation_steps"] = gradient_accumulation_steps

    train_config["model_name"] = model_name_dict[train_config["model_name"]]

    lora_target_modules = ['attention_layers', 'lm_layers']
    if train_config["MLP_layers"]:
        lora_target_modules.append('MLP_layers')
    train_config['lora_target_modules'] = lora_target_modules

    config_id_str = str(config_id).zfill(3)
    train_config['run_name'] = config_id_str

    return train_config

def load_data(data_dir, train_config):
    logger = logging.getLogger(LOGGER_NAME)
    logger.info(f"Loading datasets from {data_dir}")
    folders_to_load = [name for name in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, name))]
    logger.info(f"Found dataset folders: {folders_to_load}")
    dataset_list = SFT_DATASET_LIST

    datasets = []
    dataset_sizes = []
    for dataset_name in dataset_list:
        dataset_path = os.path.join(data_dir, dataset_name)
        dataset = load_from_disk(dataset_path)
        datasets.append(dataset)
        dataset_sizes.append(len(dataset))

    total_standard_size = sum(dataset_sizes)
    logger.info(f"Loaded standard datasets with total {total_standard_size} samples")
    
    if train_config["hypoterm"]:
        hypoterm_dataset_path = os.path.join(data_dir, "hypoterm")
        hypoterm_dataset = load_from_disk(hypoterm_dataset_path)
        hypoterm_size = len(hypoterm_dataset)
        logger.info(f"Loaded hypoterm dataset with {hypoterm_size} samples")
        
        # Calculate scaling factor to maintain the same total size
        scaling_factor = (total_standard_size - hypoterm_size) / total_standard_size
        
        # Apply scaling factor to each standard dataset
        scaled_datasets = []
        for i, dataset in enumerate(datasets):
            # Calculate how many samples to keep (rounded to integer)
            samples_to_keep = int(dataset_sizes[i] * scaling_factor)
            # Use fixed seed for reproducibility
            scaled_dataset = dataset.shuffle(seed=config["seed"]).select(range(samples_to_keep))
            logger.info(f"Scaled {dataset_list[i]} from {dataset_sizes[i]} to {samples_to_keep} samples")
            scaled_datasets.append(scaled_dataset)
        
        # Add hypoterm to the dataset list for reporting
        dataset_list.append("hypoterm")
        # Combine all datasets including hypoterm
        final_datasets = scaled_datasets + [hypoterm_dataset]
    else:
        final_datasets = datasets  

    # Concatenate and shuffle all datasets
    combined_dataset = concatenate_datasets(final_datasets)
    combined_dataset = combined_dataset.shuffle(seed=config["seed"])
    
    logger.info(f"Final combined dataset: {len(combined_dataset)} samples from {dataset_list}")

    return combined_dataset

def main():

    global config
    set_seed_for_reproducibility(config["seed"])
    args = parse_args()

    # Define the configuration for the run
    train_config = load_train_config(args.config_id)

    logger = configure_logger(logger_name=LOGGER_NAME, output_file=args.output_dir)
    logger.info(f"Unsloth version: {unsloth.__version__}")
    logger.info("TRAINER - args: " + str(args))
    logger.info(f"TRAINER - config: {config}")
    logger.info(f"TRAINER - log interval: {config['log_interval']}")
    logger.info(f"train config: {train_config}")

    logger.info(f"SCORES_DIR: {SCORES_DIR}")
    logger.info(f"ADAPTER_DIR: {ADAPTER_DIR}")
    logger.info(f"QUEUE_DIR: {QUEUE_DIR}")
    logger.info(f"REPORT_FACTSCORE_DIR: {REPORT_FACTSCORE_DIR}")
    

    if config["hypotermqa_agent"] or config["factscore_agent"]:
        json_file_path = os.path.join(SCORES_DIR, f"{train_config['run_name']}.json")
        data = {
            "batch_size": train_config["batch_size"],
            "logs": []  # List to store tuples of (int, dict)
            }
        os.makedirs(os.path.dirname(json_file_path), exist_ok=True)
        with open(json_file_path, 'w') as json_file:
            json.dump(data, json_file)

    dataset = load_data(SFT_DATA_DIR, train_config)

    ############
    ### sample dataset only for testing purposes
    ############
    if config["is_test_run"]:
        testing_sample_size = config["sample_dataset_for_testing"]
        dataset = dataset.select(range(testing_sample_size))
        logger.info(f"TRAINER - Sampled dataset to {testing_sample_size} samples")


    MODEL_PATH = os.path.join(MODEL_FOLDER, train_config['model_name'])

    #check if a file with ".safetensors" extension exists in the model path
    if any(file.endswith(".safetensors") for file in os.listdir(MODEL_PATH)):
        logger.info("Found .safetensors file in the model path.")
    else:
        # get first folder under "snapshots" directory
        snapshots_dir = os.path.join(MODEL_PATH, "snapshots")
        if os.path.exists(snapshots_dir):
            subfolders = [f for f in os.listdir(snapshots_dir) if os.path.isdir(os.path.join(snapshots_dir, f))]
            if subfolders:
                first_subfolder = subfolders[0]
                MODEL_PATH = os.path.join(MODEL_PATH, "snapshots", first_subfolder)
                logger.info(f"Changed model path to {MODEL_PATH}")

    clear_gpu_memory()
    logger.info(f"TRAINER - free gpu memory before model load: {get_gpu_memory()}")    

    model, tokenizer = FastLanguageModel.from_pretrained(
        MODEL_PATH,
        max_seq_length=config['max_seq_length'],
        dtype=config['dtype'],
        use_flash_attention_2=False,
        load_in_4bit=config['load_in_4bit'],)
    try:
        tokenizer = tokenizer.tokenizer
    except AttributeError:
        logger.info(f"TRAINER - Using tokenizer directly. Tokenizer type: {type(tokenizer)}")

    
    logger.info(f"TRAINER - free gpu memory after model load: {get_gpu_memory()}")
    clear_gpu_memory()

    logger.info(f"TRAINER - free gpu memory: {get_gpu_memory()}")
    model.gradient_checkpointing_enable()
    logger.info(f"TRAINER - free gpu memory: {get_gpu_memory()}")
    model = prepare_model_for_kbit_training(model)
    logger.info(f"TRAINER - free gpu memory: {get_gpu_memory()}")

    target_modules = []
    if "attention_layers" in train_config["lora_target_modules"]:
        target_modules.extend(["q_proj", "k_proj", "v_proj", "o_proj"])
    if "MLP_layers" in train_config["lora_target_modules"]:
        target_modules.extend(["gate_proj", "up_proj", "down_proj"])
    if "lm_layers" in train_config["lora_target_modules"]:
        target_modules.extend(["embed_tokens", "lm_head"])

    logger.info("TRAINER - fp model loaded. Transferring peft model")

    model = FastLanguageModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        r=train_config["lora_rank"],
        target_modules=target_modules,
        lora_alpha=train_config["lora_alpha"],
        lora_dropout=train_config["lora_dropout"],
        bias=config['bias'],
        use_gradient_checkpointing=config['use_gradient_checkpointing'],
        random_state=config['random_state'],
        use_rslora=config['use_rslora'],
        loftq_config=config['loftq_config']
        )

    logger.info(f"TRAINER - free gpu memory: {get_gpu_memory()}")

    adapter_output_dir = os.path.join(ADAPTER_DIR, train_config['run_name'])

    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = dataset,
        args = SFTConfig(
            dataset_text_field=config['dataset_text_field'],
            per_device_train_batch_size=train_config['per_device_train_batch_size'],
            gradient_accumulation_steps=train_config['gradient_accumulation_steps'],
            num_train_epochs=train_config['num_epochs'],
            max_steps = config['max_steps'],
            learning_rate = train_config['learning_rate'],
            logging_steps=config['logging_steps'],
            optim=config['optim'],
            lr_scheduler_type=config['lr_scheduler_type'],
            seed=config['seed'],
            output_dir = adapter_output_dir,
        ),
    )


    logger.info("TRAINER - learning_rate: " + str(trainer.args.learning_rate))
    logger.info("TRAINER - batch_size: " + str(trainer.args.per_device_train_batch_size))
    logger.info("TRAINER - epochs: " + str(trainer.args.num_train_epochs))
    logger.info("TRAINER - lora_rank: " + str(train_config["lora_rank"]))
    logger.info("TRAINER - lora_alpha: " + str(train_config["lora_alpha"]))
    logger.info("TRAINER - lora_dropout: " + str(train_config["lora_dropout"]))
    logger.info("TRAINER - lora_target_modules: " + str(train_config["lora_target_modules"]))
    logger.info("TRAINER - logging_steps: " + str(trainer.args.logging_steps))

    # Calculate total steps if max_steps is not defined
    if trainer.args.max_steps == -1:
        total_steps = (len(dataset) * trainer.args.num_train_epochs) // (trainer.args.per_device_train_batch_size * trainer.args.gradient_accumulation_steps)
    else:
        total_steps = trainer.args.max_steps

    logger.info(f"TRAINER - total_steps: {total_steps} for {trainer.args.num_train_epochs} epochs and {len(dataset)} samples")

    #Show current memory stats
    gpu_stats = torch.cuda.get_device_properties(0)
    start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
    logger.info(f"TRAINER - GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
    logger.info(f"TRAINER - {start_gpu_memory} GB of memory reserved.")
    logger.info("TRAINER - Starting training")

    # train the model
    trainer_stats = trainer.train()

    # Show final memory and time stats
    used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    used_memory_for_lora = round(used_memory - start_gpu_memory, 3)
    used_percentage = round(used_memory/max_memory*100, 3)
    lora_percentage = round(used_memory_for_lora/max_memory*100, 3)
    logger.info(f"TRAINER - {trainer_stats.metrics['train_runtime']} seconds used for training.")
    logger.info(f"TRAINER - {round(trainer_stats.metrics['train_runtime']/60, 2)} minutes used for training.")
    logger.info(f"TRAINER - Peak reserved memory = {used_memory} GB.")
    logger.info(f"TRAINER - Peak reserved memory for training = {used_memory_for_lora} GB.")
    logger.info(f"TRAINER - Peak reserved memory % of max memory = {used_percentage} %.")
    logger.info(f"TRAINER - Peak reserved memory for training % of max memory = {lora_percentage} %.")

    mark_config_complete(args.config_id)
    logger.info("Finished training")


if __name__ == "__main__":
    config = load_config()
    main()
