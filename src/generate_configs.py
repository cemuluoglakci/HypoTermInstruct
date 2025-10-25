import json
import numpy as np
import os
import hashlib
import fcntl
import time
from typing import Dict, List, Any

# Configuration definition
parameters = {
    "learning_rate": {"distribution": "log_uniform_values", "min": 0.0000005, "max": 0.0005},
    "batch_size": {"values": [32, 64, 128, 256]},
    'num_epochs': {'values': [1, 2, 3, 4]},
    'lora_rank': {'values': [4, 8, 16, 32, 64]},
    'lora_alpha': {'distribution': 'uniform', 'min': 4, 'max': 64},
    'lora_dropout': {'distribution': 'uniform', 'min': 0.0, 'max': 0.5},
    'MLP_layers': {'values': [True, False]},
}

special_parameters = {
    'model_name': {'values': ["base", "instruct"]},
    'hypoterm': {'values': [True, False]},
}

# Number of base configurations to generate
NUM_CONFIGS = 100

def generate_unique_name(config: Dict[str, Any]) -> str:
    """Generate a unique but readable name for a configuration"""
    model_short = "inst" if "Instruct" in config["model_name"] else "base"
    hypo = "wh" if config["hypoterm"] else "nh"
    lr = f"{config['learning_rate']:.2e}".replace("e-0", "e-")
    bs = str(config["batch_size"])
    epochs = str(config["num_epochs"])
    rank = str(config["lora_rank"])
    alpha = f"{config['lora_alpha']:.1f}"
    dropout = f"{config['lora_dropout']:.1f}"
    
    # Target modules shorthand
    target_modules = config["MLP_layers"]
    if target_modules:
        targets = "all"  # attention + mlp + lm
    else:
        targets = "att"  # attention + lm
    
    # Create a base name without the special parameters
    base_name = f"{hypo}-{model_short}-{lr}-{bs}-{epochs}-{rank}-{alpha}-{dropout}-{targets}"
    
    # Add a short hash for uniqueness
    hash_input = json.dumps(config, sort_keys=True)
    short_hash = hashlib.md5(hash_input.encode()).hexdigest()[:6]
    
    return f"{base_name}-{short_hash}"

def generate_configs(seed: int = 42) -> List[Dict[str, Any]]:
    """Generate parameter combinations with reproducibility"""
    np.random.seed(seed)
    configs = []
    
    # Generate base configurations
    for i in range(NUM_CONFIGS):
        config = {}
        
        # Sample from distributions
        if "distribution" in parameters["learning_rate"]:
            if parameters["learning_rate"]["distribution"] == "log_uniform_values":
                log_min = np.log(parameters["learning_rate"]["min"])
                log_max = np.log(parameters["learning_rate"]["max"])
                config["learning_rate"] = float(np.exp(np.random.uniform(log_min, log_max)))
        
        config["batch_size"] = int(np.random.choice(parameters["batch_size"]["values"]))
        config["num_epochs"] = int(np.random.choice(parameters["num_epochs"]["values"]))
        config["lora_rank"] =  int(np.random.choice(parameters["lora_rank"]["values"]))
        
        if "distribution" in parameters["lora_alpha"]:
            config["lora_alpha"] = float(np.random.uniform(
                parameters["lora_alpha"]["min"], 
                parameters["lora_alpha"]["max"]
            ))
        
        if "distribution" in parameters["lora_dropout"]:
            config["lora_dropout"] = float(np.random.uniform(
                parameters["lora_dropout"]["min"], 
                parameters["lora_dropout"]["max"]
            ))
        
        config["MLP_layers"] = bool(np.random.choice(parameters["MLP_layers"]["values"]))
        
        # Add the special parameter combinations
        for model_name in special_parameters["model_name"]["values"]:
            for hypoterm in special_parameters["hypoterm"]["values"]:
                full_config = config.copy()
                full_config["model_name"] = model_name
                full_config["hypoterm"] = hypoterm
                
                # Add useful metadata
                full_config["config_id"] = len(configs)
                full_config["base_config_id"] = i
                full_config["name"] = generate_unique_name(full_config)
                
                configs.append(full_config)
    
    return configs

def save_configs(configs: List[Dict[str, Any]], filepath: str = "parameter_configs.json"):
    """Save configurations to a file"""
    with open(filepath, 'w') as f:
        json.dump(configs, f, indent=2)
    print(f"Saved {len(configs)} configurations to {filepath}")

def load_configs(filepath: str = "parameter_configs.json") -> List[Dict[str, Any]]:
    """Load configurations from a file"""
    if not os.path.exists(filepath):
        print(f"Configuration file {filepath} not found. Generating new configurations.")
        configs = generate_configs()
        print(f"Generated {len(configs)} new configurations.")
        save_configs(configs, filepath)
        print(f"Saved new configurations to {filepath}")
    
    with open(filepath, 'r') as f:
        return json.load(f)

def get_job_status_files():
    """Get file paths for tracking job status"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    completed_file = os.path.join(base_dir, "runs_completed.txt")
    running_file = os.path.join(base_dir, "runs_in_progress.txt")
    return completed_file, running_file

def with_file_lock(file_path, mode, callback):
    """Execute a callback with a file lock to prevent race conditions"""
    os.makedirs(os.path.dirname(file_path) or '.', exist_ok=True)
    
    if not os.path.exists(file_path):
        with open(file_path, 'w') as f:
            pass
    
    max_retries = 10
    retry_delay = 0.5
    
    for attempt in range(max_retries):
        try:
            with open(file_path, mode) as f:
                # Get an exclusive lock
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    return callback(f)
                finally:
                    # Release the lock
                    fcntl.flock(f, fcntl.LOCK_UN)
        except IOError:
            # If we couldn't get the lock, wait and retry
            print(f"Waiting for file lock on {file_path}, attempt {attempt+1}/{max_retries}")
            time.sleep(retry_delay * (2 ** attempt))  # Exponential backoff
    
    raise RuntimeError(f"Could not acquire lock on {file_path} after {max_retries} attempts")

def get_job_status():
    """Get the status of all configurations"""
    completed_file, running_file = get_job_status_files()
    
    # Get completed jobs with file lock
    def read_completed(f):
        return set(int(line.strip()) for line in f if line.strip())
    
    completed_ids = with_file_lock(completed_file, 'r', read_completed) if os.path.exists(completed_file) else set()
    
    # Get running jobs with file lock
    def read_running(f):
        return set(int(line.strip().split(',')[0]) for line in f if line.strip())
    
    running_ids = with_file_lock(running_file, 'r', read_running) if os.path.exists(running_file) else set()
    
    return completed_ids, running_ids

def show_next_config_id() -> int:
    """Get the next configuration ID that hasn't been run yet"""
    # Get completed and running jobs
    completed_ids, running_ids = get_job_status()
    
    # Get all configs
    configs = load_configs()
    all_ids = set(config["config_id"] for config in configs)
    
    # Find the first unused ID (not completed and not running)
    available_ids = sorted(all_ids - completed_ids - running_ids)
    
    if not available_ids:
        return -1  # No more configurations to run
    
    next_id = available_ids[0]
    
    return next_id

def get_next_config_id() -> int:
    """Get the next configuration ID that hasn't been run yet"""
    # Get the next configuration ID
    next_id = show_next_config_id()
    # Mark this ID as running
    mark_config_running(next_id)
    
    return next_id

def mark_config_running(config_id: int):
    """Mark a configuration as running with the current job ID"""
    _, running_file = get_job_status_files()
    slurm_job_id = os.environ.get('SLURM_JOB_ID', 'unknown')
    
    # Add to running jobs with file lock
    def write_running(f):
        f.write(f"{config_id},{slurm_job_id},{int(time.time())}\n")
    
    with_file_lock(running_file, 'a', write_running)

def mark_config_complete(config_id: int):
    """Mark a configuration as completed and remove from running"""
    completed_file, running_file = get_job_status_files()
    
    # Add to completed jobs with file lock
    def write_completed(f):
        f.write(f"{config_id}\n")
    
    with_file_lock(completed_file, 'a', write_completed)
    
    # Remove from running jobs with file lock
    def update_running(f):
        lines = f.readlines()
        f.seek(0)
        f.truncate()
        for line in lines:
            if line.strip() and int(line.strip().split(',')[0]) != config_id:
                f.write(line)
    
    with_file_lock(running_file, 'r+', update_running)

def get_running_jobs_info():
    """Get information about all running jobs"""
    _, running_file = get_job_status_files()
    
    # Read running jobs with file lock
    def read_running_info(f):
        running_jobs = []
        for line in f:
            if line.strip():
                parts = line.strip().split(',')
                if len(parts) >= 3:
                    running_jobs.append({
                        'config_id': int(parts[0]),
                        'slurm_job_id': parts[1],
                        'start_time': int(parts[2])
                    })
        return running_jobs
    
    return with_file_lock(running_file, 'r', read_running_info) if os.path.exists(running_file) else []

if __name__ == "__main__":
    # Check if parameters file exists
    if not os.path.exists("parameter_configs.json"):
        print("Parameter configurations file not found. Generating new configurations.")
        configs = generate_configs()
        save_configs(configs)
    else:
        print("Loading existing parameter configurations.")
        configs = load_configs()

    # Print some example configurations
    print(f"Generated {len(configs)} total configurations")
    print("\nExample configurations:")
    for i in range(min(5, len(configs))):
        config = configs[i]
        print(f"ID: {config['config_id']}, Name: {config['name']}")
        print(f"  - Model: {config['model_name']}, Hypoterm: {config['hypoterm']}")
        print(f"  - Learning Rate: {config['learning_rate']:.2e}, Batch Size: {config['batch_size']}")
        print(f"  - Epochs: {config['num_epochs']}, Rank: {config['lora_rank']}")
        print(f"  - Alpha: {config['lora_alpha']:.2f}, Dropout: {config['lora_dropout']:.2f}")
        print(f"  - Target Modules: {config['MLP_layers']}")
        print()
        
    # Show job status information
    completed_ids, running_ids = get_job_status()
    print(f"\nCompleted jobs: {len(completed_ids)}")
    print(f"Running jobs: {len(running_ids)}")
    
    # Show next available job
    next_id = show_next_config_id()
    if next_id >= 0:
        for config in configs:
            if config['config_id'] == next_id:
                print(f"\nNext available configuration: ID {next_id}, Name: {config['name']}")
                break
    else:
        print("\nNo more configurations available to run.")