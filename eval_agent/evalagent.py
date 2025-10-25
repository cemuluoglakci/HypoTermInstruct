from eval_agent.ollamaclient import OllamaClient
from eval_agent.unslothclient import UnslothClient
import os
import shutil
import logging
import json
import pickle
import traceback
import subprocess as sp
import gc
import time
import torch

from constants import *
import settings
from tools.filehandler import PrependFileHandler
from tools.parser import clean_llama_response
from tools.sync import rsync_to_remote

BATCH_EVAL_MODEL = "llama3.3-70b"
BATCH_SIZE = 32
HYPOTERM_BATCH_SIZE = 24
FACTSCORE_BATCH_SIZE = 12
 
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

class EvalAgent:
    def __init__(self, job_id, model_name=BATCH_EVAL_MODEL, port=11434):
        self.job_id = job_id
        self.logger = self.setup_logger(self.job_id)
        self.lm = OllamaClient(model_name=model_name, port=port)
        
    def setup_logger(self, job_id, logger_name='eval_agent_logger'):
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.DEBUG)

        log_file_path = os.path.join(OUT_DIR, logger_name.replace("_logger", "")+'.log')
        print(f"Log file path: {log_file_path}")
        file_handler = PrependFileHandler(log_file_path, when='midnight', interval=1)
        file_handler.setLevel(logging.DEBUG)

        formatter = logging.Formatter(f'%(asctime)s - {job_id} - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.propagate = False

        return logger

    def process_queue(self):
        self.logger.info("EVAL-AGENT - Starting to process queue...\n\n###\n\n")
        files = self.get_prioritized_files()

        while len(files) > 0:
            file = files[0]

            self.logger.info(f"EVAL-AGENT - {len(files)} files in queue.Processing file: {file}")

            src_path = os.path.join(QUEUE_DIR, file)
            temp_path = os.path.join(PROCESSING_DIR, file)
            dst_path = os.path.join(EVALUATING_DIR, file)
            output_path = dst_path.replace("input", "output")
            cache_path = dst_path.replace("input", "cache")

            # sent a copy of the file to remote archive server
            rsync_success, rsync_msg = rsync_to_remote(src_path, settings.archive_dest, self.logger)

            shutil.move(src_path, temp_path)

            try:
                self.get_metadata_from_filename(file)
                self.logger.info(f"EVAL-AGENT - Model: {self.model_name}, Step: {self.step}, Eval Type: {self.eval_type}")

                output_data = []
                cache_dict = {}
                with open(temp_path, "r") as src_file:
                    total_lines = len(src_file.readlines())
                    src_file.seek(0)
                    self.logger.info(f"total lines: {total_lines}")
                    
                    for i, line in enumerate(src_file):
                        if i % 100 == 0:
                            self.logger.info(f"EVAL-AGENT - Processing line {i}/{total_lines}")
                        data = json.loads(line)
                        messages = data["body"]["messages"]

                        id = data["custom_id"]
                        response = self.lm.generate(prompt=messages)

                        if response["done"] != True:
                            self.logger.warning(f"Response not done for {id} \nResponse: {response}")

                        result = {"custom_id": id, "response": response}


                        cache_dict[str(messages)] = response["message"]["content"]
                        output_data.append(result)
                        break


                with open(output_path, "w") as dst_file:
                    for data in output_data:
                        dst_file.write(json.dumps(data) + "\n")

                with open(cache_path, "w") as cache_file:
                    json.dump(cache_dict, cache_file)

                shutil.move(temp_path, dst_path)

            except Exception as e:
                self.logger.error(f"EVAL-AGENT - Exception: {e}")
                #detail of the exception
                error_traceback = traceback.format_exc()
                self.logger.error(f"EVAL-AGENT - Traceback: {error_traceback}")

                # move the file to the error directory
                error_path = os.path.join(QUEUE_DIR, "error", file)

            self.logger.info(f"EVAL-AGENT - Finished processing file: {file}")
            files = self.get_prioritized_files()

        self.logger.info("No files in queue to process.")
        return



    def get_prioritized_files(self):
        """
        Get files from queue directory with 'atomize' files prioritized.

        Returns:
            list: Sorted list of files with 'atomize' files first
        """
        all_files = [f for f in os.listdir(QUEUE_DIR) if os.path.isfile(os.path.join(QUEUE_DIR, f))]

        # Split files into priority (atomize) and regular files
        atomize_files = [f for f in all_files if "atomize" in f]
        regular_files = [f for f in all_files if "atomize" not in f]

        # Sort each list separately
        atomize_files.sort()
        regular_files.sort()

        files = atomize_files + regular_files
        self.logger.info(f"EVAL-AGENT - {len(files)} files in queue. Atomize file count: {len(atomize_files)}")

        return files

    def get_metadata_from_filename(self, file):
        metadata_list = file.split("_")
        self.model_name = metadata_list[0]
        self.step = int(metadata_list[1])
        self.eval_type = metadata_list[2]

class EvalAgentBatch(EvalAgent):
    def __init__(self, job_id, model_name=BATCH_EVAL_MODEL):
        super().__init__(job_id, model_name=model_name)
        self.lm = UnslothClient(model_name=model_name, logger=self.logger)

    def process_queue(self, initial_batch_size=BATCH_SIZE):
        self.logger.info("EVAL-AGENT - Starting to batch process queue...\n\n###\n\n")
        files = self.get_prioritized_files()

        while len(files) > 0:
            file = files[0]
            self.logger.info(f"EVAL-AGENT - {len(files)} files in queue. Processing file: {file}")

            src_path = os.path.join(QUEUE_DIR, file)
            temp_path = os.path.join(PROCESSING_DIR, file)
            dst_path = os.path.join(EVALUATING_DIR, file)
            output_path = dst_path.replace("input", "output")
            cache_path = dst_path.replace("input", "cache")

            # Send a copy to remote archive server

            shutil.move(src_path, temp_path)

            try:
                self.get_metadata_from_filename(file)
                self.logger.info(f"EVAL-AGENT - Model: {self.model_name}, Step: {self.step}, Eval Type: {self.eval_type}")

                output_data = []
                cache_dict = {}

                with open(temp_path, "r") as src_file:
                    all_lines = src_file.readlines()
                    total_lines = len(all_lines)
                    self.logger.info(f"Total lines: {total_lines}")

                    # Set batch size based on eval type
                    if "hypoterm" in self.eval_type:
                        base_batch_size = HYPOTERM_BATCH_SIZE
                    elif "factscore" in self.eval_type:
                        base_batch_size = FACTSCORE_BATCH_SIZE
                    else:
                        base_batch_size = initial_batch_size

                    self.logger.info(f"EVAL-AGENT - Base batch size: {base_batch_size}")

                    i = 0
                    while i < total_lines:
                        current_batch_size = base_batch_size
                        batch_processed = False

                        # Keep trying with smaller batch sizes until successful
                        while not batch_processed and current_batch_size >= 1:
                            try:
                                end_idx = min(i + current_batch_size, total_lines)
                                self.logger.info(f"EVAL-AGENT - {self.model_name} - {self.eval_type} - Lines {i}-{end_idx}/{total_lines}")

                                lines = all_lines[i:end_idx]
                                messages_list = [json.loads(line)["body"]["messages"] for line in lines]
                                ids = [json.loads(line)["custom_id"] for line in lines]

                                # Generate responses
                                response_list = self.lm.generate(messages_list=messages_list)
                                cleaned_responses = [clean_llama_response(response) for response in response_list]

                                # Create results and update cache
                                result_list = [{"custom_id": id, "response": response} for id, response in zip(ids, cleaned_responses)]
                                output_data.extend(result_list)

                                sub_dict = {str(messages): response for messages, response in zip(messages_list, cleaned_responses)}
                                cache_dict.update(sub_dict)

                                # Mark this batch as successfully processed
                                batch_processed = True
                                i += current_batch_size

                                # Free up memory after processing batch
                                clear_gpu_memory()

                            except (MemoryError, torch.cuda.OutOfMemoryError, RuntimeError) as e:
                                # Check if it's an OOM error (either direct or as RuntimeError)
                                is_oom = isinstance(e, (MemoryError, torch.cuda.OutOfMemoryError)) or "CUDA out of memory" in str(e)

                                if is_oom and current_batch_size > 1:
                                    # Cut batch size in half and retry
                                    new_batch_size = max(1, current_batch_size // 2)
                                    self.logger.warning(f"EVAL-AGENT - OOM error with batch size {current_batch_size}. Reducing to  {new_batch_size}")
                                    current_batch_size = new_batch_size

                                    # Clear GPU memory before retry
                                    clear_gpu_memory()
                                else:
                                    # If not an OOM error or batch size is already 1, propagate the exception
                                    self.logger.error(f"EVAL-AGENT - Unrecoverable error: {e}")
                                    raise
                                
                # Write outputs to files
                self.logger.info(f"EVAL-AGENT - Writing {len(output_data)} results to output file")
                with open(output_path, "w") as dst_file:
                    for data in output_data:
                        dst_file.write(json.dumps(data) + "\n")

                with open(cache_path, "w") as cache_file:
                    json.dump(cache_dict, cache_file)

                shutil.move(temp_path, dst_path)
                self.logger.info(f"EVAL-AGENT - Finished processing file: {file}")

            except Exception as e:
                self.logger.error(f"EVAL-AGENT - Exception: {e}")
                error_traceback = traceback.format_exc()
                self.logger.error(f"EVAL-AGENT - Traceback: {error_traceback}")

                # Move file to error directory
                error_path = os.path.join(QUEUE_DIR, "error", file)
                os.makedirs(os.path.dirname(error_path), exist_ok=True)
                shutil.move(temp_path, error_path)
                self.logger.error(f"EVAL-AGENT - Moved file to error directory: {error_path}")

            files = self.get_prioritized_files()

        self.logger.info("No files in queue to process.")
        return

    def process_queue_unhandled_oom(self, initial_batch_size=BATCH_SIZE):
        self.logger.info("EVAL-AGENT - Starting to batch process queue...\n\n###\n\n")
        files = self.get_prioritized_files()
    
        while len(files) > 0:
            file = files[0]
    
            self.logger.info(f"EVAL-AGENT - {len(files)} files in queue.Processing file: {file} ")
    
            src_path = os.path.join(QUEUE_DIR, file)
            temp_path = os.path.join(PROCESSING_DIR, file)
            dst_path = os.path.join(EVALUATING_DIR, file)
            output_path = dst_path.replace("input", "output")
            cache_path = dst_path.replace("input", "cache")

            shutil.move(src_path, temp_path)
    
            try:
                self.get_metadata_from_filename(file)
                self.logger.info(f"EVAL-AGENT - Model: {self.model_name}, Step: {self.step}, Eval Type: {self.eval_type}")
    
                output_data = []
                cache_dict = {}
                with open(temp_path, "r") as src_file:
                    all_lines = src_file.readlines()
                    total_lines = len(all_lines)
                    self.logger.info(f"total lines: {total_lines}")
                    
                    current_batch_size = initial_batch_size
                    if "hypoterm" in self.eval_type:
                        current_batch_size = HYPOTERM_BATCH_SIZE

                    self.logger.info(f"EVAL-AGENT - Initial batch size: {current_batch_size}")

                    i = 0
                    while i < total_lines:
                        try:
                            self.logger.info(f"EVAL-AGENT - {self.model_name} - {self.eval_type} - Processing lines {i}-{i +current_batch_size}/{total_lines}")
                            self.logger.info(f"EVAL-AGENT - Using batch size: {current_batch_size}")

                            lines = all_lines[i:i+current_batch_size]

                            messages_list = [json.loads(line)["body"]["messages"] for line in lines]
                            ids = [json.loads(line)["custom_id"] for line in lines]

                            response_list = self.lm.generate(messages_list=messages_list)

                            cleaned_responses = [clean_llama_response(response) for response in response_list]

                            result_list = [ {"custom_id": id, "response": response} for id,     response in zip(ids, cleaned_responses) ]
                            output_data.extend(result_list)

                            sub_dict = {str(messages): response for messages, response in zip(messages_list, cleaned_responses)}
                            cache_dict.update(sub_dict)

                        except MemoryError as me:
                            self.logger.error(f"EVAL-AGENT - MemoryError during batch processing: {me}")
                            # cut the batch size in half and retry


                        except Exception as e:
                            self.logger.error(f"EVAL-AGENT - Exception during batch processing: {e}")
                            #detail of the exception
                            error_traceback = traceback.format_exc()
                            self.logger.error(f"EVAL-AGENT - Traceback: {error_traceback}")
                            # If an error occurs, break out of the loop to handle the file
                            break

                        i += current_batch_size

    
                with open(output_path, "w") as dst_file:
                    for data in output_data:
                        dst_file.write(json.dumps(data) + "\n")
    
                with open(cache_path, "w") as cache_file:
                    json.dump(cache_dict, cache_file)
    
                shutil.move(temp_path, dst_path)
    
            except Exception as e:
                self.logger.error(f"EVAL-AGENT - Exception: {e}")
                #detail of the exception
                error_traceback = traceback.format_exc()
                self.logger.error(f"EVAL-AGENT - Traceback: {error_traceback}")
    
                # move the file to the error directory
                error_path = os.path.join(QUEUE_DIR, "error", file)
    
            self.logger.info(f"EVAL-AGENT - Finished processing file: {file}")
            files = self.get_prioritized_files()
    
        self.logger.info("No files in queue to process.")
        return



    def process_queue_batch(self, batch_size=4):
        self.logger.info("EVAL-AGENT - Starting to batch process queue...\n\n###\n\n")
        files = self.get_prioritized_files()

        while len(files) > 0:
            file = files[0]

            self.logger.info(f"EVAL-AGENT - {len(files)} files in queue.Processing file: {file}")

            src_path = os.path.join(QUEUE_DIR, file)
            temp_path = os.path.join(PROCESSING_DIR, file)
            dst_path = os.path.join(EVALUATING_DIR, file)
            output_path = dst_path.replace("input", "output")
            cache_path = dst_path.replace("input", "cache")

            # sent a copy of the file to remote archive server
            #rsync_success, rsync_msg = rsync_to_remote(src_path, settings.archive_dest, self.logger)

            shutil.move(src_path, temp_path)

            try:
                self.get_metadata_from_filename(file)
                self.logger.info(f"EVAL-AGENT - Model: {self.model_name}, Step: {self.step}, Eval Type: {self.eval_type}")

                output_data = []
                cache_dict = {}
                with open(temp_path, "r") as src_file:
                    total_lines = len(src_file.readlines())
                    src_file.seek(0)
                    self.logger.info(f"total lines: {total_lines}")
                    
                    #for i, line in enumerate(src_file):
                    for i in range(0, total_lines, batch_size):
                        #if i % 10 == 0:
                        self.logger.info(f"EVAL-AGENT - Processing lines {i}-{i+batch_size}/{total_lines}")
                        self.logger.info(f"Free GPU memory: {get_gpu_memory()}")

                        lines = src_file.readlines()[i:i+batch_size]

                        messages_list = [json.loads(line)["body"]["messages"] for line in lines]
                        ids = [json.loads(line)["custom_id"] for line in lines]
                        

                        response_list = self.lm.generate(messages_list=messages_list)

                        failed_responses = [response for response in response_list if response["done"] != True]
                        if len(failed_responses) > 0:
                            self.logger.warning(f"Response not done for Responses: \n{failed_responses}")

                        result_list = [ {"custom_id": id, "response": response} for id, response in zip(ids, response_list) ]
                        output_data.extend(result_list)

                        sub_dict = {str(messages): response["message"]["content"] for messages, response in zip(messages_list, response_list)}
                        cache_dict.update(sub_dict)

                with open(output_path, "w") as dst_file:
                    for data in output_data:
                        dst_file.write(json.dumps(data) + "\n")

                with open(cache_path, "w") as cache_file:
                    json.dump(cache_dict, cache_file)

                shutil.move(temp_path, dst_path)

            except Exception as e:
                self.logger.error(f"EVAL-AGENT - Exception: {e}")
                #detail of the exception
                error_traceback = traceback.format_exc()
                self.logger.error(f"EVAL-AGENT - Traceback: {error_traceback}")

                # move the file to the error directory
                error_path = os.path.join(QUEUE_DIR, "error", file)

            self.logger.info(f"EVAL-AGENT - Finished processing file: {file}")
            files = self.get_prioritized_files()

        self.logger.info("No files in queue to process.")
        return