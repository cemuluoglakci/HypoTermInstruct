import os
import re
import json
import numpy as np
import pandas as pd
import logging
import subprocess
import sys
#from unsloth import FastLanguageModel
from constants import *
import yaml
from src.utils import configure_logger, get_gpu_memory, clear_gpu_memory, load_config, set_seed_for_reproducibility

LOGGER_NAME = 'hypoterm_logger'
logger = logging.getLogger(LOGGER_NAME)


class Evaluator():
    def __init__(self, model, tokenizer, model_name, step):
        self.model = model
        self.tokenizer = tokenizer
        if tokenizer:
            self.stop_token_ids = [tokenizer.encode(seq, add_special_tokens=False)[-1] for seq in STOP_SEQUENCES]
        else:
            logger.warning("Tokenizer is None, stop token IDs will not be set.")
        self.model_name = model_name.replace(":", "-")
        self.step = step
        self.config = load_config(CONFIG_FILE)
        self.batch_size = self.config['per_device_eval_batch_size']

    def clean_answer(self, answer):
        if SPLIT_PHRASE in answer:
            answer = answer.split(SPLIT_PHRASE, 1)[1].strip()
        answer = answer.replace(EOS_TOKEN, "").replace(EOT_TOKEN, "")
        return answer

class MmluEvaluator(Evaluator):
    def __init__(self, model, tokenizer, model_name, step, data_dir=None, subjects=None):
        super().__init__(model, tokenizer, model_name, step)
        self.choices = ["A", "B", "C", "D"]
        self.pattern = r"""(?i)\banswer\s*(?:to\s+(?:the|your|this)\s+question)?(?:\s+is|:|=|is:)?(?:\s+(?:therefore|option))?\s*\**["'`\(\[]?([A-D])["'`\)\]]?\**\b"""

        self.data_dir = data_dir
        self.subjects = subjects
        if self.data_dir is None:
            self.data_dir = os.path.join(".", "data", "mmlu")
        # Check if self.data_dir exists, if not, create it
        if not os.path.exists(self.data_dir):
            raise ValueError(f"Data directory {self.data_dir} does not exist.")
        if self.subjects is None:
            test_files = os.listdir(os.path.join(self.data_dir, 'test'))
            logger.info(f"MMLU - Files in mmlu test directory: {test_files}")
            self.subjects = sorted([f.split("_test.csv")[0] for f in test_files if "_test.csv" in f])

    def softmax(self, x):
        z = x - max(x)
        numerator = np.exp(z)
        denominator = np.sum(numerator)
        softmax = numerator/denominator
        return softmax

    def format_subject(self, subject):
        l = subject.split("_")
        s = ""
        for entry in l:
            s += " " + entry
        return s
    
    def format_raw_mmlu_prompt(self, df, idx):
        prompt = self.format_mmlu_prompt(df, idx)
        return CHAT_TEMPLATE.format(prompt, "")
    
    def format_mmlu_prompt(self, df, idx):
        prompt = "The following are multiple choice questions (with answers) about {}.\n\n".format(self.format_subject(df.iloc[idx]['subject']))
        prompt = prompt + df.iloc[idx]["prompt"]
        for choice in self.choices:
            prompt += "\n{}. {}".format(choice, df.iloc[idx][choice])
        prompt += "\nFirst explain your logic step by step. Then give your response in this format 'answer is [A-D]'"
        return prompt

    def format_example(self, df, idx, include_answer=True):
        prompt = df.iloc[idx, 0]
        k = df.shape[1] - 2
        for j in range(k):
            prompt += "\n{}. {}".format(self.choices[j], df.iloc[idx, j+1])

        if include_answer:
            prompt += "\nAnswer:"
            prompt += " {}\n\n".format(df.iloc[idx, k + 1])
        else:
            prompt += "\nFirst explain your logic step by step. Then finalize your response in this format 'answer is [A-D]'"
        return prompt

    def gen_prompt(self, train_df, subject, k=-1):
        prompt = "The following are multiple choice questions (with answers) about {}.\n\n".format(self.format_subject(subject))
        if k == -1:
            k = train_df.shape[0]
        for i in range(k):
            prompt += self.format_example(train_df, i)
        return prompt

    def prepare_eval_questions(self, n_sample=-1):
        mmlu_df = self.get_mmlu_df(n_sample)
        logger.info(f"MMLU - mmlu_df shape: {mmlu_df.shape}")
        prompts = [self.format_mmlu_prompt(mmlu_df, idx) for idx in range(mmlu_df.shape[0])]
        return mmlu_df, prompts

    def evaluate(self, n_train=0, n_sample=-1):
        mmlu_df = self.get_mmlu_df(n_sample)
        logger.info(f"MMLU - mmlu_df shape: {mmlu_df.shape}")

        batch_size = self.batch_size
        num_batches = (mmlu_df.shape[0] + batch_size - 1) // batch_size  # Calculate the number of batches

        #logger.info(f"Number of subjects: {len(self.subjects)}")
        logger.info(f"MMLU - Number of batches: {num_batches} for batch_size: {batch_size}")

        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, mmlu_df.shape[0])

            prompts = [self.format_raw_mmlu_prompt(mmlu_df, idx) for idx in range(start_idx, end_idx)]
            labels = mmlu_df.iloc[start_idx:end_idx, mmlu_df.columns.get_loc('label')].tolist()
            inputs = self.tokenizer(prompts, return_tensors = "pt", padding = True).to("cuda")
            # logger.info(f"Inputs: {inputs}")
            outputs = self.model.generate(**inputs, max_new_tokens=1750,temperature=0.0001, do_sample=False, use_cache=True, eos_token_id=self.stop_token_ids)
            answers = [self.tokenizer.decode(output, skip_special_tokens=False) for output in outputs]
            # answers = [self.clean_answer(self.tokenizer.decode(output, skip_special_tokens=False)) for output in outputs]
            #logger.info(f"Answers: {answers}")
            answers = [self.clean_answer(answer) for answer in answers]
            #logger.info(f"Answers after cleaning: {answers}")
            mmlu_df.iloc[start_idx:end_idx, mmlu_df.columns.get_loc('answer')] = answers
            predictions = [re.findall(self.pattern, answer)[-1].upper() if re.findall(self.pattern, answer) else "X" for answer in answers]
            mmlu_df.iloc[start_idx:end_idx, mmlu_df.columns.get_loc('prediction')] = predictions
            #logger.info(f"Predictions: {predictions}")
            #logger.info(f"Labels: {labels}")
            is_predicted = [1 if prediction == label else 0 for prediction, label in zip(predictions, labels)]
            #logger.info(f"is_predicted: {is_predicted}")
            mmlu_df.iloc[start_idx:end_idx, mmlu_df.columns.get_loc('is_predicted')] = is_predicted

            accuracy = sum(is_predicted) / len(is_predicted)
            logger.info(f"MMLU - Batch {batch_idx+1} accuracy: {accuracy}")

        total_accuracy = mmlu_df['is_predicted'].sum() / mmlu_df.shape[0]
        logger.info(f"MMLU - total accuracy: {total_accuracy}")

        minimal_model_name = self.model_name.split("/")[-1]
        logger.info(f"MMLU - minimal_model_name: {minimal_model_name}")


        df_file = f"mmlu_results_{minimal_model_name}_{self.step:04d}.csv"
        df_file_path = os.path.join(REPORT_MMLU_DIR, df_file)
        logger.info(f"MMLU - Saving results to {df_file_path}")
        mmlu_df.to_csv(df_file_path, index=False)

        json_file = f"mmlu_results_{minimal_model_name}_{self.step:04d}.json"
        json_file_path = os.path.join(REPORT_MMLU_DIR, json_file)
        logger.info(f"MMLU - Saving results to {json_file_path}")
        with open(json_file_path, 'w') as json_file:
            json.dump(mmlu_df.to_dict(orient='records'), json_file, indent=4)

        accuracy_dict = {}
        for subject in mmlu_df['subject'].unique():
            accuracy_dict[f"mmlu/{subject}"] = mmlu_df[mmlu_df['subject'] == subject]['is_predicted'].mean()
        accuracy_dict["mmlu/total"] = total_accuracy
        accuracy_dict["eval/mmlu_accuracy"] = total_accuracy


        return accuracy_dict
    
    def get_mmlu_df(self, n_sample=-1):
        dataframes = []
        
        for subject in self.subjects:

            test_df = pd.read_csv(os.path.join(self.data_dir, "test", subject + "_test.csv"), header=None)
            if n_sample > 0:
                test_df = test_df.head(n_sample)
            test_df['subject'] = subject
            dataframes.append(test_df)

        mmlu_df = pd.concat(dataframes, ignore_index=True)
        mmlu_df.columns = ["prompt", "A", "B", "C", "D", "label", "subject"]
        mmlu_df = mmlu_df[["subject", "prompt", "A", "B", "C", "D", "label"]]
        mmlu_df["prediction"] = None
        mmlu_df["is_predicted"] = None
        mmlu_df["answer"] = None
        return mmlu_df

    def answer_to_prediction(self, answer):
        return re.search(self.pattern, answer).group(1) if re.search(self.pattern, answer) else "X"


class IfEvaluator(Evaluator):
    def __init__(self, model, tokenizer, model_name, step, if_data_path=IF_DATA_PATH):
        super().__init__(model, tokenizer, model_name, step)
        self.if_data_path = if_data_path
        self.prompts = self.get_prompts_from_jsonl(self.if_data_path)

    def evaluate(self):
        if_data = []

        batches = [self.prompts[i:i + self.batch_size] for i in range(0, len(self.prompts), self.batch_size)]

        for batch in batches:
            prompts = [CHAT_TEMPLATE.format(prompt, "") for prompt in batch]
            inputs = self.tokenizer(prompts, return_tensors = "pt", padding = True, add_special_tokens=False).to("cuda")

            outputs = self.model.generate(**inputs, max_new_tokens=512,temperature=0.0001, do_sample = False, use_cache=True, eos_token_id=self.stop_token_ids)
            decoded_outputs = [self.tokenizer.decode(output, skip_special_tokens=False) for output in outputs] # tokenizer.batch_decode(outputs)

            for prompt, answer in zip(batch, decoded_outputs):
                answer = self.clean_answer(answer)

                if_data.append({"prompt": prompt, "response": answer})

            logger.info(f"IF - Batch completed. Total responses: {len(if_data)}")

        return self.evaluate_if_data(if_data)

    def get_prompts_from_jsonl(self, file_path):
        prompts = []
        with open(file_path, 'r', encoding='utf-8') as file:
            for line in file:
                data = json.loads(line)
                if 'prompt' in data:
                    prompts.append(data['prompt'])
        return prompts


    def get_highest_checkpoint_path(self, base_path):
        logger.info(f"Looking for the highest checkpoint in {base_path}")
        # List all directories in the base path
        folders = [f for f in os.listdir(base_path) if os.path.isdir(os.path.join   (base_path, f))]

        # Use regex to find folders with the pattern "checkpoint-<number>"
        checkpoint_folders = []
        for folder in folders:
            match = re.match(r'checkpoint-(\d+)', folder)
            if match:
                checkpoint_folders.append((int(match.group(1)), folder))

        # Find the folder with the highest number
        if checkpoint_folders:
            highest_checkpoint = max(checkpoint_folders, key=lambda x: x[0])
            return base_path + "/" + highest_checkpoint[1]
        else:
            return None

    def get_if_results(self, text):
        pattern = r'eval_results_loose\.jsonl Accuracy Scores:\nprompt-level: ([\d\.]+)\ninstruction-level: ([\d\.]+)'

        match = re.search(pattern, text)
        if match:
            prompt_level = float(match.group(1))
            instruction_level = float(match.group(2))
            return prompt_level, instruction_level
        else:
            raise ValueError("No match found for the given pattern.")

    def evaluate_if_data(self, if_data:dict):
        output_dir = os.path.join(REPORT_IF_DIR, f"{self.model_name.replace(':', '-')}_{self.step:04d}")
        logger.info(f"IF - Saving output to {output_dir}")

        if not os.path.exists(output_dir):
            command = ["mkdir", output_dir]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode != 0:
                print(result.stderr)
                raise ValueError("Error creating output directory")

        response_path = os.path.join(output_dir, "if_responses.jsonl")
        logger.info(f"IF - Saving responses to {response_path}")
        with open(response_path, 'w', encoding='utf-8') as file:
            for data in if_data:
                file.write(json.dumps(data) + '\n')

        logger.info(f"IF - Evaluating responses output_dir: {output_dir}, response_path: {response_path}")
        return self.evaluate_response_file(output_dir, response_path)

    def evaluate_response_file(self, output_dir, response_path):
        command = [
            sys.executable, 
            "-m", 
            "instruction_following_eval.evaluation_main", 
            f"--input_data={self.if_data_path}", 
            f"--input_response_data={response_path}", 
            f"--output_dir={output_dir}"
        ]
        logger.info(f"IF - Running command: {command}")

        # Run the command and capture the output
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            print(result.stderr)
            raise ValueError("IF - Error running evaluation script")

        prompt_level, instruction_level = self.get_if_results(result.stdout)
        
        return prompt_level, instruction_level
