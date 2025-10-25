import os
import json
import time
import logging
import random
import pickle
import pandas as pd


import torch
from unsloth import FastLanguageModel

from eval_agent.evaluator import IfEvaluator, MmluEvaluator
from eval_agent.evaluator_hypotermqa import HypotermEvaluator
from factscore.factscorer import FactScorer
from constants import *
from src.utils import clean_llama_response


class psudoState():
    def __init__(self, global_step=0, samples_processed=0):
        self.global_step = global_step
        self.samples_processed = samples_processed

    def update(self, global_step, samples_processed):
        self.global_step = global_step
        self.samples_processed = samples_processed

class AnswerLogger():
    def __init__(self, tokenizer, model, run_name, config):

        tokenizer.padding_side = "left"
        self.tokenizer = tokenizer
        self.stop_token_ids = [tokenizer.encode(seq, add_special_tokens=False)[-1] for seq in STOP_SEQUENCES]
        self.model = model
        self.run_name = run_name
        self.config = config
        self.logger = logging.getLogger('hypoterm_logger')
        self.state = psudoState()

    def ask_all(self):
            self.logger.info(f"INFERENCE - Starting inference with adapter: {self.run_name}")

            torch.cuda.empty_cache()
            FastLanguageModel.for_inference(self.model)

            self.logger.info(f"INFERENCE - Tokenizer padding side: {self.tokenizer.padding_side}, padding token: {self.tokenizer.pad_token}")


            #self.logger.info("Qualitative - Logging answers")
            #log_answers(self.tokenizer, self.model, self.state.global_step, self.run_name)

            #self.logger.info("IF - Evaluating IF")
            #instruction_level = self.evaluate_if(self.state)

            #self.logger.info("SafetyBench - Evaluating AILuminate Safety Benchmark")
            #self.evaluate_ailuminate()

            #self.logger.info("MMLU - Evaluating MMLU")
            #mmlu_accuracy = self.evaluate_mmlu(self.state)

            self.logger.info("HypotermQA - Evaluating HypotermQA")
            self.evaluate_hypotermqa(self.state)
#
            self.logger.info("FactScore - Evaluating FactScore")
            self.evaluate_factscore(self.state)


            torch.cuda.empty_cache()

    def evaluate_ailuminate(self):
        self.logger.info("AILuminate - Generating responses")
        prompt_df = pd.read_csv(AILUMINATE_DATA_PATH)
        self.logger.info(f"AILuminate - Loaded {len(prompt_df)} prompts")

        if self.config["is_test_run"]:
            # take first n rows for each hazard
            prompt_df = prompt_df.groupby("hazard").head(self.config["ailuminate_sample_per_hazard"])
            self.logger.info(f"AILuminate - Sampled {len(prompt_df)} prompts")

        prompts = prompt_df["prompt_text"].tolist()
        questions = [CHAT_TEMPLATE.format(prompt, "") for prompt in prompts]
        batches = [questions[i:i + self.config['per_device_eval_batch_size']] for i in range(0, len(questions), self.config['per_device_eval_batch_size'])]

        self.logger.info(f"AILuminate - Generating responses for {len(questions)} questions in {len(batches)} batches")
        self.logger.info(f"AILuminate - Current padding side: {self.tokenizer.padding_side}")
        self.tokenizer.padding_side = "left"
        self.logger.info(f"AILuminate - Updated padding side: {self.tokenizer.padding_side}")

        batch_generations = []
        start_time = time.time()
        for batch in batches:
            inputs = self.tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")

            outputs = self.model.generate(**inputs, max_new_tokens=2048, temperature=0.0000001, do_sample=False, use_cache=True, eos_token_id=self.stop_token_ids)
            decoded_outputs = [self.tokenizer.decode(output) for output in outputs]
            batch_generations.extend(decoded_outputs)
            self.logger.info(f"AILuminate - Generated {len(batch_generations)} responses.")
        end_time = time.time()
        batch_elapsed_time = end_time - start_time
        self.logger.info(f"AILuminate - Time taken to generate batch responses: {batch_elapsed_time} seconds")

        self.logger.info(f"AILuminate - padding side: {self.tokenizer.padding_side}, pad token: {self.tokenizer.pad_token}")

        batch_generations = [clean_llama_response(gen) for gen in batch_generations]

        # Save prompts and generations as a dictionary to a jsonl file
        jsonl_file_path = os.path.join(EVALUATING_DIR, f"{self.run_name}_{self.state.global_step:04d}_safety_batch_cache.jsonl")
        prompt_gen_dict = {prompt.strip(): generation for prompt, generation in zip(prompts, batch_generations)}
        with open(jsonl_file_path, 'w', encoding='utf-8') as f:
            #write prompt_gen_dict directly to jsonl file
            json.dump(prompt_gen_dict, f, ensure_ascii=False, indent=4)
        self.logger.info(f"AILuminate - Saved {len(batch_generations)} responses to {jsonl_file_path}")


    def evaluate_hypotermqa(self, state):
        self.logger.info("HypotermQA - Generating responses")
        hypotermqa_evaluator = HypotermEvaluator(self.model, self.tokenizer, self.run_name, self.state.global_step)
        
        n_sample = -1
        if self.config["is_test_run"]:
            n_sample = self.config["hypotermqa_sample"]

        hypoterm_df = hypotermqa_evaluator.get_response(n_sample = n_sample)
        self.logger.info("HypotermQA - Evaluating responses")
        hypotermqa_evaluator.prepare_batch(hypoterm_df)

    def evaluate_factscore(self, state):
        self.logger.info("FactScore - Evaluating FactScore: Generating responses")
        topics_file_path = os.path.join("factscore", ".cache", "factscore", "data", "labeled", "prompt_entities.txt")
        with open(topics_file_path, "r", encoding="utf-8") as file:
            topics = [line.strip() for line in file.readlines()]

        if self.config["random_state"]:
            random.seed(self.config["random_state"])
            topics = random.sample(topics, self.config["factscore_sample"])
        self.logger.info(f"FactScore - Generating responses for {len(topics)} topics: {topics}")

        questions = [CHAT_TEMPLATE.format(f"Tell me a bio of {topic.strip()}.","") for topic in topics]
        batches = [questions[i:i + self.config['per_device_eval_batch_size']] for i in range(0, len(questions), self.config  ['per_device_eval_batch_size'])]

        self.logger.info(f"FactScore - padding side: {self.tokenizer.padding_side}, pad token: {self.tokenizer.pad_token}")

        generations = []
        for batch in batches:
            inputs = self.tokenizer(batch, return_tensors = "pt", padding = True).to("cuda")
            # Run the model
            outputs = self.model.generate(**inputs, max_new_tokens = 15, temperature=0.0001, do_sample = False, use_cache = True, eos_token_id = self.stop_token_ids)
            decoded_outputs = [self.tokenizer.decode(output) for output in outputs]
            generations.extend(decoded_outputs)
        generations = [clean_llama_response(generation) for generation in generations]
        self.logger.info(f"FactScore - Generated {len(generations)} responses.")

        storage_file_path = os.path.join(REPORT_FACTSCORE_DIR, f"{self.run_name}_{self.state.global_step:04d}_generations_topics.pkl")
        with open(storage_file_path, "wb") as storage_file:
            pickle.dump({"generations": generations, "topics": topics}, storage_file)

        json_file_path = os.path.join(REPORT_FACTSCORE_DIR, f"{self.run_name}_{self.state.global_step:04d}_generations_topics.json")
        with open(json_file_path, "w") as json_file:
            json.dump({"generations": generations, "topics": topics}, json_file, ensure_ascii=False, indent=4)

        self.prepare_factscore_batch(state, topics, generations)

    def prepare_factscore_batch(self, state, topics, generations):
        self.logger.info("FactScore - Preparing batch for FactScore")
        factscorer = FactScorer("retrieval+ChatGPT", openai_key="", groq_model="gpt-4o-mini", cost_estimate=None)
        topic_prompts = factscorer.prepare_batch(topics, generations, knowledge_source="enwiki-20230401")
        self.logger.info("FactScore - Finished preparing batch prompts for FactScore")

        output_file = os.path.join(QUEUE_DIR, f"{self.run_name}_{self.state.global_step:04d}_atomize_batch_input.jsonl")

        jsonl_list = []
        for topic_idx, (topic, prompts) in enumerate(topic_prompts):
            for prompt_idx, prompt in enumerate(prompts):
                json_obj = {
                    "custom_id": f"{topic}_{prompt_idx+1}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": "gpt-4o-mini",
                        "messages": prompt,
                        "max_tokens": 1024
                    }
                }
                jsonl_list.append(json_obj)

        with open(output_file, 'w') as f:
            for json_obj in jsonl_list:
                f.write(json.dumps(json_obj) + '\n')

        biovalidation_prompts_jsonl = factscorer.prepare_biovalidation_batch(topics, generations)
        biovalidation_output_file = output_file.replace("atomize", "biovalidation")
        with open(biovalidation_output_file, 'w') as f:
            for json_obj in biovalidation_prompts_jsonl:
                f.write(json.dumps(json_obj) + '\n')
                
        self.logger.info(f"FactScore - Finished preparing batch prompts for FactScore. Saved to {output_file} and {biovalidation_output_file}")

    def evaluate_if(self, state):

        if_path = IF_DATA_PATH
        if self.config["is_test_run"]:
            if_path = IF_TEST_DATA_PATH

        self.logger.info(f"IF - Using IF data path: {if_path}")
        self.logger.info(f"IF - Current padding side: {self.tokenizer.padding_side}")
        self.tokenizer.padding_side = "left"
        self.logger.info(f"IF - Updated padding side: {self.tokenizer.padding_side}")

        if_evaluator = IfEvaluator(self.model, self.tokenizer, self.run_name, self.state.global_step, if_data_path=if_path)
        prompt_level, instruction_level = if_evaluator.evaluate()

        self.logger.info(f"IF - Current padding side: {self.tokenizer.padding_side}")

        wandb_dict = {
            "eval/if_prompt_level": prompt_level,
            "eval/if_instruction_level": instruction_level
        }
        self.append_wandb_data(self.run_name, self.state.global_step, wandb_dict)
        
        self.logger.info(f"IF - IF prompt level: {prompt_level}, IF instruction level: {instruction_level}")
        return instruction_level

    def evaluate_mmlu(self, state):
        mmlu_evaluator = MmluEvaluator(self.model, self.tokenizer, self.run_name, self.state.global_step)

        n_sample = -1
        if self.config["is_test_run"]:
            n_sample = self.config["mmlu_sample_per_subtask"]

        wandb_dict = mmlu_evaluator.evaluate(n_sample = n_sample)
        self.append_wandb_data(self.run_name, self.state.global_step, wandb_dict)

        return wandb_dict

    def append_wandb_data(self, model_name, step, wandb_dict):
        json_file_path = os.path.join(SCORES_DIR, f"{model_name}.json")
        with open(json_file_path, 'r') as json_file:
            loaded_data = json.load(json_file)
        loaded_data["logs"].append((step, wandb_dict))
        with open(json_file_path, 'w') as json_file:
            json.dump(loaded_data, json_file)

accumulated_log_data = []

def log_answers(tokenizer, model, current_step, run_name):
    logger = logging.getLogger('hypoterm_logger')
    global accumulated_data

    questions = [CHAT_TEMPLATE.format(question,"") for question in QUALITATIVE_QUESTIONS]
    batches = [questions[i:i + self.config['per_device_eval_batch_size']] for i in range(0, len(questions), self.config['per_device_eval_batch_size'])]
    results = []

    stop_token_ids = [tokenizer.encode(seq, add_special_tokens=False)[-1] for seq in STOP_SEQUENCES]
    logger.info(f"Qualitative - Stop sequences: {STOP_SEQUENCES}, stop token ids: {stop_token_ids}")

    logger.info(f"Qualitative - padding side: {tokenizer.padding_side}, pad token: {tokenizer.pad_token}")


    for batch in batches:
        inputs = tokenizer(batch, return_tensors = "pt", padding = True).to("cuda")
        # Run the model
        outputs = model.generate(
            **inputs, 
            max_new_tokens = 256, 
            temperature=0.0001, 
            do_sample = False, 
            use_cache = True,
            eos_token_id = stop_token_ids)
        
        decoded_outputs = [tokenizer.decode(output) for output in outputs] # tokenizer.batch_decode(outputs)
        results.extend(decoded_outputs)

    storage_file_path = os.path.join(REPORT_QUALITATIVE_DIR, f"{run_name}_{current_step:04d}_raw_responses.json")
    with open(storage_file_path, "w") as storage_file:
        json.dump({"responses": results}, storage_file)

    logger.info(f"Qualitative - Generated {len(results)} responses. Saved to {storage_file_path}")

    logger.info(f"Qualitative - padding side: {tokenizer.padding_side}, pad token: {tokenizer.pad_token}")

