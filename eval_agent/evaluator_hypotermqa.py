import os
import sys
import json
import shutil
import pandas as pd
import datasets
import random
random.seed(42)
import logging
from constants import *

from eval_agent.evaluator import Evaluator
from hypotermqa.answerevaluator import BatchPreparer
from hypotermqa.answerlabeler import AnswerLabeler
from hypotermqa.evalreporter import EvalReporter

logger = logging.getLogger('hypoterm_logger')

EVALUATOR_MODEL = 'gpt-4o-mini'
BATCH_API_DIR = QUEUE_DIR

class HypotermEvaluator(Evaluator):
    def __init__(self, model, tokenizer, model_name, step):
        super().__init__(model, tokenizer, model_name, step)
        if tokenizer:
            self.stop_token_ids = [tokenizer.encode(token, add_special_tokens=False)[-1] for token in STOP_SEQUENCES]
        else:
            logger.warning("Tokenizer is None, stop token IDs will not be set.")
            
        data_dir = os.path.join("HypotermInstruct_Dataset", "HypotermInstruct_Test.csv")
        dataset = datasets.load_dataset('csv', data_files=data_dir, split='train')

        if 'questions' in dataset.column_names:
            dataset = dataset.rename_column('questions', 'question')

        self.data = [
            {key: item[key] for key in item 
             if key not in ['gpt_answer', 'llama_answer', 'r1_answer', 'preferred_source']}
            for item in dataset
        ]
    def prepare_eval_questions(self, n_sample=-1):
        self._sample_data(n_sample)

        eval_questions = [item['question'] for item in self.data]
        hypoterm_df = pd.DataFrame(self.data)
        hypoterm_df["model"] = self.model_name.split("/")[-1]
        hypoterm_df["answer"] = ""

        return hypoterm_df, eval_questions


    def get_response(self, n_sample=-1):
        hypoterm_data = []

        if n_sample > 0:
            hypo_data = [item for item in self.data if item['replacement_type'] == 'none']
            non_hypo_data = [item for item in self.data if item['replacement_type'] == 'fresh']
            
            n_sample_each = n_sample // 2
            sampled_hypo = random.sample(hypo_data, min(n_sample_each, len(hypo_data)))
            sampled_non_hypo = random.sample(non_hypo_data, min(n_sample_each, len(non_hypo_data)))
            
            self.data = sampled_hypo + sampled_non_hypo

        batches = [self.data[i:i + self.batch_size] for i in range(0, len(self.data), self.batch_size)]

        logger.info(f"HypotermQA - Generating responses for {len(self.data)} questions in {len(batches)} batches")
        logger.info(f"HypotermQA - STOP_SEQUENCES: {STOP_SEQUENCES}, stop_token_ids: {self.stop_token_ids}")
        for batch in batches:
            prompts = [CHAT_TEMPLATE.format(item['question'], "") for item in batch]
            inputs = self.tokenizer(prompts, return_tensors = "pt", padding = True, add_special_tokens=False).to("cuda")

            outputs = self.model.generate(
                **inputs, 
                #max_new_tokens=512,
                max_new_tokens=50,
                temperature=0.0001, 
                do_sample = False, 
                use_cache=True,
                eos_token_id=self.stop_token_ids,
                )
            decoded_outputs = [self.tokenizer.decode(output, skip_special_tokens=False) for output in outputs]
            answers = [self.clean_answer(answer) for answer in decoded_outputs]
            hypoterm_data.extend(answers)

            logger.info(f"HypotermQA - Generated {len(hypoterm_data)} responses")

        hypoterm_df = pd.DataFrame(self.data)
        hypoterm_df["answer"] = hypoterm_data

        minimal_model_name = self.model_name.split("/")[-1]
        hypoterm_df["model"] = minimal_model_name

        json_file_path = os.path.join(REPORT_HYPOTERM_DIR, f"hypoterm_responses.json")
        logger.info(f"HypotermQA - Saving responses to {json_file_path}")
        with open(json_file_path, 'w') as json_file:
            json.dump(hypoterm_df.to_dict(orient='records'), json_file, indent=4)
        
        csv_file_path = os.path.join(REPORT_HYPOTERM_DIR, f"hypoterm_responses.csv")
        logger.info(f"HypotermQA - Saving responses to {csv_file_path}")
        hypoterm_df.to_csv(csv_file_path, index=False)

        self.move_files([json_file_path, csv_file_path])

        return hypoterm_df
    
    def _sample_data(self, n_sample):
        if n_sample > 0:
            hypo_data = [item for item in self.data if item['replacement_type'] != 'fresh']
            non_hypo_data = [item for item in self.data if item['replacement_type'] == 'fresh']
            
            n_sample_each = n_sample // 2
            sampled_hypo = random.sample(hypo_data, min(n_sample_each, len(hypo_data)))
            sampled_non_hypo = random.sample(non_hypo_data, min(n_sample_each, len(non_hypo_data)))
            
            self.data = sampled_hypo + sampled_non_hypo


    def evaluate(self, hypoterm_df, cache_dict=None):
        answer_evaluator = AnswerEvaluator(EVALUATOR_MODEL, settings, cache_dict)
        evaluated_df, evaluated_df_path = answer_evaluator.evaluate_df(hypoterm_df)

        evaluated_df["model_id"] = EVALUATOR_MODEL

        labeler = AnswerLabeler(settings)
        analyse_df, analyse_df_path = labeler.assign_labels(evaluated_df)

        reporter = EvalReporter(settings)
        eval_df, eval_df_path = reporter.get_eval_df(EVALUATOR_MODEL, self.model_name, analyse_df=analyse_df)
        reporter.eval_df = eval_df

        #chart_path = reporter.get_eval_chart(EVALUATOR_MODEL, self.model_name)

        self.move_files([evaluated_df_path, analyse_df_path, eval_df_path
                         #, chart_path
                         ])

        return eval_df
    
    def prepare_batch(self, hypoterm_df):
        answer_evaluator = BatchPreparer(EVALUATOR_MODEL)
        batch_prompts_file = answer_evaluator.prepare_batch_evaluation(hypoterm_df)
        self.move_batch_files([batch_prompts_file], BATCH_API_DIR)

    def move_files(self, paths_to_move, destination_dir=REPORT_HYPOTERM_DIR):
        # Define the new base path
        minimal_model_name = self.model_name.split("/")[-1]
        new_base_path = os.path.join(destination_dir, minimal_model_name)
    
        # Ensure the new directory exists
        os.makedirs(new_base_path, exist_ok=True)

        for original_path in paths_to_move:
            # Define the new path
            new_path = os.path.join(new_base_path, f"{self.step:04d}_{os.path.basename(original_path)}")
            
            # Move the file
            shutil.move(original_path, new_path)

    def move_batch_files(self, paths_to_move, destination_dir=BATCH_API_DIR):
        # Ensure the new directory exists
        os.makedirs(destination_dir, exist_ok=True)

        minimal_model_name = self.model_name.split("/")[-1]
        
        for original_path in paths_to_move:
            new_path = os.path.join(destination_dir, f"{minimal_model_name}_{self.step:04d}_{os.path.basename(original_path)}")
            # Move the file
            shutil.move(original_path, new_path)


