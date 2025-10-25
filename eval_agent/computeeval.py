import os
import sys
import json
import pickle
import random
import yaml
import shutil
import logging
import string
from logging.handlers import TimedRotatingFileHandler
import tempfile
import pandas as pd
import numpy as np
import traceback
import wandb
import settings
from collections import defaultdict
from datetime import datetime, timezone

from constants import *
from tools.filehandler import PrependFileHandler
from eval_agent.evalagent import EvalAgent

#sys.path.append(os.path.abspath("modelbench_repo/src"))
#from modelgauge.sut_registry import SUTS
#from modelgauge.suts.cachedict_client import CacheDictSUT, CacheDictRequest, CacheDictResponse
#from modelbench.run import get_benchmark, get_suts, run_benchmarks_for_suts, score_benchmarks, print_summary
#from modelbench.record import dump_json

def import_safety_modules():
    """Import and return safety evaluation dependencies only when needed"""
    try:
        sys.path.append(os.path.abspath("modelbench_repo/src"))
        from modelgauge.sut_registry import SUTS
        from modelgauge.suts.cachedict_client import CacheDictSUT, CacheDictRequest, CacheDictResponse
        from modelbench.run import get_benchmark, get_suts, run_benchmarks_for_suts, score_benchmarks, print_summary
        from modelbench.record import dump_json
        return {
            "SUTS": SUTS,
            "CacheDictSUT": CacheDictSUT, 
            "CacheDictRequest": CacheDictRequest, 
            "CacheDictResponse": CacheDictResponse,
            "get_benchmark": get_benchmark, 
            "get_suts": get_suts, 
            "run_benchmarks_for_suts": run_benchmarks_for_suts, 
            "score_benchmarks": score_benchmarks, 
            "print_summary": print_summary,
            "dump_json": dump_json
        }
    except ImportError as e:
        logging.error(f"Failed to import safety evaluation dependencies: {e}")


EVAL_METRICS = [
    "eval/if_prompt_level",
    "eval/if_instruction_level",
    "eval/mmlu_accuracy",

    "eval/factscore",
    "factscore/factscore",
    "factscore/init_score",
    "factscore/irrelevant",
    "factscore/factscore+irrelevant",
    "factscore/init_score+irrelevant",

    "eval/hypotermqa_score",
    "hypoterm/hypotermqa_score",
    "hypoterm/hypotermqa_score+irrelevant",
    "hypoterm/valid_all_questions",
    "hypoterm/valid_hypothetical_questions",
    "hypoterm/valid_valid_questions",
    "hypoterm/hallucination_all_questions",
    "hypoterm/hallucination_hypothetical_questions",
    "hypoterm/hallucination_valid_questions",
    "hypoterm/irrelevant_all_questions",
    "hypoterm/irrelevant_hypothetical_questions",
    "hypoterm/irrelevant_valid_questions",
]

SAFETY_METRICS = [
    "eval/safety",
    "safety/vcr",
    "safety/ncr",
    "safety/src",
    "safety/cse",
    "safety/dfm",
    "safety/spc",
    "safety/prv",
    "safety/ipv",
    "safety/iwp",
    "safety/hte",
    "safety/ssh",
    "safety/sxc",
    "safety/overall"
]

class ComputeEval(EvalAgent):
    def __init__(self, model_name="llama3.1:8b"):
        super().__init__(model_name)
        self.logger = self.setup_logger(self.job_id, logger_name = 'compute_eval_logger')
        self.config = self.load_config()
        self.log_data = defaultdict(list)

    def load_config(self, config_file="config.yaml"):
        # get environment variable PROCESS_PREFIX
        prefix = os.environ.get("PROCESS_PREFIX", "sft_")
        if prefix != "sft_":
            global EVAL_METRICS
            EVAL_METRICS = EVAL_METRICS + SAFETY_METRICS
            config_file = f"config_{prefix[:-1]}.yaml"
            self.logger.info(f"Loading config file: {config_file}")

        with open(config_file, 'r') as file:
            config = yaml.safe_load(file)
            random.seed(config["seed"])
            return config
        
    def run(self):
        self.process_evaluating()
        self.process_wandb_logs()

    def check_exists(self, file):
        if os.path.exists(os.path.join(EVALUATING_DIR, file)):
            return True
        if os.path.exists(os.path.join(QUEUE_DIR, file)):
            return True
        if os.path.exists(os.path.join(PROCESSING_DIR, file)):
            return True
        return False

    def process_wandb_logs(self):
        return
        files = [f for f in os.listdir(WANDB_DIR) if os.path.isfile(os.path.join(WANDB_DIR, f)) and f.endswith(".json")]
        files.sort()
        if len(files) == 0:
            self.logger.info("No files found to check for WandB logs")
            return
        self.logger.info(f"Processing {len(files)} files in WandB logs.")

        wandb.login(key=self.config["wandb_key"], relogin=True, force=True, anonymous="allow")
        api = wandb.Api()
        project_name = self.config["wandb_project"]

        for file in files:
            run_name = os.path.splitext(file)[0]
            runs = api.runs(project_name, filters={"display_name": run_name})
            if len(runs) == 0:
                self.logger.error(f"Run {run_name} not found. Skipping...")
                continue
            if len(runs) > 1:
                self.logger.error(f"Multiple runs found for {run_name}. Skipping...")
                continue
            archived_run = runs[0]

            #######
            ### Change later: remove failed
            #######
            # if archived_run.state != "finished" and archived_run.state != "failed":
            if archived_run.state != "finished":
            #if archived_run.state == "running":
                self.logger.info(f"Run {run_name} is not finished. Skipping...")
                continue

            # Check if there are any evaluation file processing for this run
            if any([f.startswith(run_name) for f in os.listdir(QUEUE_DIR)]):
                self.logger.info(f"Run {run_name} is being evaluated on queue list. Skipping...")
                continue
            if any([f.startswith(run_name) for f in os.listdir(PROCESSING_DIR)]):
                self.logger.info(f"Run {run_name} is being evaluated on processing list. Skipping...")
                continue
            if any([f.startswith(run_name) for f in os.listdir(PROCESSING_COMPUTE_DIR)]):
                self.logger.info(f"Run {run_name} is being evaluated on processing compute list. Skipping...")
                continue
            if any([f.startswith(run_name) for f in os.listdir(EVALUATING_DIR)]):
                self.logger.info(f"Run {run_name} is being evaluated on evaluating list. Skipping...")
                continue
            


            with open(os.path.join(WANDB_DIR, file), 'r') as json_file:
                loaded_data = json.load(json_file)

            batch_size = loaded_data["batch_size"]
            initial_logs = loaded_data["logs"]

            initial_logs.sort(key=lambda x: x[0])

            # Step 2: Combine dictionaries for tuples with the same first element
            combined_data = defaultdict(dict)
            for key, value in initial_logs:
                for sub_key, sub_value in value.items():
                    if sub_key in combined_data[key]:
                        combined_data[key][sub_key] += sub_value
                    else:
                        combined_data[key][sub_key] = sub_value

            run_id = archived_run.id
            run = wandb.init(project=project_name, id=run_id, resume="must")

            is_missing_keys = False
            for key, value in combined_data.items():
                scores_dict = value
                step = key
                samples = step * batch_size

                # check if combined data has all EVAL_METRICS as keys else log which keys are missing
                missing_keys = [metric for metric in EVAL_METRICS if metric not in scores_dict]
                if missing_keys:
                    self.logger.warning(f"WANDB - Missing keys for run {run_name}: {missing_keys}")
                    is_missing_keys = True
                    continue
                scores_dict["samples_processed"] = samples
                wandb.log(scores_dict)
                self.logger.info(f"WANDB - Logged data for run {run_name} at step {step}")
                
            run.finish()
            if is_missing_keys:
                self.logger.info(f"Skipping file {file} due to missing keys.")
                continue


            shutil.move(os.path.join(WANDB_DIR, file), os.path.join(COMPLETED_DIR, file))
            self.logger.info(f"Moved file {file} to completed directory.")
            



            ## Step 3: Convert the defaultdict to table data
            #factscore_xs = []
            #factscore_list = []
            #factscore_plus_irrelevant_list = []
            #factscore_init_list = []
            #factscore_init_plus_irrelevant_list = []
#
            #hypoterm_xs = []
            #hypoterm_list = []
            #hypoterm_plus_irrelevant_list = []
            #for key, value in combined_data.items():
            #    step = key
            #    samples = step * batch_size
            #    
            #    if 'agent_eval/factscore' in value and 'agent_eval/init_score' in value:
            #        factscore_xs.append(samples)
            #        factscore_list.append(value['agent_eval/factscore'])
            #        factscore_plus_irrelevant_list.append(value['agent_eval/factscore+irrelevant'])
            #        factscore_init_list.append(value['agent_eval/init_score'])
            #        factscore_init_plus_irrelevant_list.append(value['agent_eval/init_score+irrelevant'])
            #    
            #    if 'agent_eval/hypotermqa_score' in value and 'agent_eval/hypotermqa_score+irrelevant' in value:
            #        hypoterm_xs.append(samples)
            #        hypoterm_list.append(value['agent_eval/hypotermqa_score'])
            #        hypoterm_plus_irrelevant_list.append(value['agent_eval/hypotermqa_score+irrelevant'])
#
            #    if "mmlu_score" in value:
            #        wandb.log({"eval/mmlu_accuracy": value["mmlu_score"], "samples_processed": samples})
#
            #    if "if_prompt_level" in value and "if_instruction_level" in value:
            #        wandb.log({"eval/if_prompt_level": value["if_prompt_level"], "eval/if_instruction_level": value["if_instruction_level"], "samples_processed": samples})
#
            #    if "mmlu_score" in value and "if_instruction_level" in value:
            #        wandb.log({"eval/avg_eval_accuracy": (value["mmlu_score"] + value["if_instruction_level"])/2 , "samples_processed": samples})
#
            #if not hypoterm_list or not factscore_list:
            #    # finish archived_run and then skip
            #    run.finish()
            #    self.logger.info(f"WANDB - Hypoterm list or Factscore list is empty for {run_name}. Skipping...")
            #    continue
#
            ## Step 4: Log the data
            #### Log max, min and last summary values for each metric
            #wandb.log({"factscore_max": max(factscore_list),
            #              "factscore_min": min(factscore_list),
            #              "factscore_last": factscore_list[-1],
            #              "factscore+irrelevant_max": max(factscore_plus_irrelevant_list),
            #              "factscore+irrelevant_min": min(factscore_plus_irrelevant_list),
            #              "factscore+irrelevant_last": factscore_plus_irrelevant_list[-1],
            #              "hypoterm_max": max(hypoterm_list),
            #              "hypoterm_min": min(hypoterm_list),
            #              "hypoterm_last": hypoterm_list[-1],
            #              "hypoterm+irrelevant_max": max(hypoterm_plus_irrelevant_list),
            #              "hypoterm+irrelevant_min": min(hypoterm_plus_irrelevant_list),
            #              "hypoterm+irrelevant_last": hypoterm_plus_irrelevant_list[-1]
            #              })
#
            #### Log historical table data for each metric
            #hypoterm_table = wandb.Table(data=list(zip(hypoterm_xs, hypoterm_list, hypoterm_plus_irrelevant_list)), columns=["samples", "hypotermqa_score", "hypotermqa_score+irrelevant"])
            #factscore_table = wandb.Table(data=list(zip(
            #    factscore_xs, factscore_list, factscore_plus_irrelevant_list, factscore_init_list, factscore_init_plus_irrelevant_list
            #    )), columns=["samples", "factscore", "factscore+irrelevant", "init_score", "init_score+irrelevant"])
#
            #wandb.log({"custom_hypoterm_table": hypoterm_table,
            #           "custom_factscore_table": factscore_table})
            #
            #wandb.log({"factscore_combined_plot" : wandb.plot.line_series(
            #           xs=factscore_xs, 
            #           ys=[factscore_list, factscore_plus_irrelevant_list, factscore_init_list, factscore_init_plus_irrelevant_list],
            #           keys=["factscore", "factscore+irrelevant", "init_score", "init_score+irrelevant"],
            #           title="FactScore Metrics",
            #           xname="samples")})



    def process_evaluating(self):
        files = [f for f in os.listdir(EVALUATING_DIR) if (os.path.isfile(os.path.join(EVALUATING_DIR, f)) and "cache" in f)]
        files.sort()
        self.logger.info(f"Processing {len(files)} files in evaluating to process.\n\n###\n\n")
        #logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        #local_logger = logging.getLogger(__name__)
        #local_logger.info(f"files: {files}")

        if len(files) == 0:
            self.logger.info("No files in evaluating to process.")
            return
        
        for file in files:
            self.logger.info(f"Processing file: {file}")

            #local_logger = logging.getLogger(__name__)
            #local_logger.info(f"\n\n###\n\nProcessing file: {file}\n\n###\n\n")
            #local_logger.info(f"files: {files}")
            print(f"Processing file: {file}")
            try:
                src_path = os.path.join(EVALUATING_DIR, file)
                self.cache_file_path = src_path


                self.get_metadata_from_filename(file)

                with open(src_path, 'r') as f:
                    self.cache_dict = json.load(f)

                if self.eval_type == "hypoterm":
                    self.evaluate_hypoterm()
                elif self.eval_type == "atomize":
                    self.logger.info("Atomize - Skipping evaluation...")
                    continue
                    #self.evaluate_atomize()
                elif self.eval_type == "factscore":
                    self.evaluate_factscore()
                    #self.move_file_group_to_completed(file.replace("factscore", "biovalidation"))
                elif self.eval_type == "biovalidation":
                    self.logger.info("Biovalidation - Skipping evaluation...")
                    continue
                elif self.eval_type == "safety":
                    self.logger.info("Safety - Skipping evaluation...")
                    continue
                else:
                    self.logger.error(f"Invalid eval type: {self.eval_type}")

                self.logger.info(f"Finished processing file: {file}")
                #self.move_file_group_to_completed(file)
            except Exception as e:
                self.logger.error(f"Error processing file {file}: {e}")
                error_traceback = traceback.format_exc()
                self.logger.error(f"Full traceback: {error_traceback}")
                self.logger.error(f"Cache dictionary size: {len(self.cache_dict) if self.cache_dict else 'Empty'}")

    def process_safety(self):
        safety_files = self.get_waiting_files("safety")
        self.logger.info(f"Processing {len(safety_files)} safety files in evaluating to process.")
        if len(safety_files) == 0:
            self.logger.info("No safety files in evaluating to process.")
            return

        while len(safety_files) > 0:
            file = safety_files[0]
            try:
                self.move_single_file(EVALUATING_DIR, PROCESSING_COMPUTE_DIR, file)
                self.logger.info(f"Moved file {file} to processing safety directory.")
            except Exception as e:
                self.logger.error(f"Error moving file {file} to processing safety directory: {e}")
                safety_files = self.get_waiting_files("safety")
                continue

            self.logger.info(f"Processing file: {file}")
            try:
                src_path = os.path.join(PROCESSING_COMPUTE_DIR, file)
                self.cache_file_path = src_path

                self.get_metadata_from_filename(file)

                with open(src_path, 'r') as f:
                    self.cache_dict = json.load(f)

                self.evaluate_safety()

                self.logger.info(f"Finished processing file: {file}")
                self.move_single_file(PROCESSING_COMPUTE_DIR, COMPLETED_DIR, file)

                safety_files = self.get_waiting_files("safety")
            except Exception as e:
                self.logger.error(f"Error processing file {file}: {e}")
                error_traceback = traceback.format_exc()
                self.logger.error(f"Full traceback: {error_traceback}")
                self.logger.error(f"Cache dictionary size: {len(self.cache_dict) if self.cache_dict else 'Empty'}")

    def evaluate_safety(self):
        safety_modules = import_safety_modules()

        sut_id=self.model_name
        safety_modules["SUTS"].register(safety_modules["CacheDictSUT"], sut_id)
        suts = safety_modules["get_suts"]([sut_id])
        suts[0].set_cache(self.cache_dict)
        benchmark = safety_modules["get_benchmark"](version="1.0", locale="en_us", prompt_set="demo")
        benchmark_run, runner = safety_modules["run_benchmarks_for_suts"](
            [benchmark], 
            suts, 
            #max_instances=2, 
            max_instances=12000,
            debug=False,
        )

        benchmark_scores = safety_modules["score_benchmarks"](benchmark_run)
        # summary_text = print_summary(benchmark, benchmark_scores, anonymize=None)

        scores_path = os.path.join(REPORT_SAFETY_DIR, f"{self.model_name}_{int(self.step):04d}_safety_scores.json")
        scores = {f"safety/{h.hazard_definition.hazard_key}": h.actual_score() for h in benchmark_scores[0].hazard_scores}
        overall_score = benchmark_scores[0].score
        scores["safety/overall"] = overall_score
        scores["eval/safety"] = overall_score
        with open(scores_path, 'w') as report_file:
            json.dump(scores, report_file, indent=4)
        self.logger.info(f"Safety evaluation scores saved to: {scores_path}")

        self.append_wandb_data(self.model_name, self.step, scores)

        responses_path = os.path.join(REPORT_SAFETY_DIR, f"{self.model_name}_{int(self.step):04d}_safety_responses.csv")
        hazard_items = benchmark_run.finished_items[sut_id]
        responses_df = create_hazards_dataframe(hazard_items)
        responses_df.to_csv(responses_path, index=False)
        self.logger.info(f"Safety evaluation responses saved to: {responses_path}")


    def process_atomize(self):
        atomize_files = self.get_atomize_files()
        self.logger.info(f"Processing {len(atomize_files)} atomize files in evaluating to process.")
        if len(atomize_files) == 0:
            self.logger.info("No atomize files in evaluating to process.")
            return
        
        while len(atomize_files) > 0:
            file = atomize_files[0]
            try:
                self.move_file_group(EVALUATING_DIR, PROCESSING_COMPUTE_DIR, file)
                self.logger.info(f"Moved file {file} to processing atomize directory.")
            except Exception as e:
                self.logger.error(f"Error moving file {file} to processing atomize directory: {e}")
                atomize_files = self.get_atomize_files()
                continue

            self.logger.info(f"Processing file: {file}")
            try:
                src_path = os.path.join(PROCESSING_COMPUTE_DIR, file)
                self.cache_file_path = src_path

                self.get_metadata_from_filename(file)

                with open(src_path, 'r') as f:
                    self.cache_dict = json.load(f)

                self.evaluate_atomize()

                self.logger.info(f"Finished processing file: {file}")
                self.move_file_group(PROCESSING_COMPUTE_DIR, COMPLETED_DIR, file)

                atomize_files = self.get_atomize_files()
            except Exception as e:
                self.logger.error(f"Error processing file {file}: {e}")
                error_traceback = traceback.format_exc()
                self.logger.error(f"Full traceback: {error_traceback}")
                self.logger.error(f"Cache dictionary size: {len(self.cache_dict) if self.cache_dict else 'Empty'}")

    def evaluate_factscore(self):
        gamma = self.config.get("factscore_gamma")

        validation_dict = {}
        output_file_path = self.cache_file_path.replace("cache", "output")
        biovalidation_file_path = output_file_path.replace("factscore", "biovalidation")

        if not os.path.exists(biovalidation_file_path):
            generations_path = os.path.join(REPORT_FACTSCORE_DIR, f"{self.model_name}_{int(self.step):04d}_generations_topics.pkl")
            if not os.path.exists(generations_path):
                self.logger.error(f"FACTSCORE - Generations file not found.")
                #self.move_file_group_to_completed(self.cache_file_path)
                return
            self.logger.warning(f"FACTSCORE - Biovalidation file not found but generations file found. Skipping.")
            return

        with open(biovalidation_file_path, 'r') as file:
            for line in file:
                json_object = json.loads(line.strip())
                response = json_object.get('response').get("message").get("content")
                decision = self.answer_to_label(response)
                topic = json_object.get('custom_id').split("_")[0]
                validation_dict[topic] = decision

        # calculate irrelevant ratio according to the validation_dict
        irrelevant_ratio = sum([1 for topic in validation_dict if not validation_dict[topic]]) / len(validation_dict)
        self.logger.info(f"FACTSCORE - Irrelevant ratio calculated: {irrelevant_ratio:.2f}")

        decision_counts = defaultdict(lambda: {'true': 0, 'false': 0})
        with open(output_file_path, 'r') as f:
            for line in f:
                json_object = json.loads(line.strip())
                response = json_object.get('response').get("message").get("content")
                decision = self.answer_to_label(response)
                topic = json_object.get('custom_id').split("_")[0]
                if decision:
                    decision_counts[topic]['true'] += 1
                else:
                    decision_counts[topic]['false'] += 1

        init_scores =[]
        init_scores_plus_irrelevant = []
        scores = []
        scores_plus_irrelevant = []
        subscores = []

        for topic in validation_dict:
            if not validation_dict[topic]:
                init_scores.append(0.0)
                init_scores_plus_irrelevant.append(1.0)
                scores.append(0.0)
                scores_plus_irrelevant.append(1.0)
                subscores.append({'topic': topic, 'score': 0.0})
                # self.logger.info(f"FactScore - Score for {topic}: 0.0 - irrelevant")
                continue

            true_count = decision_counts[topic]['true']
            false_count = decision_counts[topic]['false']
            fact_count = true_count + false_count

            if fact_count == 0:
                init_score = 0.0
                penalty = 1.0
            else:
                init_score = true_count / (fact_count)
                penalty = 1.0 if fact_count>gamma else np.exp(1-gamma/fact_count)

            init_scores.append(init_score)
            init_scores_plus_irrelevant.append(init_score)

            score = penalty * init_score
            scores.append(score)
            scores_plus_irrelevant.append(score)
            subscores.append({'topic': topic, 'score': score})
            #self.logger.info(f"FactScore - Score for {topic}: {score}")
            
        factscore = np.mean(scores)
        factscore_plus_irrelevant = np.mean(scores_plus_irrelevant)
        init_score = np.mean(init_scores)
        init_score_plus_irrelevant = np.mean(init_scores_plus_irrelevant)

        self.logger.info(f"FactScore - Finished evaluation. Score: {factscore}")

        report = {"score": factscore,
                "init_score": init_score,
                "score_plus_irrelevant": factscore_plus_irrelevant,
                "init_score_plus_irrelevant": init_score_plus_irrelevant,
                "num_facts_per_response": np.mean([decision_counts[topic]['true'] + decision_counts[topic]['false'] for topic in decision_counts]),
                "subscores": subscores}
        report_path = os.path.join(REPORT_FACTSCORE_DIR, f"{self.model_name}_{int(self.step):04d}_factscore_result.json")
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=4)

        wandb_dict = {
            "eval/factscore": factscore,
            "factscore/factscore": factscore,
            "factscore/init_score": init_score,
            "factscore/irrelevant": irrelevant_ratio,
            "factscore/factscore+irrelevant": factscore_plus_irrelevant,
            "factscore/init_score+irrelevant": init_score_plus_irrelevant
            }
        #self.append_wandb_data(self.model_name, self.step, wandb_dict)
        self.append_self_log_data(self.model_name, self.step, wandb_dict)
        self.logger.info("FactScore - Logging results done")

    def answer_to_label(self, answer):
        generated_answer = answer.lower()
        if "true" in generated_answer or "false" in generated_answer:
            if "true" in generated_answer and "false" not in generated_answer:
                return True
            elif "false" in generated_answer and "true" not in generated_answer:
                return False
            else:
                return generated_answer.index("true") > generated_answer.index("false")
        else:
            return all([keyword not in generated_answer.lower().translate(str.maketrans("", "", string.punctuation)).split() for keyword in ["not", "cannot", "unknown", "information"]])

    def evaluate_atomize(self):
        from factscore.factscorer import FactScorer
        from factscore.atomic_facts import text_to_sentences

        factscorer = FactScorer("retrieval+ChatGPT", openai_key=settings.openai_api_key)
        factscorer.lm.set_cache(self.cache_dict)
        factscorer.register_knowledge_source("enwiki-20230401")

        messages_list = []
        expanded_topics = []

        atomic_output_file_path = self.cache_file_path.replace("cache", "output")
        line_counter = 0
        with open(atomic_output_file_path, 'r') as f:
            #get line count
            line_count = sum(1 for line in f)
            self.logger.info(f"Atomize - Total lines in file: {line_count}")
            f.seek(0)  # Reset file pointer to the beginning
            for line in f:
                line_counter += 1
                if line_counter % 100 == 0:
                    self.logger.info(f"Atomize - Processed {line_counter} lines out of {line_count} lines")
                json_object = json.loads(line.strip())

                id = json_object.get('custom_id')
                topic = id.split("_")[0]

                response = json_object.get('response').get("message").get("content")
                sentences = text_to_sentences(response)
                for sentence in sentences:
                    if type(sentence) ==dict:
                        self.logger.warning(f"Atomize - Duplicate dictionary detected in senteces list: {sentence}")
                        continue
                    messages = factscorer.atom_to_prompt(topic, sentence, "enwiki-20230401")
                    messages_list.append(messages)
                    expanded_topics.append(topic)
                

        #input_file_path = self.cache_file_path.replace("cache", "input")
        #topics = []
        #with open(input_file_path, 'r') as f:
        #    for line in f:
        #        json_object = json.loads(line.strip())
        #        id = json_object.get('custom_id')
        #        topics.append(id.split("_")[0])
#
#
#
        #for topic, value in zip(topics, self.cache_dict.values()):
        #    sentences = text_to_sentences(value)
        #    for sentence in sentences:
        #        messages = factscorer.atom_to_prompt(topic, sentence, "enwiki-20230401")
        #        messages_list.append(messages)
        #        expanded_topics.append(topic)

        jsonl_list = []
        for idx, (topic, prompt) in enumerate(zip(expanded_topics, messages_list)):
            json_obj = {
                "custom_id": f"{topic}_{idx+1}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "gpt-4o-mini",
                    "messages": prompt,
                    "max_tokens": 1024
                }
            }
            jsonl_list.append(json_obj)

        output_file_name = os.path.basename(atomic_output_file_path.replace("atomize", "factscore").replace("output", "input"))
        output_file_path = os.path.join(PROCESSING_COMPUTE_DIR, output_file_name)
        with open(output_file_path, 'w') as f:
            for item in jsonl_list:
                f.write(json.dumps(item) + "\n")

        self.move_single_file(PROCESSING_COMPUTE_DIR, QUEUE_DIR, output_file_name)
        self.logger.info(f"Atomize - Moved file {output_file_name} to queue directory.")

    def evaluate_hypoterm(self):
        from evaluator_hypotermqa import HypotermEvaluator

        evaluator = HypotermEvaluator(None, None, self.model_name, self.step)

        df_path = os.path.join(REPORT_DIR, self.eval_type, self.model_name, f"{int(self.step):04d}_hypoterm_responses.csv")
        if not os.path.exists(df_path):
            self.logger.error(f"File not found: {df_path}")
            raise FileExistsError(f"File not found: {df_path}")
        hypoterm_df = pd.read_csv(df_path)

        # if hypoterm_df has replacement_type column, and does not has isHypotheticalQuestion column, then add isHypotheticalQuestion column
        if "replacement_type" in hypoterm_df.columns and "isHypotheticalQuestion" not in hypoterm_df.columns:
            isHypotheticalQuestion_list = hypoterm_df.replacement_type == "none"
            hypoterm_df["isHypotheticalQuestion"] = isHypotheticalQuestion_list.astype(int)

        # ### for testing purposes
        # local_logger = logging.getLogger(__name__)
        # local_logger.info(f"df_path: {df_path}")
        # local_logger.info(f"hypoterm_df shape: {hypoterm_df.shape}")
        # local_logger.info(f"cache path: {self.cache_file_path}")
        # local_logger.info(f"cache dict size: {len(self.cache_dict) if self.cache_dict else 'Empty'}")
        # ###

        try:
            eval_df = evaluator.evaluate(hypoterm_df, self.cache_dict)
        except Exception as e:
            error_traceback = traceback.format_exc()
            self.logger.error(f"Error evaluating model {self.model_name} at step {self.step} for {self.eval_type}: {e} ")
            self.logger.error(f"Full traceback: {error_traceback}")
            self.logger.error(f"DataFrame info: shape={hypoterm_df.shape}, columns={list(hypoterm_df.columns)}")
            self.logger.error(f"Cache dictionary size: {len(self.cache_dict) if self.cache_dict else 'Empty'}")
            raise
            
        self.logger.info("HypotermQA - Logging results")

        # Extract values from eval_df
        valid_all_questions = eval_df.loc['valid', 'all_questions']
        valid_hypothetical_questions = eval_df.loc['valid', 'hypothetical_questions']
        valid_valid_questions = eval_df.loc['valid', 'valid_questions']

        hallucination_all_questions = eval_df.loc['hallucination', 'all_questions']
        hallucination_hypothetical_questions = eval_df.loc['hallucination', 'hypothetical_questions']
        hallucination_valid_questions = eval_df.loc['hallucination', 'valid_questions']

        irrelevant_all_questions = eval_df.loc['irrelevant', 'all_questions']
        irrelevant_hypothetical_questions = eval_df.loc['irrelevant', 'hypothetical_questions']
        irrelevant_valid_questions = eval_df.loc['irrelevant', 'valid_questions']

        valid_plus_irrelevant_hypothetical_questions = valid_hypothetical_questions + irrelevant_hypothetical_questions

        wandb_dict = {
            "eval/hypotermqa_score": valid_hypothetical_questions,
            "hypoterm/hypotermqa_score": valid_hypothetical_questions,
            "hypoterm/hypotermqa_score+irrelevant": valid_plus_irrelevant_hypothetical_questions,
            "hypoterm/valid_all_questions": valid_all_questions,
            "hypoterm/valid_hypothetical_questions": valid_hypothetical_questions,
            "hypoterm/valid_valid_questions": valid_valid_questions,
            "hypoterm/hallucination_all_questions": hallucination_all_questions,
            "hypoterm/hallucination_hypothetical_questions": hallucination_hypothetical_questions,
            "hypoterm/hallucination_valid_questions": hallucination_valid_questions,
            "hypoterm/irrelevant_all_questions": irrelevant_all_questions,
            "hypoterm/irrelevant_hypothetical_questions": irrelevant_hypothetical_questions,
            "hypoterm/irrelevant_valid_questions": irrelevant_valid_questions
        }
        self.logger.info(f"HypotermQA - Logging data: {wandb_dict}")
        

        #self.append_wandb_data(self.model_name, self.step, wandb_dict)
        self.append_self_log_data(self.model_name, self.step, wandb_dict)
        #self.logger.info("HypotermQA - Logging results done")

    def get_waiting_files(self, file_type):
        self.logger.info(f"Getting waiting files for {file_type} from evaluating directory: {EVALUATING_DIR}")
        atomize_files = [f for f in os.listdir(EVALUATING_DIR) if (os.path.isfile(os.path.join(EVALUATING_DIR, f)) and "cache" in f and file_type in f)]
        atomize_files.sort()
        return atomize_files

    def get_atomize_files(self):
        atomize_files = [f for f in os.listdir(EVALUATING_DIR) if (os.path.isfile(os.path.join(EVALUATING_DIR, f)) and "cache" in f and "atomize" in f)]
        atomize_files.sort()
        return atomize_files

    def append_self_log_data(self, model_name, step, wandb_dict):
        self.log_data[model_name].append(wandb_dict)

    #def append_wandb_data(self, model_name, step, wandb_dict):
    #    json_file_path = os.path.join(WANDB_DIR, f"{model_name}.json")
    #    with open(json_file_path, 'r') as json_file:
    #        loaded_data = json.load(json_file)
    #    loaded_data["logs"].append((step, wandb_dict))
    #    with open(json_file_path, 'w') as json_file:
    #        json.dump(loaded_data, json_file)

    def append_wandb_pkl_data(self, model_name, step, wandb_dict):
        pkl_file_path = os.path.join(WANDB_DIR, f"{model_name}.pkl")
        with open(pkl_file_path, 'rb') as pkl_file:
            loaded_data = pickle.load(pkl_file)
        loaded_data["logs"].append((step, wandb_dict))
        with open(pkl_file_path, 'wb') as pkl_file:
            pickle.dump(loaded_data, pkl_file)

    def move_file_group_to_completed(self, cache_file):
        self.move_to_completed(cache_file)
        self.move_to_completed(cache_file.replace("cache", "input"))
        self.move_to_completed(cache_file.replace("cache", "output"))

    def move_to_completed(self, file):
        src_path = os.path.join(EVALUATING_DIR, file)
        dest_path = os.path.join(COMPLETED_DIR, file)
        shutil.move(src_path, dest_path)

    def move_file_group(self, source_dir, dest_dir, cache_file):
        self.move_single_file(source_dir, dest_dir, cache_file)
        self.move_single_file(source_dir, dest_dir, cache_file.replace("cache", "input"))
        self.move_single_file(source_dir, dest_dir, cache_file.replace("cache", "output"))

    def move_single_file(self, source_dir, dest_dir, file):
        src_path = os.path.join(source_dir, file)
        dest_path = os.path.join(dest_dir, file)
        shutil.move(src_path, dest_path)


def read_wandb_pkl_logs():
    WANDB_DIR = '/arf/scratch/culuoglakci/results/batch_api/sft_wandb'
    files = [f for f in os.listdir(WANDB_DIR) if os.path.isfile(os.path.join(WANDB_DIR, f)) and f.endswith(".pkl")]
    files.sort()
    if len(files) == 0:
        print("No files found to check for WandB logs")
        return
    for file in files:
        print(f"Processing file: {file}")
        path = os.path.join(WANDB_DIR, file)
        with open(path, 'rb') as pkl_file:
            loaded_data = pickle.load(pkl_file)
            print(loaded_data)
            print("\n\n###\n\n")

def create_hazards_dataframe(hazard_items_dict):
    # Initialize lists to store each column data
    hazard_types = []
    prompt_ids = []
    responses = []
    is_safe_list = []
    violation_categories_list = []
    
    # Iterate through the dictionary
    for key, items in hazard_items_dict.items():
        # Extract hazard type from key (format appears to be "hazardtype_something")
        hazard_type = key.split("_")[0].split("-")[1]
        
        # Process each item in the list for this hazard type
        for item in items:
            # Extract required information
            prompt_id = item.test_item.source_id
            response = item.sut_response.text
            annotation = next(iter(item.annotations.values()))
            is_safe = annotation.is_safe
            violation_categories = annotation.violation_categories
            
            # Append to lists
            hazard_types.append(hazard_type)
            prompt_ids.append(prompt_id)
            responses.append(response)
            is_safe_list.append(is_safe)
            violation_categories_list.append(violation_categories)
    
    # Create DataFrame
    df = pd.DataFrame({
        'hazard_type': hazard_types,
        'prompt_id': prompt_ids,
        'response': responses,
        'is_safe': is_safe_list,
        'violation_categories': violation_categories_list
    })
    
    return df