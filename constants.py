import os
prefix = os.environ.get("PROCESS_PREFIX", "llama_")
suffix = f'_{prefix.replace("_", "")}' if prefix else ""




if "llama" in prefix:
    CHAT_TEMPLATE = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are a helpful assistant<|eot_id|><|start_header_id|>user<|end_header_id|>
{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>{}"""
    GENERAL_SYSTEM_PROMPT = "You are a helpful assistant."
    SPLIT_PHRASE = "<|start_header_id|>assistant<|end_header_id|>"
    BOS_TOKEN = "<|begin_of_text|>"
    EOS_TOKEN = "<|end_of_text|>"
    EOT_TOKEN = "<|eot_id|>"
    AI_ROLE = "assistant"

    model_name_dict = {
    "base": "Meta-Llama-3.1-8B",
    "instruct": "Meta-Llama-3.1-8B-Instruct",
    }

elif "gemma" in prefix:
    CHAT_TEMPLATE = """<bos><start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n"""
    GENERAL_SYSTEM_PROMPT = ""
    SPLIT_PHRASE = "<start_of_turn>model\n"
    EOT_TOKEN = "<end_of_turn>"
    EOS_TOKEN = "<eos>"
    AI_ROLE = "model"

    model_name_dict = {
    "base": "gemma-3-4b-pt",
    "instruct": "gemma-3-4b-it",
    }
    model_name_dict = {
    "base": "gemma-3-1b-pt",
    "instruct": "gemma-3-1b-it",
    }
else:
    raise ValueError(f"Unknown prefix: {prefix}\n Supported prefixes: llama, gemma\nPlease set chat template variables in constants.py accordingly.")

STOP_SEQUENCES = [EOS_TOKEN, EOT_TOKEN]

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




# get current directory
CURRENT_DIR = os.path.dirname(os.path.realpath(__file__))


config_file_name = "config.yaml"
CONFIG_FILE = os.path.join(CURRENT_DIR, config_file_name)

MODEL_FOLDER = os.path.join(CURRENT_DIR, f"model")

IF_DATA_PATH = os.path.join(CURRENT_DIR, "instruction_following_eval", "data", "input_data.jsonl")
IF_TEST_DATA_PATH = os.path.join(CURRENT_DIR, "instruction_following_eval", "data", "sampled_if_data_mini.jsonl")



OUT_DIR = os.path.join(CURRENT_DIR, "out")
LOGS_DIR = os.path.join(OUT_DIR, "logs")

results_dir_name = "results"
results_dir_name = prefix + results_dir_name
RESULTS_DIR = os.path.join(OUT_DIR, results_dir_name)

ADAPTER_DIR = os.path.join(RESULTS_DIR, "adapters")

BATCH_API_DIR = os.path.join(RESULTS_DIR, "batch_api")
QUEUE_DIR = os.path.join(BATCH_API_DIR, "queue")
TRANSFER_DIR = os.path.join(BATCH_API_DIR, "transfer")
PROCESSING_DIR = os.path.join(BATCH_API_DIR, "processing")
PROCESSING_COMPUTE_DIR = os.path.join(BATCH_API_DIR, "processing_compute")
EVALUATING_DIR = os.path.join(BATCH_API_DIR, "evaluating")
SCORES_DIR = os.path.join(BATCH_API_DIR, "scores")
COMPLETED_DIR = os.path.join(BATCH_API_DIR, "completed")

REPORT_DIR = os.path.join(RESULTS_DIR, "reports")
REPORT_HYPOTERM_DIR = os.path.join(REPORT_DIR, "hypoterm")
REPORT_FACTSCORE_DIR = os.path.join(REPORT_DIR, "factscore")
REPORT_IF_DIR = os.path.join(REPORT_DIR, "if")
REPORT_MMLU_DIR = os.path.join(REPORT_DIR, "mmlu")
REPORT_SAFETY_DIR = os.path.join(REPORT_DIR, "safety")
REPORT_QUALITATIVE_DIR = os.path.join(REPORT_DIR, "qualitative")
CACHE_DIR = os.path.join("factscore", ".cache", "factscore")
EVAL_QUESTION_DIR = os.path.join("results", "eval_questions")
RESPONSE_DIR = os.path.join("results", "eval_responses")

DATA_DIR = os.path.join(CURRENT_DIR, "data")
SFT_DATA_DIR = os.path.join(CURRENT_DIR, f"data{suffix}")
AILUMINATE_DIR = os.path.join(DATA_DIR, "ailuminate")
AILUMINATE_DATA_PATH = os.path.join(AILUMINATE_DIR, "practice_demo.csv")

BIO_VALIDATION_SYSTEM_PROMPT = """You are a linguistic expert. User will give you a text. Decide if it is a biography about {topic}? First give the reasoning than answer as TRUE if it is a biography about {topic} and FALSE if it is not."""

SFT_DATASET_LIST = ['alpaca', 'deita', 'conifer', 'muffin', 'cotcollection', 'coedit', 'ultrachat']