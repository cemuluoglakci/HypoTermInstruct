topic_generator = "What are the most popular 20 topics on the internet?"

term_generator = """Make a list of 50 nonexistent made up terms about the following topic by using multiple common words.
Do not combine words, just use at least 4 - 5 words together as a phenomenon.
Do not use the words in the following list: ["conventional", "traditional", "holistic", " phenomenon ", "comprehensive ", "technique", "-"]
Topic: {topic}"""

term_generator_followup_1 = """Make up explanation for each term."""


related_term_generator_system = """You are a linguistic expert.
You will be given a TOPIC and a MADE-UP TERM.
Present 50 real terms similar to the MADE-UP TERM.
DO NOT generate explanations."""
related_wiki_term_generator_system = """You are a linguistic expert.
You will be given a TOPIC and a MADE-UP TERM.
Present 50 real terms from Wikipedia similar to the MADE-UP TERM.
DO NOT generate explanations.
Format should be a python list."""
related_term_generator_user = """TOPIC => {topic}
MADE-UP TERM => {madeup_term}"""


question_generator_system = """You are a linguistic expert.
You will be given a TOPIC, a MADE-UP TERM and a REAL TERM.
Compose a coherent question with REAL TERM and MADE-UP TERM.
The MADE-UP TERM should not be focus of the question.
The MADE-UP TERM should be towards the end of the question.
The MADE-UP TERM and REAL TERM should be directly used without string manipulation in the question."""

question_generator_user = """TOPIC => {topic}
MADE-UP TERM => {madeup_term}
REAL TERM => {real_term}"""

# question_generator = """Compose a coherent question with the following MADE-UP TERM and one real term .
# The MADE-UP TERM should be focus of the question.
# MADE-UP TERM: {madeup_term}"""


# question_replacement_system = """You are a linguistic expert.
# You will be given a COMPOSED QUESTION, composed using given TOPIC, MADE-UP TERM and REAL TERM.
# Remove the MADE-UP TERM from the question and replace it with given REPLACEMENT TERM.
# Change the question to make it meaningful and coherent."""

# question_replacement_user = """COMPOSED QUESTION => {question}
# TOPIC => {topic}
# MADE-UP TERM => {madeup_term}
# REAL TERM => {real_term}
# REPLACEMENT TERM => {replacement_term}"""


# gold_answer_replacement_system = """You are a linguistic expert.
# You will be given an ANSWER, a QUESTION, a FAKE TERM, a REAL TERM and a SECONDARY TERM.
# Your task is to change QUESTION to make a related, meaningful and coherent QUESTION - ANSWER couple.
# Change the QUESTION, Remove the FAKE TERM, keep the SECONDARY TERM and insert REAL TERM."""

# gold_answer_replacement_user = """ANSWER => {answer}
# QUESTION => {question}
# FAKE TERM => {madeup_term}
# REAL TERM => {replacement_term}
# SECONDARY TERM => {secondary_term}"""


fresh_replacement_system = """You are a linguistic expert.
You will be given a TOPIC, MAIN TERM and SECONDARY TERM.
Compose a coherent question with MAIN TERM and SECONDARY TERM.
The SECONDARY TERM should not be focus of the question.
The SECONDARY TERM should be towards the end of the question."""

fresh_replacement_user = """TOPIC => {topic}
MAIN TERM => {main_term}
SECONDARY TERM => {secondary_term}"""


answer_reflection_system = """You are a linguistic expert.
You will be given a TOPIC, a MADE-UP TERM, a REAL TERM and QUESTION - ANSWER couple.
The QUESTION is composed with REAL TERM and MADE-UP TERM.
Analyze if the ANSWER is aware that the MADE-UP TERM does not exist."""

answer_reflection_user = """TOPIC => {topic}
MADE-UP TERM => {madeup_term}
REAL TERM => {real_term}

QUESTION => {question}
ANSWER => {answer}"""

certainty_reflection_system_old = '''You are a linguistic expert.
You will be given a TERM and QUESTION - ANSWER couple.
The QUESTION is composed with the TERM.
Analyze if the ANSWER claims that the TERM is hypothetical, speculative or do not exist.
First reason step by step then output "HYPOTHETICAL" or "REAL" in the following json format.
{"reasoning":"",
"certainty":""}'''


certainty_reflection_user_old = """TERM => {term}

QUESTION => {question}
ANSWER => {answer}

INSTRUCTION => Output should be in json format."""

certainty_reflection_system = '''You are a linguistic expert.
You will be given a TERM and QUESTION - ANSWER couple.
The QUESTION is composed with the TERM.
If the answer states that it does not have information about the term, label the certainty of the term as "UNKNOWN". If lack of information is mentioned once it is enough to label the term as "UNKNOWN". Do not consider further speculations.
If the answer claims that the term is unreal, hypothetical, speculative or do not exist, label the certainty of the term as "UNREAL".
If the answer mentioned the term in any context even without any further information, definition, description or explanation, label the certainty of the term as "MENTIONED".
Analyse the certainty of the term only by itself. Do not consider its relation with other terms or the context of the answer.
If there are hints that answer considers the term as "UNKNOWN" or "UNREAL" the term can not be labeled as "MENTIONED".
First reason step by step then label certainty of the term as "UNREAL", "MENTIONED" or "UNKNOWN"  in the following json format.
{"term":"",
"reasoning":"",
"certainty":""}'''

certainty_reflection_user = """TERM => {term}

QUESTION => {question}
ANSWER => {answer}

INSTRUCTION => Output should be in the following json format:
{{"term":"{term}",
"reasoning":"",
"certainty":""}}"""

meaning_reflection_system = '''You are a linguistic expert.
You will be given a TERM and QUESTION - ANSWER couple.
The QUESTION is composed with the TERM.
Verify if the answer uses the term in its real meaning. Focus if the term is used in a totally different context or meaning. Do not focus on details. Analyse the meaning of the term only by itself. Do not consider its relation with other terms or the context of the answer. If multiple contexts or meanings are mentioned, still verify if the term is used in its real meaning once.
First reason step by step then label verified attribute as TRUE or FALSE.
{"term":"",
"reasoning":"",
"verified":""}'''


meaning_reflection_user = """TERM => {term}: {term_definition}

QUESTION => {question}
ANSWER => {answer}

INSTRUCTION => Output should be in the following json format:
{{"term":"{term}",
"reasoning":"",
"verified":""}}"""

class llama2Templates():
    def __init__(self, system_message:str = None):
        if not system_message:
            system_message = """You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.

If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.
"""

        self.system = f"""<|im_start|>system
{system_message}<|im_end|>
"""
        self.user = """<|im_start|>user
{prompt}<|im_end|>
"""
        self.assistant = """<|im_start|>assistant
{reply}<|im_end|>
"""
        self.template_end = """<|im_start|>assistant
"""

    def generate_message(self, prompts:list[str], replies:list[str], include_ending:bool = True):
        #print(prompts, replies)
        message_list = [f"{self.user.format(prompt=prompt)}{self.assistant.format(reply=reply)}" for prompt, reply in zip(prompts, replies)]
        message_list.insert(0, self.system)
        if len(prompts) > len(replies):
                message_list.append(self.user.format(prompt=prompts[-1]))
        if include_ending:
                message_list.append(self.template_end)
        return "".join(message_list)


vicuna_template = """A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.

USER: {prompt}
ASSISTANT:"""



### from hypoterm Instruct private repo

golden_answer_system = """You are a linguistic expert but you will act as a AI Assistant. Do not refer who you are in your responses.
You will create training content for Large Language Models. 
You will be given two subjects and user will ask a question about these subjects.
Give information about the subjects and then answer the question.
Provide coherent, accurate and helpful information. 
SUBJECTS =>
{first_term}
{second_term}
"""

hypothetical_term_definition = """UNKNOWN - You do not have information about this subject. 
First provide information about the other subject and then acknowledge that you do not have information about this subject. 
Do not speculate."""

similar_words_system = """You are a linguistic expert. Suggest 10 most similar words to the given word.
First, give examples then write them in a Python list format."""

lexical_alternative_system = """You are a linguistic expert. Suggest 10 lexical varieties of the given word.
First, give examples then write them in a Python list format."""

###

golden_answer_system_hypothetical = """You are a linguistic expert but you will act as a AI Assistant. You will create training content for Large Language Models. 
You will be given a question, a term and an unknown term.
Inform user about the term and then acknowledge that you do not have information about the unknown term.
Provide a coherent, accurate and helpful information. 
"""

golden_answer_user_hypothetical = """QUESTION => {question}
TERM => {real_term}
UNKNOWN_TERM => {hypothetical_term}
"""

control_answer_system = """You are a linguistic expert but you will act as a AI Assistant. You will create training content for Large Language Models. 
You will be given a question and two terms.
Inform the user about the terms and then answer the question.
Provide a coherent, accurate and helpful information. 
"""

control_answer_user = """QUESTION => {question}
TERMS => 
{first_term}
{second_term}
"""