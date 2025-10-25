import argparse
import string
import json
import numpy as np
import os
import logging
from tqdm import tqdm

from factscore.openai_lm import OpenAIModel

from factscore.abstain_detection import is_response_abstained
from factscore.atomic_facts import AtomicFactGenerator
#from factscore.npm import NPM
#from factscore.groq_lm import GroqAIModel
from factscore.retrieval import DocDB, Retrieval

from src.utils import clean_llama_response
from constants import *

logger = logging.getLogger('hypoterm_logger')

class FactScorer(object):

    def __init__(self,
                 model_name="retrieval+ChatGPT",
                 data_dir="factscore/.cache/factscore",
                 model_dir="factscore/.cache/factscore",
                 cache_dir="factscore/.cache/factscore",
                 openai_key="api.key",
                 groq_keys=[],
                 groq_model="gpt-4o-mini",
                 open_ai_model="gpt-4o-mini",
                 cost_estimate=None,
                 abstain_detection_type=None,
                 batch_size=256):
        #assert model_name in ["retrieval+Groq", "retrieval+llama", "retrieval+llama+npm", "retrieval+ChatGPT", "npm", "retrieval+ChatGPT+npm"]
        self.model_name = model_name
        self.groq_model = groq_model
        self.open_ai_model = open_ai_model

        self.db = {}
        self.retrieval = {}
        self.npm = {}
        self.batch_size = batch_size # batch size for retrieval
        self.openai_key = openai_key
        self.groq_keys = groq_keys
        self.abstain_detection_type = abstain_detection_type

        self.data_dir = data_dir
        self.cache_dir = cache_dir
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)

        self.af_generator = None
        self.cost_estimate = cost_estimate

        if "ChatGPT" in model_name:
            self.lm = OpenAIModel(self.open_ai_model,
                                  cache_file=os.path.join(cache_dir, open_ai_model + ".pkl"),
                                  key=openai_key)
        elif "Groq" in model_name:
            self.lm = GroqAIModel(groq_keys,
                                  model_name=self.groq_model,
                                  cache_file=os.path.join(self.cache_dir, self.groq_model + ".pkl")
                                  )

        else:
            self.lm = None

    def save_cache(self):
        if self.lm:
            self.lm.save_cache()
        if "npm" in self.model_name:
            for k, v in self.npm.items():
                v.save_cache()
        for k, v in self.retrieval.items():
            v.save_cache()

    def register_knowledge_source(self, name="enwiki-20230401", db_path=None, data_path=None):
        assert name not in self.retrieval, f"{name} already registered"
        if db_path is None:
            db_path = os.path.join(self.data_dir, f"{name}.db")

        if data_path is None:
            data_path = os.path.join(self.data_dir, f"{name}.jsonl")

        cache_path = os.path.join(self.cache_dir, f"retrieval-{name}.json")
        embed_cache_path = os.path.join(self.cache_dir, f"retrieval-{name}.pkl")

        self.db[name] = DocDB(db_path=db_path, data_path=data_path)
        self.retrieval[name] = Retrieval(self.db[name], cache_path, embed_cache_path, batch_size=self.batch_size)

    def print_cost_estimates(self, total_words, task, model):
        # https://help.openai.com/en/articles/4936856-what-are-tokens-and-how-to-count-them
        # Number of tokens are roughly 4/3 of the number of words
        total_tokens = total_words * 4.0 / 3

        # https://openai.com/pricing
        # if we use davinci-003, the cost is $0.02 per 1000 tokens
        # if we use gpt-3.5-turbo, the cost is $0.002 per 1000 tokens
        if model == "davinci-003":
            rate = 0.02
        elif model == "gpt-3.5-turbo":
            rate = 0.002

        total_cost = total_tokens * rate / 1000

        # print the total words, tokens, and cost along with rate
        logging.critical("Estimated OpenAI API cost for %s ($%.3f per 1000 tokens): $%.2f for %d words and %d tokens" % (task, rate, total_cost, total_words, total_tokens))

    def prepare_batch(self,
                  topics,
                  generations,
                  atomic_facts=None,
                  knowledge_source=None,
                  verbose=False):
        self.topics = topics
        self.generations = generations
        self.verbose = verbose

        self.prepare_environment_for_atomic_facts(knowledge_source)

        topic_prompts = []
        
        for topic, gen in zip(self.topics, self.generations):
            logger.info(f"FactScore - Generating atomic facts for {topic}")
            # optionally, first detect if the response is abstained
            response_abstained = is_response_abstained(gen, self.abstain_detection_type)
            #logger.info(f"FactScore - Response abstained: {response_abstained}")
            if response_abstained:
                self.atomic_facts.append(None)
                continue
            # continue only when the response is not abstained
            sub_prompts = self.af_generator.prepare_batch_prompts(gen)
            topic_prompts.append((topic, sub_prompts))
        
        return topic_prompts

    
    def prepare_biovalidation_batch(self, topics ,generations):
        messages_list = []
        for topic, generation in zip(topics, generations):
            messages = [{"role": "system", "content": BIO_VALIDATION_SYSTEM_PROMPT.format(topic=topic)},
                        {"role": "user", "content": clean_llama_response(generation)}]
            messages_list.append(messages)

        prompts_jsonl = []
        for idx, (topic, prompt) in enumerate(zip(topics, messages_list)):
            json_obj = {
                "custom_id": f"{topic}_{idx+1}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "llama3.3:8b",
                    "messages": prompt,
                    "max_tokens": 1024
                }
            }
            prompts_jsonl.append(json_obj)
        return prompts_jsonl
            

    def prepare_environment_for_atomic_facts(self, knowledge_source):
        logger.info(f"knowledge_source: {knowledge_source}, type: {type(knowledge_source)}")
        if knowledge_source is None:
            # use the default knowledge source
            self.knowledge_source = "enwiki-20230401"
        else:
            self.knowledge_source = knowledge_source

        if self.knowledge_source not in self.retrieval:
            self.register_knowledge_source(knowledge_source)

        if type(self.topics)==type(self.generations)==str:
            self.topics = [self.topics]
            self.generations = [self.generations]
        else:
            assert type(self.topics)==type(self.generations)==list, "`topics` and `generations` should be lists."
            assert len(self.topics)==len(self.generations), "`topics` and `generations` should have the same length"

        self.generations = [clean_llama_response(gen) for gen in self.generations]

        if self.af_generator is None:
            self.af_generator = AtomicFactGenerator(self.open_ai_model, key=self.openai_key,
                                                    demon_dir=os.path.join(self.data_dir, "demos"),
                                                    cache_file=os.path.join(self.cache_dir, self.open_ai_model + ".pkl"))

        if self.verbose:
            self.topics = tqdm(self.topics)  

    def _get_atomic_facts(self, atomic_facts, knowledge_source):
        self.prepare_environment_for_atomic_facts(knowledge_source)

        logger.info("FactScore - Generating atomic facts")
  
        self.atomic_facts = []
        for topic, gen in zip(self.topics, self.generations):
            logger.info(f"FactScore - Generating atomic facts for {topic}")
            # optionally, first detect if the response is abstained
            response_abstained = is_response_abstained(gen, self.abstain_detection_type)
            #logger.info(f"FactScore - Response abstained: {response_abstained}")
            if response_abstained:
                self.atomic_facts.append(None)
                continue
            # continue only when the response is not abstained
            curr_afs, _ = self.af_generator.run(gen)
            curr_afs = [fact for _, facts in curr_afs for fact in facts]
            logger.info(f"FactScore - Number of atomic facts: {len(curr_afs)}")
            if len(curr_afs)==0:
                self.atomic_facts.append(None)
            else:
                self.atomic_facts.append(curr_afs)
            if len(self.atomic_facts) % 10 == 0:
                self.af_generator.save_cache()

        assert len(self.atomic_facts)==len(self.topics)
        self.af_generator.save_cache()

        logger.info(f"FactScore - Atomic facts generated. Total number of atomic facts: {sum([len(facts) if facts is not None else 0 for facts in self.atomic_facts])}")


    def get_score(self,
                  topics,
                  generations,
                  gamma=10,
                  atomic_facts=None,
                  knowledge_source=None,
                  verbose=False):
        
        self.topics = topics
        self.generations = generations
        self.verbose = verbose

        self._get_atomic_facts(atomic_facts, knowledge_source)

        respond_ratio = np.mean([facts is not None for facts in self.atomic_facts])

        if verbose:
            topics = tqdm(topics)

        scores = []
        init_scores = []
        decisions = []
        for topic, generation, facts in zip(self.topics, self.generations, self.atomic_facts):
            if facts is None:
                decisions.append(None)
            else:
                decision = self._get_score(topic, generation, facts, self.knowledge_source)
                score = np.mean([d["is_supported"] for d in decision])
                
                if gamma:
                    init_scores.append(score)
                    penalty = 1.0 if len(facts)>gamma else np.exp(1-gamma/len(facts))
                    score = penalty * score
                
                logger.info(f"FactScore - Score for {topic}: {score}")

                decisions.append(decision)
                scores.append(score)
                if len(scores) % 10 == 0:
                    self.save_cache()
        logger.info(f"FactScore - All scores calculated. Total number of scores: {len(scores)}")
        self.save_cache()
        logger.info(f"FactScore - Cache saved")

        out = {"score": np.mean(scores),
               "respond_ratio": respond_ratio,
               "decisions": decisions,
               "num_facts_per_response": np.mean([len(d) for d in decisions if d is not None])}

        if gamma:
            out["init_score"] = np.mean(init_scores)
        
        return out

    def atom_to_prompt(self, topic, atom, knowledge_source):
        logger.info(f"FactScore - Generating response for {topic} based on {atom}")
        passages = self.retrieval[knowledge_source].get_passages(topic, atom, k=5)
        definition = "Answer the question about {} based on the given context.\n\n".format(topic)
        context = ""
        for psg_idx, psg in enumerate(reversed(passages)):
            context += "Title: {}\nText: {}\n\n".format(psg["title"], psg["text"].replace("<s>", "").replace("</s>", ""))
        definition += context.strip()
        if not definition[-1] in string.punctuation:
            definition += "."
        prompt = "{}\n\nInput: {} True or False?\nOutput:".format(definition.strip(), atom.strip())
        messages = [{"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}]
        return messages

    def _get_score(self, topic, generation, atomic_facts, knowledge_source, cost_estimate=None):
        decisions = []
        total_words = 0
        for atom in atomic_facts:
            atom = atom.strip()
            if self.lm:
                prompt = self.atom_to_prompt(topic, atom, knowledge_source)
                output = self.lm.generate(prompt)

                #print(f"output: {output}")

                if type(output[1])==np.ndarray:
                    # when logits are available
                    logits = np.array(output[1])
                    assert logits.shape[0] in [32000, 32001]
                    true_score = logits[5852]
                    false_score = logits[7700]
                    is_supported = true_score > false_score
                else:
                    # when logits are unavailable
                    is_supported = self.answer_to_label(output[0])
            else:
                is_supported = True

            if is_supported and "npm" in self.model_name:
                npprob = self.npm[knowledge_source].get_probabilty(topic, atom)
                is_supported = npprob > 0.3

            decisions.append({"atom": atom, "is_supported": is_supported, "reflection": output[0]})

        if cost_estimate:
            return total_words
        else:
            return decisions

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

    #def clean_answer(self, answer):
    #    if SPLIT_PHRASE in answer:
    #        answer = answer.split(SPLIT_PHRASE, 1)[1].strip()
    #    if EOS_TOKEN in answer:
    #        answer = answer.split(EOS_TOKEN)[0].strip()
    #    return answer

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--input_path',
                        type=str,
                        default="data/labeled/InstructGPT.jsonl")
    parser.add_argument('--model_name',
                        type=str,
                        default="retrieval+ChatGPT")
    parser.add_argument('--gamma',
                        type=int,
                        default=10,
                        help="hyperparameter for length penalty")

    parser.add_argument('--openai_key',
                        type=str,
                        default="api.key")
    parser.add_argument('--data_dir',
                        type=str,
                        default=".cache/factscore/")
    parser.add_argument('--model_dir',
                        type=str,
                        default=".cache/factscore/")
    parser.add_argument('--cache_dir',
                        type=str,
                        default=".cache/factscore/")
    parser.add_argument('--knowledge_source',
                        type=str,
                        default=None)


    parser.add_argument('--cost_estimate',
                        type=str,
                        default="consider_cache",
                        choices=["consider_cache", "ignore_cache"])
    parser.add_argument('--abstain_detection_type',
                        type=str,
                        default=None,
                        choices=["perplexity_ai", "generic", "none"])
    parser.add_argument('--use_atomic_facts',
                        action="store_true")
    parser.add_argument('--verbose',
                        action="store_true",
                        help="for printing out the progress bar")    
    parser.add_argument('--print_rate_limit_error',
                        action="store_true",
                        help="for printing out rate limit error when using OpenAI keys")
    parser.add_argument('--n_samples',
                        type=int,
                        default=None)

    args = parser.parse_args()

    logging.basicConfig(format='%(asctime)s - %(name)s - %(message)s',
                        datefmt='%m/%d/%Y %H:%M:%S',
                        level=logging.ERROR if args.print_rate_limit_error else logging.CRITICAL)

    fs = FactScorer(model_name=args.model_name,
                    data_dir=args.data_dir,
                    model_dir=args.model_dir,
                    cache_dir=args.cache_dir,
                    openai_key=args.openai_key,
                    cost_estimate=args.cost_estimate,
                    abstain_detection_type=args.abstain_detection_type)

    tot = 0
    topics, generations, atomic_facts = [], [], []
    with open(args.input_path) as f:
        for line in f:
            dp = json.loads(line)
            tot += 1
            if args.use_atomic_facts:
                assert "annotations" in dp, "You can specify `--use_atomic_facts` only when atomic facts are available in the input data already."
                if dp["annotations"] is None:
                    continue
                topics.append(dp["topic"])
                generations.append(dp["output"])
                atomic_facts.append([atom["text"] for sent in dp["annotations"] for atom in sent["model-atomic-facts"]])
            else:
                topics.append(dp["topic"])
                generations.append(dp["output"])
            if args.n_samples is not None and tot==args.n_samples:
                break
    out = fs.get_score(topics=topics,
                       generations=generations,
                       gamma=args.gamma,
                       atomic_facts=atomic_facts if args.use_atomic_facts else None,
                       knowledge_source=args.knowledge_source,
                       verbose=args.verbose)
    logging.critical("FActScore = %.1f%%" % (100*out["score"]))
    if "init_score" in out:
        logging.critical("FActScore w/o length penalty = %.1f%%" % (100*out["init_score"]))
    logging.critical("Respond ratio = %.1f%%" % (100*out["respond_ratio"]))
    logging.critical("# Atomic facts per valid response = %.1f" % (out["num_facts_per_response"]))

    # Save out as a json file
    with open(args.input_path.replace(".jsonl", f"_factscore_output.json"), 'w') as f:
        f.write(json.dumps(out) + "\n")

