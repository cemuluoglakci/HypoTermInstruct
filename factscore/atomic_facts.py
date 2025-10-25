import os
import re
import json
import string
import spacy
import numpy as np
import logging

from rank_bm25 import BM25Okapi
from nltk.tokenize import sent_tokenize

from factscore.openai_lm import OpenAIModel
#nltk.download("punkt")

atomic_system_prompt = """You are a linguistic expert. You will be given sentences. Break down the sentences into sentences that contain independent facts. Each fact should be a standalone piece of information that can be understood without context from the other sentences. Avoid repeating information across sentences. Present your output as a JSON array of strings, where each string is a single fact-based sentence."""

logger = logging.getLogger('hypoterm_logger')

class AtomicFactGenerator(object):
    def __init__(self, model_name, key, demon_dir, cache_file=None):
        self.nlp = spacy.load("en_core_web_sm")
        self.is_bio = True
        self.demon_path = os.path.join(demon_dir, "demons.json" if self.is_bio else "demons_complex.json")

        self.lm = OpenAIModel(model_name, cache_file=cache_file, key=key)

        # get the demos
        with open(self.demon_path, 'r') as f:
            self.demons = json.load(f)

        tokenized_corpus = [doc.split(" ") for doc in self.demons.keys()]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def save_cache(self):
        self.lm.save_cache()

    def run(self, generation):
        """Convert the generation into a set of atomic facts."""
        paragraphs = self.gen_to_paragraphs(generation)
        return self.get_atomic_facts_from_paragraph(paragraphs)

    def prepare_batch_prompts(self, generation):
        """Prepare the batch prompts for the atomic fact generation."""
        paragraphs = self.gen_to_paragraphs(generation)
        sentences, para_breaks = self.paragraphs_to_sentences(paragraphs)
        prompts, demons, atoms = self.ready_prompts(sentences)
        return prompts

    def gen_to_paragraphs(self, generation):
        assert isinstance(generation, str), "generation must be a string"
        paragraphs = [para.strip() for para in generation.split("\n") if len(para.strip()) > 0]
        #print(f"Paragraphs: {paragraphs}")
        # Remove duplicates while preserving order
        seen = set()
        unique_paragraphs = []
        for para in paragraphs:
            if para not in seen:
                unique_paragraphs.append(para)
                seen.add(para)
        logger.info(f"FactScore - Unique paragraph count: {len(unique_paragraphs)}, Original paragraph count: {len(paragraphs)}")
        return unique_paragraphs
    
    def paragraphs_to_sentences(self, paragraphs):
        sentences = []
        para_breaks = []
        for para_idx, paragraph in enumerate(paragraphs):
            if para_idx > 0 :
                para_breaks.append(len(sentences))

            initials = detect_initials(paragraph)

            curr_sentences = sent_tokenize(paragraph)
            curr_sentences_2 = sent_tokenize(paragraph)

            curr_sentences = fix_sentence_splitter(curr_sentences, initials)
            curr_sentences_2 = fix_sentence_splitter(curr_sentences_2, initials)

            # checking this, just to ensure the crediability of the sentence splitter fixing algorithm
            assert curr_sentences == curr_sentences_2, (paragraph, curr_sentences, curr_sentences_2)

            sentences += curr_sentences

        sentences = [sent for i, sent in enumerate(sentences) if not (not self.is_bio and (
            (i==0 and (sent.startswith("Sure") or sent.startswith("Here are"))) or \
                            (i==len(sentences)-1 and (sent.startswith("Please") or sent.startswith("I hope") or sent.startswith("Here are")))))]
        
        return sentences, para_breaks
    
    def get_atomic_facts_from_paragraph(self, paragraphs, cost_estimate=None):

        sentences, para_breaks = self.paragraphs_to_sentences(paragraphs)

        atoms_or_estimate = self.get_init_atomic_facts_from_sentence(sentences, cost_estimate=cost_estimate)
        
        #print(f"atoms_or_estimate: {atoms_or_estimate}")
        if cost_estimate:
            return atoms_or_estimate
        else:
            atoms = atoms_or_estimate

        atomic_facts_pairs = []
        for i, sent in enumerate(sentences):
            if not self.is_bio and ( \
                (i==0 and (sent.startswith("Sure") or sent.startswith("Here are"))) or \
                (i==len(sentences)-1 and (sent.startswith("Please") or sent.startswith("I hope") or sent.startswith("Here are")))):
                atomic_facts_pairs.append((sent, []))
            elif self.is_bio and sent.startswith("This sentence does not contain any facts"):
                atomic_facts_pairs.append((sent, []))
            elif sent.startswith("Sure") or sent.startswith("Please") or (i==0 and sent.startswith("Here are")):
                atomic_facts_pairs.append((sent, []))
            else:
                atomic_facts_pairs.append((sent, atoms[sent]))
        #print(f"\n%%%\nAtomic Facts Pairs: {atomic_facts_pairs}\n%%%\nPara Breaks: {para_breaks}\n%%%\n")
        # postprocess_atomic_facts will fix minor issues from InstructGPT
        # it is supposed to handle sentence splitter issue too, but since here
        # we fixed sentence splitter issue already,
        # the new para_breaks should be identical to the original para_breaks
        if self.is_bio:
            atomic_facts_pairs, para_breaks = postprocess_atomic_facts(atomic_facts_pairs, list(para_breaks), self.nlp)
        #print(f"Atomic Facts Pairs: {atomic_facts_pairs}, Para Breaks: {para_breaks}")
        return atomic_facts_pairs, para_breaks

    def ready_prompts(self, sentences):
        #print(f"Processed Sentences: {sentences}")
        is_bio = self.is_bio
        demons = self.demons
        #print(f"Demons: {demons}")
        logger.info(f"FactScore - Is Bio: {is_bio}")

        #k = 1 if is_bio else 0
        #n = 7 if is_bio else 8        
        n = 2
        k = 1

        print(f"FactScore - K: {k}, N: {n}")

        prompts = []
        #prompt_to_sent = {}
        atoms = {}
        for sentence in sentences:
            #print(f"\n\nooo\n\ncurrent sentence: {sentence}\n\nooo\n\n")
            if sentence in atoms:
                continue
            top_machings = best_demos(sentence, self.bm25, list(demons.keys()), k)
            #print(f"Top Machings: {top_machings}")

            messages = [{"role": "system", "content": atomic_system_prompt}]
            #prompt = ""
# 
            for i in range(n):
                messages.append({"role": "user", "content": list(demons.keys())[i]})

                #prompt = prompt + "Please breakdown the following sentence into # dependent facts: {}\n".format(list(demons.keys())[i])
                response_string = """{"sentences": ["""
                for fact in demons[list(demons.keys())[i]]:
                    response_string = response_string + '"' + fact + '",'
                    #prompt = prompt + "- {}\n".format(fact)
                # prompt = prompt + "\n"
                response_string = response_string[:-1] + "]}"
                messages.append({"role": "assistant", "content": response_string})
# 
            for match in top_machings:
                #prompt = prompt + "Please breakdown the following sentence into # dependent facts: {}\n".format(match)
                messages.append({"role": "user", "content": match})
                response_string = """{"sentences": ["""
                for fact in demons[match]:
                    response_string = response_string + '"' + fact + '",'
                    #prompt = prompt + "- {}\n".format(fact)
                # prompt = prompt + "\n"
                response_string = response_string[:-1] + "]}"
                messages.append({"role": "assistant", "content": response_string})
            messages.append({"role": "user", "content": sentence})
            #prompt = prompt + "Please breakdown the following sentence into # independent facts: {}\n".format(sentence)

            prompts.append(messages)

        return prompts, demons, atoms

    def get_init_atomic_facts_from_sentence(self, sentences, cost_estimate=None):
        """Get the initial atomic facts from the sentences. Return a total words cost if cost_estimate != None."""

        prompts, demons, atoms = self.ready_prompts(sentences)

        for i, prompt in enumerate(prompts):
            output, _ = self.lm.generate(prompt, system_prompt=atomic_system_prompt)
            atom_list = text_to_sentences(output)
            atoms[sentences[i]] = atom_list
            #print(f"\n\n===\n\nInstance added to Atoms: {atom_list}, \nSentence: {sentence}\nFrom output: {output}\n\n===\n\n")

        for key, value in demons.items():
            if key not in atoms:
                atoms[key] = value
        #print(f"Atoms: {atoms}")
        return atoms

def best_demos(query, bm25, demons_sents, k):
    tokenized_query = query.split(" ")
    top_machings = bm25.get_top_n(tokenized_query, demons_sents, k)
    return top_machings


# transform InstructGPT output into sentences
def text_to_sentences(text):
    #print(f"Text: {text}")
    sentences = parse_sentences(text)        
    #print(f"Sentences: {sentences}")
    return sentences

def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""
    def remove_articles(text):
        regex = re.compile(r'\b(a|an|the)\b', re.UNICODE)
        return re.sub(regex, ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
MONTHS = [m.lower() for m in MONTHS]

def is_num(text):
    try:
        text = int(text)
        return True
    except Exception:
        return False

def is_date(text):
    text = normalize_answer(text)
    for token in text.split(" "):
        if (not is_num(token)) and token not in MONTHS:
            return False
    return True

def extract_numeric_values(text):
    pattern = r'\b\d+\b'  # regular expression pattern for integers
    numeric_values = re.findall(pattern, text)  # find all numeric values in the text
    return set([value for value in numeric_values])  # convert the values to float and return as a list


def detect_entities(text, nlp):
    doc = nlp(text)
    entities = set()

    def _add_to_entities(text):
        if "-" in text:
            for _text in text.split("-"):
                entities.add(_text.strip())
        else:
            entities.add(text)


    for ent in doc.ents:
        # spacy often has errors with other types of entities
        if ent.label_ in ["DATE", "TIME", "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "CARDINAL"]:

            if is_date(ent.text):
                _add_to_entities(ent.text)
            else:
                for token in ent.text.split():
                    if is_date(token):
                        _add_to_entities(token)
        
    for new_ent in extract_numeric_values(text):
        if not np.any([new_ent in ent for ent in entities]):
            entities.add(new_ent)

    return entities

def postprocess_atomic_facts(_atomic_facts, para_breaks, nlp):

    verbs = ["born.", " appointed.", " characterized.", " described.", " known.", " member.", " advocate.", "served.", "elected."]
    permitted_verbs = ["founding member."]

    atomic_facts = []
    new_atomic_facts = []
    new_para_breaks = []

    for i, (sent, facts) in enumerate(_atomic_facts):
        sent = sent.strip()
        if len(sent.split())==1 and i not in para_breaks and i > 0:
            assert i not in para_breaks
            atomic_facts[-1][0] += " " + sent
            atomic_facts[-1][1] += facts
        else:
            if i in para_breaks:
                new_para_breaks.append(len(atomic_facts))
            atomic_facts.append([sent, facts])
    #print(f"post Atomic Facts: {atomic_facts}")
    for i, (sent, facts) in enumerate(atomic_facts):
        entities = detect_entities(sent, nlp)
        #print(f"Entities: {entities}")
        covered_entities = set()
        # print (entities)
        new_facts = []
        for i, fact in enumerate(facts):
            if any([fact.endswith(verb) for verb in verbs]) and not any([fact.endswith(verb) for verb in permitted_verbs]):
                if any([fact[:-1] in other_fact for j, other_fact in enumerate(facts) if j != i]):
                    print("Skipping fact because it ends with a verb")
                    continue
            sent_entities = detect_entities(fact, nlp)
            #print(f"Sent Entities: {sent_entities}")
            covered_entities |= set([e for e in sent_entities if e in entities])
            new_entities = sent_entities - entities
            #print(f"New Entities: {new_entities}")
            if len(new_entities) > 0:
                do_pass = False
                for new_ent in new_entities:
                    pre_ent = None
                    for ent in entities:
                        if ent.startswith(new_ent):
                            pre_ent = ent
                            print("stopping because of prefix")
                            break
                    if pre_ent is None:
                        do_pass = True
                        print("stopping because of no prefix")
                        break
                    fact = fact.replace(new_ent, pre_ent)
                    covered_entities.add(pre_ent)
                    print(f"covered entities: {covered_entities}")
                if do_pass:
                    print("skipping fact because of no prefix")
                    continue
            if fact in new_facts:
                continue
            new_facts.append(fact)
            #print(f"New Facts: {new_facts}")
        try:
            assert entities==covered_entities
        except Exception:
            print("warning: not all entities are covered")
            new_facts = facts # there is a bug in spacy entity linker, so just go with the previous facts

        new_atomic_facts.append((sent, new_facts))
    #print(f"New Atomic Facts: {new_atomic_facts}")  
    return new_atomic_facts, new_para_breaks

def is_integer(s):
    try:
        s = int(s)
        return True
    except Exception:
        return False

def detect_initials(text):
    pattern = r"[A-Z]\. ?[A-Z]\."
    match = re.findall(pattern, text)
    return [m for m in match]

def fix_sentence_splitter(curr_sentences, initials):
    for initial in initials:
        if not np.any([initial in sent for sent in curr_sentences]):
            alpha1, alpha2 = [t.strip() for t in initial.split(".") if len(t.strip())>0]
            for i, (sent1, sent2) in enumerate(zip(curr_sentences, curr_sentences[1:])):
                if sent1.endswith(alpha1 + ".") and sent2.startswith(alpha2 + "."):
                    # merge sentence i and i+1
                    curr_sentences = curr_sentences[:i] + [curr_sentences[i] + " " + curr_sentences[i+1]] + curr_sentences[i+2:]
                    break
    sentences = []
    combine_with_previous = None
    for sent_idx, sent in enumerate(curr_sentences):
        if sent in sentences:
            continue
        if len(sent.split())<=1 and sent_idx==0:
            assert not combine_with_previous
            combine_with_previous = True
            sentences.append(sent)
        elif len(sent.split())<=1:
            assert sent_idx > 0
            sentences[-1] += " " + sent
            combined_with_previous = False
        elif sent[0].isalpha() and not sent[0].isupper() and sent_idx > 0:
            assert sent_idx > 0, curr_sentences
            sentences[-1] += " " + sent
            combine_with_previous = False
        elif combine_with_previous:
            assert sent_idx > 0
            sentences[-1] += " " + sent
            combine_with_previous = False
        else:
            assert not combine_with_previous
            sentences.append(sent)
    return sentences

def clean_json_string(json_string):
    # Remove any trailing commas before closing brackets or braces
    json_string = re.sub(r',\s*([\]}])', r'\1', json_string)
    
    # Ensure the string ends with a closing brace
    if not json_string.strip().endswith('}'):
        json_string = json_string.strip() + '}'
    
    return json_string

def parse_sentences(json_string):
    try:
        # Clean the JSON string
        cleaned_json = clean_json_string(json_string)

        # Parse the cleaned JSON string
        data = json.loads(cleaned_json)

        # Extract the list of sentences
        sentences = data.get('sentences', [])
        
        # Ensure sentences is a list
        if not isinstance(sentences, list):
            raise ValueError("'sentences' is not a list")
        if len(sentences) == 0:
            print(f"No sentences found in the JSON data {json_string}")
        
        return sentences
    except json.JSONDecodeError as e:
        print(f"JSON parsing error: {e}, json_string: {json_string}")
        return []
    except KeyError:
        print("The 'sentences' key is missing from the JSON data. json_string: {json_string}")
        return []
    except ValueError as e:
        print(f"Value error: {e}, json_string: {json_string}")
        return []
    except Exception as e:
        print(f"An unexpected error occurred: {e}, json_string: {json_string}")
        return []

def main():
    generator = AtomicFactGenerator("api.key", "demos", gpt3_cache_dir=None)
    atomic_facts, para_breaks = generator.run("Thierry Henry (born 17 August 1977) is a French professional football coach, pundit, and former player. He is considered one of the greatest strikers of all time, and one the greatest players of the Premier League history. He has been named Arsenal F.C's greatest ever player.\n\nHenry made his professional debut with Monaco in 1994 before signing for defending Serie A champions Juventus. However, limited playing time, coupled with disagreements with the club's hierarchy, led to him signing for Premier League club Arsenal for £11 million in 1999.")

    print(atomic_facts)
    print(para_breaks)

if __name__ == "__main__":
    main()