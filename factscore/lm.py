import pickle
import os
import json
import time

class LM(object):

    def __init__(self, cache_file):
        self.cache_file = cache_file
        self.cache_dict = self.load_cache()
        self.model = None
        self.add_n = 0

    def load_model(self):
        # load the model and put it as self.model
        raise NotImplementedError()

    def generate(self, prompt, system_prompt="You are a helpful assistant.", sample_idx=0, max_sequence_length=2048, max_output_length=128):
        #prompt = prompt.strip() # it's important not to end with a whitespace
        cache_key = f"{prompt}_{sample_idx}"

        if cache_key in self.cache_dict:
            value = self.cache_dict[cache_key]
            #print(f"Cache result: {value}")
            #print(f"Value type: {type(value)}")
            if type(value) == str:
                value = (value, None)
            print(f"Cache hit for {cache_key[-100:]}...")
            return value
        else:
            print(f"Warning: Cache miss for {cache_key[-100:]}...")
            return("", None)
            raise ConnectionAbortedError("Cache miss")

        if self.model is None:
            self.load_model()

        generated = self._generate(prompt, system_prompt, max_sequence_length=max_sequence_length, max_output_length=max_output_length)

        self.cache_dict[cache_key] = generated
        self.add_n += 1
        return generated
    
    def set_cache(self, cache_dict):
        modified_cache_dict = {f"{key}_0": value for key, value in cache_dict.items()}
        self.cache_dict = modified_cache_dict

    def append_cache(self, additional_cache_dict):
        #modified_cache_dict = {f"{json.loads(key[1])['content']}_0": value for key, value in additional_cache_dict.items()}
        modified_cache_dict = {f"{key}_0": value for key, value in additional_cache_dict.items()}
        sample_key = list(modified_cache_dict.keys())[0]
        print(f"Additional cache size: {len(modified_cache_dict)}")
        print(f"Original cache size: {len(self.cache_dict)}")
        print(f"Sample key: {sample_key}")
        print(f"sample key exists in current cache: {sample_key in self.cache_dict}")
        self.cache_dict.update(modified_cache_dict)
        print(f"Updated cache size: {len(self.cache_dict)}")
        self.add_n += len(modified_cache_dict)
        self.save_cache()

    def save_cache(self):
        if self.add_n == 0:
            return

        # load the latest cache first, since if there were other processes running in parallel, cache might have been updated
        for k, v in self.load_cache().items():
            self.cache_dict[k] = v

        with open(self.cache_file, "wb") as f:
            pickle.dump(self.cache_dict, f)

    def load_cache(self, allow_retry=True):
        if os.path.exists(self.cache_file):
            while True:
                try:
                    with open(self.cache_file, "rb") as f:
                        cache = pickle.load(f)
                    break
                except Exception as e:
                    if not allow_retry:
                        assert False
                    print (f"Pickle Error: Retry in 5sec... {e}")
                    time.sleep(5)        
        else:
            cache = {}
        return cache