from factscore.lm import LM
import sys
import time
from groq import Groq
import numpy as np
import logging

class GroqAIModel(LM):

    def __init__(self, groq_keys=[], model_name="llama-3.2-90b-text-preview", cache_file=None):
        self.model_name = model_name
        self.groq_keys = groq_keys
        self.key_index = 0
        self.MAX_ATTEMPTS = len(groq_keys)*2 
        self.temp = 0.00001
        self.save_interval = 100
        super().__init__(cache_file)

    def load_model(self):
        print(f"Loading Groq API model")
        self.model = Groq(
            api_key=self.groq_keys[0],
        )

    def _generate(self, messages, system_prompt, max_sequence_length=2048, max_output_length=128, attempt=1):
        # return a tuple of string (generated text) and metadata (any format)
        if self.add_n % self.save_interval == 0:
            self.save_cache()
        if type(messages) == str:
            messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": messages}]
        #print(f"Calling Groq API with message: {messages}")

        #response = self.model.chat.completions.create(
        #    messages=messages,
        #    model=self.model_name,
        #)
        #print(f"Response from Groq API: {response}")
        #output = response.choices[0].message.content
        #return output, response


        try:
            #print(f"\n\n###\n\nCalling Groq API with message: {messages[-1]}")
            response = self.model.chat.completions.create(
                messages=messages,
                temperature=self.temp,
                model=self.model_name,
            )
            #print(f"Response from Groq API: {response}\n\n>>>\n\n")
            output = response.choices[0].message.content
            self.change_key()
            return output, response
        
        except Exception as e:
            print(e)
            print("Error in groq prompt")
            self.key_index = (self.key_index + 1) % len(self.groq_keys)  # Use the next API key
            self.model.api_key = self.groq_keys[self.key_index]  # Update the API key of the client
            if attempt < self.MAX_ATTEMPTS:
                return self._generate(messages, attempt + 1)  # Retry #with the new API key
            else:
                return "Error: Maximum number of attempts reached"
            

    def change_key(self):
        self.key_index = (self.key_index + 1) % len(self.groq_keys)
        self.model.api_key = self.groq_keys[self.key_index]
            
