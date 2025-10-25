from factscore.lm import LM
import openai
import sys
import time
import os
import numpy as np
import logging

class OpenAIModel(LM):

    def __init__(self, model_name, cache_file=None, key="api.key"):
        self.model_name = model_name
        self.key_path = key
        openai.api_key = key.strip()
        self.temp = 0.00001
        self.save_interval = 100
        super().__init__(cache_file)

    def load_model(self):
        # load api key
        openai.api_key = self.key_path.strip()
        self.model = self.model_name

    def _generate(self, messages, system_prompt, max_sequence_length=2048, max_output_length=128):
        if self.add_n % self.save_interval == 0:
            self.save_cache()
        # return a tuple of string (generated text) and metadata (any format)
        # This should be about generating a response from the prompt, no matter what the application is

        # Construct the prompt send to ChatGPT
        if type(messages) == str:
            messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": messages}]
        # Call API
        response = self.call_ChatGPT(messages, max_len=max_sequence_length)
        # Get the output from the response
        output = response.choices[0].message.content
        return output, response

    def call_ChatGPT(self, messages, max_len=1024):
        # call GPT-3 API until result is provided and then return it
        print("Calling ChatGPT API")
        response = None
        received = False
        num_rate_errors = 0
        while not received:
            try:
                response = openai.chat.completions.create(model=self.model_name,
                                                        messages=messages,
                                                        max_tokens=max_len,
                                                        temperature=self.temp)
                received = True
            except:
                # print(message)
                num_rate_errors += 1
                error = sys.exc_info()[0]
                if error == openai.error.InvalidRequestError:
                    # something is wrong: e.g. prompt too long
                    logging.critical(f"InvalidRequestError\nPrompt passed in:\n\n{messages}\n\n")
                    assert False

                logging.error("API error: %s (%d). Waiting %dsec" % (error, num_rate_errors, np.power(2,    num_rate_errors)))
                time.sleep(np.power(2, num_rate_errors))

        print(f"\n\n###\n\nmessage: {messages}\n\nresponse: {response.choices[0].message.content}\n\n***\n\n")
        return response


def call_GPT3(prompt, model_name="davinci-002", max_len=512, temp=0.7, num_log_probs=0, echo=False, verbose=False):
    # call GPT-3 API until result is provided and then return it
    print("Calling GPT-3 API")
    response = None
    received = False
    num_rate_errors = 0
    while not received:
        try:
            response = openai.completions.create(model=model_name,
                                                prompt=prompt,
                                                max_tokens=max_len,
                                                temperature=temp,
                                                logprobs=num_log_probs,
                                                echo=echo)
            received = True
        except:
            error = sys.exc_info()[0]
            num_rate_errors += 1
            #if error == openai.error.InvalidRequestError:
            #    # something is wrong: e.g. prompt too long
            #    logging.critical(f"InvalidRequestError\nPrompt passed in:\n\n{prompt}\n\n")
            #    assert False
            logging.error("API error: %s (%d)" % (error, num_rate_errors))
            time.sleep(np.power(2, num_rate_errors))
    print(f"\n\n###\n\nmessage: {prompt}\n\nresponse: {response.choices[0].text}\n\n***\n\n")
    return response
