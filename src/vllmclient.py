from openai import OpenAI
import logging
import time

openai_api_key = "EMPTY"
openai_api_base = "http://127.0.0.1:8000/v1"
default_model = "Qwen/Qwen3-0.6B"

class VllmClient(OpenAI):
    def __init__(self, model=None, attempt_delay = 5, attempt_limit = 10, api_key=None, base_url=None, logger_name=None):

        if model is None:
            model = default_model
        if logger_name is None:
            logger_name = "VllmClient"

        self.model = model
        self.attempt_delay = attempt_delay
        self.attempt_limit = attempt_limit
        self.attempt = 0
        self.logger_name = logger_name
        self.logger = logging.getLogger(logger_name)

        if api_key is None:
            api_key = openai_api_key
        if base_url is None:
            base_url = openai_api_base

        #base_url = openai_api_base

        super().__init__(
            api_key=api_key,
            base_url=base_url)

    def prompt(self, messages, temperature=1, model=None):
        if model is None:
            model = self.model
        response = self.try_vllm_call(messages, temperature, model)
        return response.choices[0].message.content
    
    def try_vllm_call(self, messages, temperature, model):
        for i in range(self.attempt_limit):
            try:
                return self.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature
                )
            except Exception as exc:
                if self.attempt >= self.attempt_limit:
                    raise exc
                self.attempt += 1
                time.sleep(self.attempt_delay)
                continue