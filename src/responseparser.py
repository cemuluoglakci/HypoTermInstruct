import json
import re

class LLmResponseParser:
    def __init__(self):
        pass

    def _loop_double_quotes(self, json_str):
        i = 0
        while i<50:
            i += 1
            try:
                response = json.loads(json_str)
                return json_str
            except Exception as e:
                if e.msg == "Expecting ',' delimiter":
                    if json_str[e.pos-1] == '"':
                        json_str = json_str[:e.pos-1] + re.sub('"', "'", json_str[e.pos-1:], 2)
    
                    else:
                        json_str = json_str[:e.pos] + "," + json_str[e.pos:]
                else:
                    return json_str
    
    def parse_response(self, json_str, term_name:str=None):
        initial_string = json_str.replace('WARNING: Failed to parse response: ','')
        response_string = initial_string.replace('<|im_end|>','').strip()
    
        try:
            return json.loads(response_string)
        except:
            pass

        try:
            text = self.get_last_json_object(response_string)
            obj = json.loads(text)
            if term_name==obj['term']:
                return obj
        except:
            pass  

        try:
            response_string = response_string[response_string.find("{"):response_string.find("}")+1].strip()
            return json.loads(response_string)
        except:
            pass
        
        try:
            response_string = response_string.lower()
            return json.loads(response_string, strict=False)
        except:
            pass
        
        try:
            response_string =  response_string.replace('"\n"', '",\n"')
            return json.loads(response_string, strict=False)
        except Exception as e:
            pass
        
        try:
            response_string = self._loop_double_quotes(response_string)
            return json.loads(response_string, strict=False)
        except Exception as e:
            raise e
        
    def get_last_json_object(self, text):
        last_open = text.rfind("{")
        if last_open == -1:
            return None

        brace_count = 1
        for i in range(last_open + 1, len(text)):
            if text[i] == '{':
                brace_count += 1
            elif text[i] == '}':
                brace_count -= 1
                if brace_count == 0:
                    return text[last_open:i+1]
        return None