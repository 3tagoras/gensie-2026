import os
import json
from typing import Any, Dict
from pydantic import BaseModel
from openai import OpenAI
from gensie.agent import GenSIEAgent
from gensie.task import Task
from dotenv import load_dotenv
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


load_dotenv()
logger = logging.getLogger("liner")

class Step(BaseModel):
    output: str

class LineAgent(GenSIEAgent):
    """
    Reference implementation using OpenAI Structured Outputs.
    Configurable via environment variables:
    - OPENAI_BASE_URL: (Optional) Custom endpoint for local LLMs.
    - OPENAI_API_KEY: (Required) Your API key.
    """

    def __init__(self):
        self.client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL"),
            api_key=os.getenv("OPENAI_API_KEY", "sk-dummy"),
        )

    def make_empty(self,schema:Dict[str, Any], defs:Dict[str, Any]=None) ->Dict[str,Any]:
        """
        Make a mock template with the same keys as the asked task, 
        but with the description instead of the actual value
        """
        if defs is None:
            defs = schema.get("$defs", {})
        schema_type = schema.get("type")
        if schema_type == "object":
            result = {}

            for key, subschema in schema.get("properties", {}).items():
                result[key] = self.make_empty(subschema,defs)

            return result
        #print(defs)
        description = schema.get("description")
        # Resolve refs
        if "$ref" in schema:
            ref = schema["$ref"]

            if ref.startswith("#/$defs/"):
                key = ref.split("/")[-1]
                return self.make_empty(defs.get(key),defs)

        # anyOf handling
        if "anyOf" in schema:
            schema_type = " or ".join([i.get("type") for i in schema["anyOf"]])


        # enum handling
        if "enum" in schema:
            schema_type = "option"
            description = f"this list {schema.get("title")}: {", ".join(schema["enum"])}"

        
        if schema_type == "array":
            item_schema = schema.get("items", {})

            schema_type =f"{item_schema.get("type")} array"

        return  f"Extract a single {schema_type} of {description}"

    

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """
        Executes the extraction using OpenAI's response_format for strict schema compliance.
        """
        prompt = task.get_input_prompt()
        logger.info("INSTRUCTION "+task.instruction)
        #logger.info("INPUT "+task.input_text)
        #logger.info("SCHEMA "+str(type(task.target_schema))) # its a dict
        content = self.make_empty(task.target_schema)
        logger.info("CONTENT "+str(content))
        #logger.info("CONTENT TYPE "+str(type(content))) # its a dict

        summary = self.client.chat.completions.create(
                            model=model,
                            messages=[
                                {
                                    "role": "system",
                                    "content": "You are a precise and brief data extraction agent.",
                                },{
                                    "role": "system",
                                    "content": "Select from the given text only the relevant information to answer accurately the instruction to later extraction process",
                                },
                                {"role": "user", "content": f"Instruction :{task.instruction}"},
                                {"role": "user", "content": f"Text :{task.input_text}"},
                            ],
                        )
        summary = summary.choices[0].message.content

        for x, y in content.items():
            logger.info("FOR "+x+" = "+y)
            res = self.client.chat.completions.create(
                            model=model,
                            messages=[
                                {
                                    "role": "system",
                                    "content": "You are a precise data extraction agent.",
                                },{
                                    "role": "system",
                                    "content": "From the given input answer in plain txt brief strings, no explanation",
                                },
                                {
                                    "role": "system",
                                    "content": f"Text: {summary}",
                                },
                                {"role": "user", "content": y},
                            ],
                        )
            content[x] = res.choices[0].message.content
            logger.info("GENERETED "+content[x])
            
        response = json.dumps(content, ensure_ascii=False, indent=2)
        logger.info("RESPONSE "+str(response))
        # Parse the structured JSON response
        try:
            #content = response.choices[0].message.content
            #return json.loads(content)
            return json.loads(response)
        except (json.JSONDecodeError, AttributeError, IndexError) as e:
            # Fallback for unexpected API errors
            return {"error": f"Failed to parse model response: {str(e)}"}
        except Exception as e:
            logger.error(str(e))
            return {"error": str(e)}

    