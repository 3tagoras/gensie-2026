import os
import json
from typing import Any, Dict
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
            schema_type = "class"
            description = f"The {schema.get("title")}: {", ".join(schema["enum"])}"

        
        if schema_type == "array":
            item_schema = schema.get("items", {})

            schema_type =f"{item_schema.get("type")} array"

        return  f"Extract a {schema_type} of {description}"

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """
        Executes the extraction using OpenAI's response_format for strict schema compliance.
        """
        prompt = task.get_input_prompt()
        logger.info("INSTRUCTION "+task.instruction+"\\n"*5)
        #logger.info("INPUT "+task.input_text)
        #logger.info("SCHEMA "+str(type(task.target_schema))) # its a dict
        content = self.make_empty(task.target_schema)
        logger.info("CONTENT "+str(content))
        #logger.info("CONTENT TYPE "+str(type(content))) # its a dict
        logger.info("RESPONSE "+str(json.dumps(content, ensure_ascii=False, indent=2)))

        # Call OpenAI with the task's JSON schema
        """
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise data extraction agent.",
                },
                {"role": "user", "content": prompt},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "extraction",
                    "schema": task.target_schema,
                    "strict": True,
                },
            },
        )
        """
        # Parse the structured JSON response
        try:
            #content = response.choices[0].message.content
            #return json.loads(content)
            return json.loads(json.dumps(content, ensure_ascii=False, indent=2))
        except (json.JSONDecodeError, AttributeError, IndexError) as e:
            # Fallback for unexpected API errors
            return {"error": f"Failed to parse model response: {str(e)}"}
        except Exception as e:
            logger.error(str(e))
            return {"error": str(e)}

    