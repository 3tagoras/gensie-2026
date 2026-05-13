import copy
import json
import logging
import os
import re
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from gensie.agent import GenSIEAgent
from gensie.task import Task

load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("liner")

SYSTEM_PROMPT = (
    "You are a precise data extraction agent. "
    "First fill \"_relevant\" with only the sentences from the text that are "
    "directly useful for answering the instruction — be selective. "
    "Then extract each field using only that focused context. "
    "If a field\'s value is not present in the text, return null — never invent values."
)

# ─────────────────────────────────────────────────────────────────────────────
# Technique 1 — Schema Field Enrichment
# ─────────────────────────────────────────────────────────────────────────────

def _to_readable(name: str) -> str:
    """'effDt' → 'eff dt',  'amount_net_usd' → 'amount net usd'."""
    name = re.sub(r"([A-Z])", r" \1", name)
    return name.replace("_", " ").replace("-", " ").strip().lower()


def _enrich_node(node: Dict, defs: Dict) -> None:
    """Recursively annotate every field that lacks a description."""
    if not isinstance(node, dict):
        return

    if "$ref" in node:
        key = node["$ref"].split("/")[-1]
        if key in defs:
            _enrich_node(defs[key], defs)
        return

    if node.get("type") == "object":
        for field_name, props in node.get("properties", {}).items():
            if "description" not in props:
                props["description"] = f"the {_to_readable(field_name)}"
            if "enum" in props:
                options = ", ".join(f'"{e}"' for e in props["enum"])
                props["description"] += f" — must be one of: {options}"
            _enrich_node(props, defs)

    elif node.get("type") == "array":
        _enrich_node(node.get("items", {}), defs)

    elif "anyOf" in node:
        for branch in node["anyOf"]:
            _enrich_node(branch, defs)


def enrich_schema(schema: Dict) -> Dict:
    """
    Return a deep copy of *schema* with auto-generated descriptions on every
    field that lacks one. Only adds metadata — safe with strict=True.
    """
    schema = copy.deepcopy(schema)
    defs = schema.get("$defs", {})
    _enrich_node(schema, defs)
    for defn in defs.values():
        _enrich_node(defn, defs)
    return schema


# ─────────────────────────────────────────────────────────────────────────────
# Technique 2 — Relevant Passage Pre-Selection
# ─────────────────────────────────────────────────────────────────────────────

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"\(\[])")


def _split_sentences(text: str) -> List[str]:
    parts = _SENTENCE_BOUNDARY.split(text)
    return [p.strip() for p in parts if len(p.strip()) > 10]


def select_passages(text: str, query: str, k: int = 20) -> str:
    """
    Return the top-k most query-relevant sentences in their original order.
    Pure TF-IDF cosine similarity — CPU only, no downloads.

    Falls back to the full text when the text is short, already fits within
    k sentences, or vectorisation raises any error.
    """
    if len(text.split()) < 150:
        return text

    sentences = _split_sentences(text)
    if len(sentences) <= k:
        return text

    try:
        corpus = sentences + [query]
        vecs = TfidfVectorizer(
            stop_words="english",
            max_features=15_000,
            sublinear_tf=True,
        ).fit_transform(corpus)
        scores = cosine_similarity(vecs[-1:], vecs[:-1]).flatten()
        top_indices = sorted(
            sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        )
        return " ".join(sentences[i] for i in top_indices)

    except Exception as exc:
        logger.warning("Passage selection failed (%s) — using full text", exc)
        return text


# ─────────────────────────────────────────────────────────────────────────────
# Technique 3 — Scratchpad field (_relevant)
# ─────────────────────────────────────────────────────────────────────────────

def add_scratchpad(schema: Dict) -> Dict:
    """
    Prepend a free-text \'_relevant\' field to the schema.

    Because autoregressive models generate left-to-right, filling this field
    first forces the model to select relevant passages before it touches the
    actual extraction fields — acting as an inline chain-of-thought step.

    The field is stripped from the final output before returning to the caller.
    Works with strict=True because we rebuild required + additionalProperties.
    """
    schema = copy.deepcopy(schema)
    props = schema.get("properties", {})
    required = schema.get("required", list(props.keys()))
    defs = schema.get("$defs", {})

    schema["properties"] = {
        "_relevant": {
            "type": "string",
            "description": (
                "Copy only the sentences or short phrases from the text that are "
                "directly needed to answer the instruction. Be selective and brief."
            ),
        },
        **props,
    }
    schema["required"] = ["_relevant", *required]
    schema["additionalProperties"] = False
    if defs:
        schema["$defs"] = defs
    return schema


# ─────────────────────────────────────────────────────────────────────────────
# Agent
# ─────────────────────────────────────────────────────────────────────────────

class SelectAgent(GenSIEAgent):
    """
    Drop-in replacement for BasicAgent. Same single-call / json_schema pattern
    with three zero-shot-friendly enhancements applied before the request.
    """

    def __init__(self):
        self.client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL"),
            api_key=os.getenv("OPENAI_API_KEY", "sk-dummy"),
        )

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        logger.info("INSTRUCTION: %s", task.instruction)

        # ── 1. Enrich schema ────────────────────────────────────────────────
        enriched = enrich_schema(task.target_schema)

        # ── 2. Select relevant passages ─────────────────────────────────────
        focused_text = select_passages(task.input_text, task.instruction)
        logger.info(
            "Passage selection: %d → %d words",
            len(task.input_text.split()),
            len(focused_text.split()),
        )

        # ── 3. Inject scratchpad field ──────────────────────────────────────
        schema_with_scratchpad = add_scratchpad(enriched)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Instruction: {task.instruction}\n\nText:\n{focused_text}",
            },
        ]

        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "extraction",
                        "schema": schema_with_scratchpad,
                        "strict": True,
                    },
                },
            )
            content = response.choices[0].message.content
            result = json.loads(content)

            # Strip internal scratchpad — callers only see the actual fields
            relevant = result.pop("_relevant", "")
            logger.info("_relevant: %s", relevant)
            logger.info("RESULT: %s", result)
            return result

        except (json.JSONDecodeError, AttributeError, IndexError) as exc:
            return {"error": f"Failed to parse model response: {exc}"}
        except Exception as exc:
            logger.error("Unexpected error: %s", exc)
            return {"error": str(exc)}