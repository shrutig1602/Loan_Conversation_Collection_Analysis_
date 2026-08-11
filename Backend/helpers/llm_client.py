"""
llm_client.py
Thin wrapper around Groq (via langchain_groq) using Pydantic structured
output 
"""

import os
import time
from typing import Optional, Type, TypeVar

from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel

MODEL_NAME = "openai/gpt-oss-120b"  
TEMPERATURE = 0  
MAX_TOKENS = 1000
MAX_RETRIES = 3

T = TypeVar("T", bound=BaseModel)

_llm_cache = {}


def _get_llm(api_key: Optional[str] = None) -> ChatGroq:
    """ builds a ChatGroq client."""
    key = api_key or os.environ.get("GROQ_API_KEY")
    if not key:
        raise ValueError(
            "No Groq API key found. Set GROQ_API_KEY in your environment/.env, "
            "or pass one in from the caller (e.g. the Streamlit sidebar)."
        )
    if key not in _llm_cache:
        _llm_cache[key] = ChatGroq(
            model=MODEL_NAME,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            api_key=key,
        )
    return _llm_cache[key]


def call_llm(
    system_prompt: str,
    user_prompt: str,
    output_schema: Type[T],
    api_key: Optional[str] = None,
) -> Optional[T]:
    """
    Calls the LLM with structured output enforced via the given Pydantic
    schema. Retries on API errors or validation failures.

    Returns a validated instance of output_schema, or None if all
    retries fail (caller should handle gracefully, e.g. fall back to a
    default/error result).
    """
    llm = _get_llm(api_key)
    structured_llm = llm.with_structured_output(output_schema,method="json_schema")
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result = structured_llm.invoke(messages)
            return result  
        except Exception as e:
            last_error = e
            print(f"[attempt {attempt}] LLM call/parsing failed, retrying... ({e})")
            time.sleep(1.5 * attempt)  

    print(f"All {MAX_RETRIES} attempts failed. Last error: {last_error}")
    return None
