import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.config import LLM_MODEL, ROOT

load_dotenv(ROOT / ".env")  # puts LLM_API_KEY into the environment

_client = None


def _get_client():
    global _client
    if _client is None:
        key = os.environ.get("LLM_API_KEY")
        if not key:
            raise RuntimeError("LLM_API_KEY is not set. Put it in .env or the environment.")
        _client = genai.Client(api_key=key)
    return _client


def generate(prompt):
    """Send a prompt to the LLM and return its text reply. Temperature 0 = same question, same answer."""
    response = _get_client().models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",  # ask for JSON only
        ),
    )
    return response.text