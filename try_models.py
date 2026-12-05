import os
import re

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.config import ROOT

load_dotenv(ROOT / ".env")
client = genai.Client(api_key=os.environ["LLM_API_KEY"])

CANDIDATES = [
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-3.5-flash",
]

for name in CANDIDATES:
    try:
        r = client.models.generate_content(
            model=name,
            contents='Reply with exactly this JSON: {"ok": true}',
            config=types.GenerateContentConfig(temperature=0,
                                               response_mime_type="application/json"),
        )
        print(f"OK     {name}: {r.text.strip()}")
    except Exception as e:
        msg = str(e)
        limit = re.search(r"limit: (\d+)", msg)
        print(f"FAILED {name}: {type(e).__name__} "
              f"{'(limit: ' + limit.group(1) + ')' if limit else ''} {msg[:100]}")