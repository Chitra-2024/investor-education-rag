import os

from dotenv import load_dotenv
from google import genai

from src.config import ROOT

load_dotenv(ROOT / ".env")
client = genai.Client(api_key=os.environ["LLM_API_KEY"])

for m in client.models.list():
    if "generateContent" in (getattr(m, "supported_actions", None) or []):
        print(m.name)