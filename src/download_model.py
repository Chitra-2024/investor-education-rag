"""Run at image build time so the embedding model is baked into the image."""
from sentence_transformers import SentenceTransformer

from src.config import EMBED_MODEL

SentenceTransformer(EMBED_MODEL)
print("model cached:", EMBED_MODEL)