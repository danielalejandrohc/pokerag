import streamlit as st
import os
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

from config import (
    CACHE_DISTANCE_THRESHOLD,
    CACHE_EMBED_MODEL,
    CACHE_TTL,
    CLIP_TEXT_MODEL,
    IMAGE_EMBED_MODEL,
    OLLAMA_HOST,
    OLLAMA_MODEL,
    QDRANT_HOST,
    QDRANT_PORT,
    REDIS_URL,
    REDIS_PASSWORD,
    REDIS_USERNAME,
    TEXT_EMBED_MODEL,
)

# Every function here is decorated with @st.cache_resource.
# That decorator creates the object once per Streamlit server process and
# reuses the same instance on every subsequent call — no reconnections,
# no reloading heavyweight model weights on every page interaction.


@st.cache_resource
def get_qdrant() -> QdrantClient:
    api_key = os.getenv("QDRANT_API_KEY")
    if api_key:
        return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, api_key=api_key)
    else:
        return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

@st.cache_resource
def get_clip_model() -> SentenceTransformer:
    # Shared model for both vision and text embeddings (CLIP).
    # laion/CLIP-ViT-H-14 produces 1024-dimensional vectors.
    return SentenceTransformer(IMAGE_EMBED_MODEL)
