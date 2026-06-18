from io import BytesIO
import logging

import streamlit as st
from langchain_core.tools import tool
from PIL import Image
from qdrant_client.models import FieldCondition, Filter, MatchValue

from clients import (
    get_clip_model,
    get_qdrant,
)
from config import (
    COLLECTION_NAME,
    IMAGE_PAYLOAD,
    IMAGE_SCORE_THRESHOLD,
    MAX_RESULTS,
    TEXT_PAYLOAD,
    SCORE_THRESHOLD,
)

logger = logging.getLogger(__name__)

# ── Readiness ──────────────────────────────────────────────────────────────────

@st.cache_data(ttl=30)
def check_ready() -> bool:
    try:
        existing = {c.name for c in get_qdrant().get_collections().collections}
        return COLLECTION_NAME in existing
    except Exception:
        return False


# ── App search (main tabs) ─────────────────────────────────────────────────────


@st.cache_data(ttl=300)
def search_image_by_phrase(phrase: str):
    image_vec = get_clip_model().encode(phrase).tolist()

    image_hits = get_qdrant().query_points(
        collection_name=COLLECTION_NAME, query=image_vec,
        using="image", limit=MAX_RESULTS, with_payload=IMAGE_PAYLOAD,
        score_threshold=IMAGE_SCORE_THRESHOLD,
    ).points


    seen = {}
    for hit in image_hits:
        seen[hit.id] = (hit, "image")

    return [(hit, source) for hit, source in seen.values()]



# ── RAG context (explore page) ─────────────────────────────────────────────────

@st.cache_data(ttl=3600)
def fetch_pokemon_context(name: str) -> dict:
    results, _ = get_qdrant().scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=Filter(
            must=[FieldCondition(key="name", match=MatchValue(value=name))]
        ),
        limit=1,
        with_payload=True,
    )
    text_payload = results[0].payload if results else {}
    return {
        "text_payload": text_payload,
        "image_b64": text_payload.get("image_b64"),
        "artwork_url": text_payload.get("artwork_url"),
    }