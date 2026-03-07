"""
Embedding-related utilities: LLM keyword extraction (sync + async).

Separated from utils.py to keep a clear boundary between
budget/input-parsing logic and LLM/embedding logic.
"""

from src.core.config import llm
from src.core.constants import KEYWORD_EXTRACTION_PROMPT


def build_embedding_text(product: dict) -> str:
    """Build the text string used for embedding a product."""
    return (
        f"{product['title']}. {product['description']}. "
        f"Suitable for: {product['audience']}. Best for: {product['relationship']}."
    )


def _parse_llm_keywords(response_text: str) -> list[str]:
    """Parse comma-separated LLM output into a list of max 3 keywords."""
    raw = response_text.strip().strip('"').strip("'")
    parts = [k.strip() for k in raw.split(",") if k.strip()]
    return parts[:3]


def extract_keywords_from_text(text: str) -> list[str]:
    """Sync wrapper — used by BackgroundTask and pre_process_node."""
    prompt = KEYWORD_EXTRACTION_PROMPT.format(text=text)
    response = llm.invoke(prompt)
    return _parse_llm_keywords(response.content)


async def extract_keywords_from_text_async(text: str) -> list[str]:
    """Async version — non-blocking, allows concurrent users on single CPU."""
    prompt = KEYWORD_EXTRACTION_PROMPT.format(text=text)
    response = await llm.ainvoke(prompt)
    return _parse_llm_keywords(response.content)