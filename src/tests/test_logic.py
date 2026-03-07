"""
Comprehensive test suite for the Gift Agent's core logic.

Tests validate:
  - Semantic search accuracy (contextual keywords → correct product)
  - Gender filtering (strict gender items excluded/included correctly)
  - Budget filtering
  - Relationship filtering
  - Similarity threshold analysis
  - Decoy resistance (lexically similar but semantically different products)
  - Keyword extraction quality
  - Input parsing (relationship, gender, budget, hobbies)
  - Feedback handling
  - Background task execution

Embeddings for the 20-product mock catalog are computed ONCE per session
and cached to minimise OpenAI API usage.
"""

import sys
import os
import json
import math
import re
import hashlib
import pytest
from typing import Optional
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.core.config import embeddings_model
from src.services.embedding_util import build_embedding_text
from src.core.constants import (
    UNLIMITED_BUDGET,
    UNLIMITED_THRESHOLD,
    MIN_BUDGET_VALUE,
    MIN_HOBBIES_CHARS,
    MIN_HOBBIES_WORDS,
    MIN_FEEDBACK_CHARS,
    MAX_RELATIONSHIP_CHARS,
    MAX_GENDER_CHARS,
    MAX_HOBBIES_CHARS,
    RELATIONSHIP_MAP,
    GENDER_MAP,
    RELATIONSHIP_GENDER_INFERENCE,
)
from src.services.utils import (
    parse_user_input,
    handle_feedback,
    round_budget_up_10,
    resolve_new_budget,
    is_unlimited,
    format_budget_display,
    can_refine,
    _parse_relationship_with_gender,
)
from src.services.embedding_util import (
    extract_keywords_from_text,
    _parse_llm_keywords,
)
from src.services.agent import GiftAgentState, get_initial_state
from src.services.backgroundTask import BackgroundTask


# =============================================================================
# MOCK CATALOG — 20 diverse products with decoys
# =============================================================================

MOCK_CATALOG: list[dict] = [
    # --- UNISEX ITEMS (14) ---
    {
        "id": 1,
        "title": "Portable Espresso Maker",
        "description": "Compact hand-powered espresso machine for camping and travel. "
                       "Brews rich crema without electricity.",
        "price": 65.00,
        "category": "Kitchen",
        "audience": "unisex",
        "relationship": "any",
    },
    {
        "id": 2,
        "title": "Watercolor Paint Set",
        "description": "Professional 48-color watercolor palette with brushes and "
                       "mixing tray. Ideal for plein air painting.",
        "price": 42.00,
        "category": "Art",
        "audience": "unisex",
        "relationship": "any",
    },
    {
        "id": 3,
        "title": "Astronomy Telescope",
        "description": "70mm aperture refractor telescope with smartphone adapter. "
                       "Perfect for stargazing and lunar observation.",
        "price": 189.00,
        "category": "Science",
        "audience": "unisex",
        "relationship": "any",
    },
    {
        "id": 4,
        "title": "Indoor Herb Garden Kit",
        "description": "Hydroponic LED grow system for basil, mint, and cilantro. "
                       "Grow fresh herbs year-round on your countertop.",
        "price": 55.00,
        "category": "Home & Garden",
        "audience": "unisex",
        "relationship": "any",
    },
    {
        "id": 5,
        "title": "Noise-Cancelling Headphones",
        "description": "Over-ear wireless headphones with active noise cancellation "
                       "and 30-hour battery. Hi-Res audio certified.",
        "price": 250.00,
        "category": "Electronics",
        "audience": "unisex",
        "relationship": "any",
    },
    {
        "id": 6,
        "title": "Rock Climbing Chalk Bag",
        "description": "Drawstring chalk bag with zippered pocket and adjustable belt. "
                       "Essential bouldering accessory.",
        "price": 22.00,
        "category": "Sports",
        "audience": "unisex",
        "relationship": "any",
    },
    {
        "id": 7,
        "title": "Mechanical Keyboard",
        "description": "Tenkeyless mechanical keyboard with Cherry MX switches, "
                       "RGB backlighting, and hot-swappable keys for programmers.",
        "price": 120.00,
        "category": "Electronics",
        "audience": "unisex",
        "relationship": "any",
    },
    {
        # DECOY: "Java" sounds like programming but is actually coffee
        "id": 8,
        "title": "Java Island Coffee Beans",
        "description": "Single-origin dark roast beans from Java, Indonesia. "
                       "Earthy, full-bodied flavor with low acidity.",
        "price": 28.00,
        "category": "Food & Drink",
        "audience": "unisex",
        "relationship": "any",
    },
    {
        # DECOY: "Python" sounds like programming but is a leather item
        "id": 9,
        "title": "Python-Embossed Leather Wallet",
        "description": "Slim bifold wallet with exotic python-pattern embossing. "
                       "RFID blocking and six card slots.",
        "price": 45.00,
        "category": "Accessories",
        "audience": "unisex",
        "relationship": "any",
    },
    {
        # DECOY: "bass" could be music OR fishing
        "id": 10,
        "title": "Largemouth Bass Lure Set",
        "description": "12-piece realistic swimbaits and crankbaits for freshwater "
                       "bass fishing. Includes tackle box.",
        "price": 34.00,
        "category": "Sports",
        "audience": "unisex",
        "relationship": "any",
    },
    {
        "id": 11,
        "title": "Electric Bass Guitar Starter Pack",
        "description": "4-string electric bass guitar with practice amplifier, "
                       "cable, strap, and picks. Great for beginner musicians.",
        "price": 199.00,
        "category": "Music",
        "audience": "unisex",
        "relationship": "any",
    },
    {
        "id": 12,
        "title": "Sourdough Bread Baking Kit",
        "description": "Complete artisan bread kit with banneton proofing basket, "
                       "lame scorer, and active sourdough starter culture.",
        "price": 38.00,
        "category": "Kitchen",
        "audience": "unisex",
        "relationship": "any",
    },
    {
        "id": 13,
        "title": "Yoga Mat with Alignment Lines",
        "description": "Extra-thick 6mm non-slip yoga mat with body alignment markers. "
                       "Ideal for home practice of yoga and pilates.",
        "price": 35.00,
        "category": "Fitness",
        "audience": "unisex",
        "relationship": "any",
    },
    {
        # DECOY: "Apple" sounds like tech but is cooking
        "id": 14,
        "title": "Apple Cider Vinegar Press",
        "description": "Heavy-duty fruit press for making homemade apple cider and "
                       "fresh juice. Stainless steel construction.",
        "price": 85.00,
        "category": "Kitchen",
        "audience": "unisex",
        "relationship": "any",
    },
    # --- GENDER-SPECIFIC ITEMS (4) ---
    {
        "id": 15,
        "title": "Precision Beard Styling Trimmer",
        "description": "Professional beard trimmer with titanium blade, 20 length "
                       "settings, and detail attachment for mustache shaping.",
        "price": 60.00,
        "category": "Grooming",
        "audience": "man",
        "relationship": "any",
    },
    {
        "id": 16,
        "title": "Professional Makeup Brush Set",
        "description": "24-piece synthetic makeup brush collection with leather roll "
                       "case. Covers foundation, contouring, eyeshadow, and lips.",
        "price": 48.00,
        "category": "Beauty",
        "audience": "woman",
        "relationship": "any",
    },
    {
        "id": 17,
        "title": "Men's Chronograph Dive Watch",
        "description": "Stainless steel dive watch water-resistant to 200m with "
                       "luminous hands and rotating bezel. Classic masculine style.",
        "price": 175.00,
        "category": "Accessories",
        "audience": "man",
        "relationship": "couple",
    },
    {
        "id": 18,
        "title": "Rose Gold Charm Bracelet",
        "description": "Delicate rose gold bracelet with interchangeable charms. "
                       "Romantic gift for a special woman.",
        "price": 95.00,
        "category": "Jewelry",
        "audience": "woman",
        "relationship": "couple",
    },
    # --- RELATIONSHIP-SPECIFIC ITEMS (2) ---
    {
        "id": 19,
        "title": "World's Greatest Dad BBQ Apron",
        "description": "Heavy-duty canvas grilling apron with funny dad-themed print. "
                       "Multiple pockets for BBQ tools.",
        "price": 25.00,
        "category": "Kitchen",
        "audience": "man",
        "relationship": "parent",
    },
    {
        "id": 20,
        "title": "Best Mom Ever Spa Gift Basket",
        "description": "Luxury bath set with lavender soap, body lotion, bath bombs, "
                       "and scented candles. Pamper gift for mothers.",
        "price": 55.00,
        "category": "Beauty",
        "audience": "woman",
        "relationship": "parent",
    },
]


# =============================================================================
# EMBEDDING CACHE — compute once, reuse everywhere
# =============================================================================

CACHE_FILE = os.path.join(os.path.dirname(__file__), ".embedding_cache.json")


def _catalog_hash() -> str:
    """Deterministic hash of the catalog so cache invalidates on changes."""
    raw = json.dumps(MOCK_CATALOG, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _build_embedding_text(product: dict) -> str:
    """Mirror the text format used by ingest.py for consistency."""
    return build_embedding_text(product)


@pytest.fixture(scope="session")
def catalog_embeddings() -> dict[int, list[float]]:
    """
    Session-scoped fixture: embeds all 20 products ONCE.
    Results are persisted to a JSON cache file keyed by catalog hash
    so subsequent test runs cost zero API calls.
    """
    current_hash = _catalog_hash()

    # Try loading from cache
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r") as f:
                cached = json.load(f)
            if cached.get("hash") == current_hash:
                print(f"\n✅ Loaded embeddings from cache ({CACHE_FILE})")
                return {int(k): v for k, v in cached["vectors"].items()}
        except (json.JSONDecodeError, KeyError):
            pass

    # Compute embeddings — single batch API call
    print(f"\n🔄 Computing embeddings for {len(MOCK_CATALOG)} products (one-time)...")
    texts = [_build_embedding_text(p) for p in MOCK_CATALOG]
    vectors = embeddings_model.embed_documents(texts)

    result = {p["id"]: vec for p, vec in zip(MOCK_CATALOG, vectors)}

    # Persist cache
    cache_data = {
        "hash": current_hash,
        "vectors": {str(k): v for k, v in result.items()},
    }
    with open(CACHE_FILE, "w") as f:
        json.dump(cache_data, f)
    print(f"💾 Cached embeddings to {CACHE_FILE}")

    return result


# =============================================================================
# HELPER: In-memory vector search (mirrors database.search_gifts logic)
# =============================================================================

def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def mock_search(
    catalog_embeddings: dict[int, list[float]],
    query: str,
    max_price: Optional[float] = None,
    gender: Optional[str] = None,
    relationship: Optional[str] = None,
    limit: int = 5,
    exclude_ids: Optional[set[int]] = None,
) -> list[dict]:
    """
    In-memory replica of database.search_gifts using the cached embeddings.
    Applies the same filtering logic as the real DB query.
    """
    query_vec = embeddings_model.embed_query(query)
    exclude = exclude_ids or set()

    scored: list[tuple[dict, float]] = []
    for product in MOCK_CATALOG:
        pid = product["id"]
        if pid in exclude:
            continue

        # Budget filter
        if max_price and max_price > 0 and product["price"] > max_price:
            continue

        # Gender filter: specific OR unisex (skip if query gender is "unisex")
        if gender and gender != "unisex":
            if product["audience"] not in (gender, "unisex"):
                continue

        # Relationship filter: specific OR "any" (skip if query rel is "any")
        if relationship and relationship != "any":
            if product["relationship"] not in (relationship, "any"):
                continue

        sim = _cosine_similarity(query_vec, catalog_embeddings[pid])
        scored.append((product, sim))

    scored.sort(key=lambda x: x[1], reverse=True)

    return [
        {**p, "similarity": sim}
        for p, sim in scored[:limit]
    ]


def multi_query_search(
    catalog_embeddings: dict[int, list[float]],
    queries: list[str],
    max_price: Optional[float] = None,
    gender: Optional[str] = None,
    relationship: Optional[str] = None,
    limit: int = 3,
) -> list[dict]:
    """
    Mirrors the multi-query search in search_node: runs each sub_query,
    deduplicates by ID, sorts by similarity, returns top N.
    """
    all_results: list[dict] = []
    seen_ids: set[int] = set()

    for query in queries:
        results = mock_search(
            catalog_embeddings, query,
            max_price=max_price,
            gender=gender,
            relationship=relationship,
            limit=5,
        )
        for r in results:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                all_results.append(r)

    all_results.sort(key=lambda x: x["similarity"], reverse=True)
    return all_results[:limit]


# =============================================================================
# HELPER: Generate a base state at a specific step
# =============================================================================

def _make_state(**overrides) -> GiftAgentState:
    """Create a GiftAgentState with sensible defaults, overridden as needed."""
    base = get_initial_state()
    base.update(overrides)
    return base


def _make_refine_state(
    budget: float = 100.0,
    search_results: Optional[list[dict]] = None,
    refine_used: bool = False,
    hobbies_changed: bool = False,
) -> GiftAgentState:
    """Create a state ready for the refine step."""
    return _make_state(
        current_step="refine",
        relationship="friend",
        gender="unisex",
        hobbies_raw="enjoys outdoor activities and technology gadgets",
        budget=budget,
        search_results=search_results or [],
        awaiting_feedback=True,
        refine_used=refine_used,
        hobbies_changed=hobbies_changed,
        sub_queries=["outdoor gadgets", "tech accessories", "adventure gear"],
        messages=[
            {"role": "assistant", "content": "Here are your results!"},
        ],
    )


# =============================================================================
# TEST CLASS: Semantic Search Accuracy
# =============================================================================

class TestSemanticSearchAccuracy:
    """
    Validates that 3 contextual keywords (NOT from the product title/description)
    reliably retrieve the correct target product via semantic similarity.
    """

    def test_espresso_maker_via_contextual_keywords(self, catalog_embeddings):
        """
        Target: Portable Espresso Maker (id=1)
        Keywords avoid 'espresso', 'maker', 'camping', 'travel', 'brew'.
        Uses semantically related but distinct terms.
        """
        queries = ["morning caffeine ritual", "outdoor coffee preparation", "barista on the go"]
        results = multi_query_search(catalog_embeddings, queries)
        top_ids = [r["id"] for r in results]
        top_sim = results[0]["similarity"]

        print(f"\n[Espresso] Top results: {[(r['id'], r['title'], format(r['similarity'], '.4f')) for r in results]}")
        print(f"[Espresso] Top similarity: {top_sim:.4f}")

        assert 1 in top_ids, f"Espresso Maker (id=1) not in top results: {top_ids}"
        assert top_sim > 0.30, f"Top similarity {top_sim:.4f} too low"

    def test_telescope_via_contextual_keywords(self, catalog_embeddings):
        """
        Target: Astronomy Telescope (id=3)
        Keywords avoid 'telescope', 'astronomy', 'stargazing', 'lunar'.
        """
        queries = ["celestial observation hobby", "night sky exploration", "planetary viewing equipment"]
        results = multi_query_search(catalog_embeddings, queries)
        top_ids = [r["id"] for r in results]
        top_sim = results[0]["similarity"]

        print(f"\n[Telescope] Top results: {[(r['id'], r['title'], format(r['similarity'], '.4f')) for r in results]}")
        print(f"[Telescope] Top similarity: {top_sim:.4f}")

        assert 3 in top_ids, f"Telescope (id=3) not in top results: {top_ids}"

    def test_mechanical_keyboard_via_contextual_keywords(self, catalog_embeddings):
        """
        Target: Mechanical Keyboard (id=7)
        Keywords avoid 'keyboard', 'mechanical', 'switches', 'programmer'.
        """
        queries = ["software developer typing setup", "custom keycap enthusiast", "ergonomic coding peripheral"]
        results = multi_query_search(catalog_embeddings, queries)
        top_ids = [r["id"] for r in results]
        top_sim = results[0]["similarity"]

        print(f"\n[Keyboard] Top results: {[(r['id'], r['title'], format(r['similarity'], '.4f')) for r in results]}")
        print(f"[Keyboard] Top similarity: {top_sim:.4f}")

        assert 7 in top_ids, f"Mechanical Keyboard (id=7) not in top results: {top_ids}"

    def test_yoga_mat_via_contextual_keywords(self, catalog_embeddings):
        """
        Target: Yoga Mat with Alignment Lines (id=13)
        Keywords avoid 'yoga', 'mat', 'pilates', 'alignment'.
        """
        queries = ["meditation flexibility practice", "home stretching routine", "mindful body exercise"]
        results = multi_query_search(catalog_embeddings, queries)
        top_ids = [r["id"] for r in results]
        top_sim = results[0]["similarity"]

        print(f"\n[Yoga] Top results: {[(r['id'], r['title'], format(r['similarity'], '.4f')) for r in results]}")
        print(f"[Yoga] Top similarity: {top_sim:.4f}")

        assert 13 in top_ids, f"Yoga Mat (id=13) not in top results: {top_ids}"

    def test_sourdough_kit_via_contextual_keywords(self, catalog_embeddings):
        """
        Target: Sourdough Bread Baking Kit (id=12)
        Keywords avoid 'sourdough', 'bread', 'baking', 'proofing'.
        """
        queries = ["artisan dough fermentation", "homemade loaf crafting", "rustic pastry hobby"]
        results = multi_query_search(catalog_embeddings, queries)
        top_ids = [r["id"] for r in results]
        top_sim = results[0]["similarity"]

        print(f"\n[Sourdough] Top results: {[(r['id'], r['title'], format(r['similarity'], '.4f')) for r in results]}")
        print(f"[Sourdough] Top similarity: {top_sim:.4f}")

        assert 12 in top_ids, f"Sourdough Kit (id=12) not in top results: {top_ids}"

    def test_watercolor_set_via_contextual_keywords(self, catalog_embeddings):
        """
        Target: Watercolor Paint Set (id=2)
        Keywords avoid 'watercolor', 'paint', 'brush', 'palette'.
        """
        queries = ["outdoor landscape illustration", "fine art pigment mixing", "creative canvas medium"]
        results = multi_query_search(catalog_embeddings, queries)
        top_ids = [r["id"] for r in results]
        top_sim = results[0]["similarity"]

        print(f"\n[Watercolor] Top results: {[(r['id'], r['title'], format(r['similarity'], '.4f')) for r in results]}")
        print(f"[Watercolor] Top similarity: {top_sim:.4f}")

        assert 2 in top_ids, f"Watercolor Set (id=2) not in top results: {top_ids}"

    def test_bass_guitar_via_contextual_keywords(self, catalog_embeddings):
        """
        Target: Electric Bass Guitar Starter Pack (id=11)
        Keywords avoid 'bass', 'guitar', 'amplifier', 'musician'.
        """
        queries = ["rhythm section instrument beginner", "four string groove playing", "funk band equipment starter"]
        results = multi_query_search(catalog_embeddings, queries)
        top_ids = [r["id"] for r in results]
        top_sim = results[0]["similarity"]

        print(f"\n[Bass Guitar] Top results: {[(r['id'], r['title'], format(r['similarity'], '.4f')) for r in results]}")
        print(f"[Bass Guitar] Top similarity: {top_sim:.4f}")

        assert 11 in top_ids, f"Bass Guitar (id=11) not in top results: {top_ids}"

    def test_herb_garden_via_contextual_keywords(self, catalog_embeddings):
        """
        Target: Indoor Herb Garden Kit (id=4)
        Keywords avoid 'herb', 'garden', 'hydroponic', 'basil', 'mint'.
        """
        queries = ["kitchen windowsill greenery", "fresh seasoning cultivation", "countertop plant growing"]
        results = multi_query_search(catalog_embeddings, queries)
        top_ids = [r["id"] for r in results]
        top_sim = results[0]["similarity"]

        print(f"\n[Herb Garden] Top results: {[(r['id'], r['title'], format(r['similarity'], '.4f')) for r in results]}")
        print(f"[Herb Garden] Top similarity: {top_sim:.4f}")

        assert 4 in top_ids, f"Herb Garden (id=4) not in top results: {top_ids}"


# =============================================================================
# TEST CLASS: Decoy Resistance
# =============================================================================

class TestDecoyResistance:
    """
    Validates that the semantic search correctly distinguishes between
    lexically similar but semantically different products.
    """

    def test_java_programming_does_not_match_java_coffee(self, catalog_embeddings):
        """
        Query targets a programming context — Java coffee beans (id=8)
        should NOT be the top result. Mechanical Keyboard (id=7) is more relevant.
        """
        queries = ["software development tools", "coding workflow essentials", "IDE productivity setup"]
        results = multi_query_search(catalog_embeddings, queries)
        top_result = results[0]

        print(f"\n[Java Decoy] Top results: {[(r['id'], r['title'], format(r['similarity'], '.4f')) for r in results]}")

        # Java coffee should not be #1 for programming queries
        assert top_result["id"] != 8, (
            f"Java Coffee (id=8) incorrectly ranked #1 for programming queries"
        )

    def test_python_programming_does_not_match_python_wallet(self, catalog_embeddings):
        """
        Query targets programming — Python wallet (id=9) should not be top.
        """
        queries = ["scripting language workflow", "backend engineering accessories", "developer workspace upgrade"]
        results = multi_query_search(catalog_embeddings, queries)

        print(f"\n[Python Decoy] Top results: {[(r['id'], r['title'], format(r['similarity'], '.4f')) for r in results]}")

        # Python wallet should not be #1
        assert results[0]["id"] != 9, (
            "Python Wallet (id=9) incorrectly ranked #1 for programming queries"
        )

    def test_bass_fishing_vs_bass_music_disambiguation(self, catalog_embeddings):
        """
        Fishing queries should rank Bass Lure Set (id=10) above
        Electric Bass Guitar (id=11).
        """
        queries = ["freshwater angling tackle", "lake fishing equipment", "catch and release sport"]
        results = multi_query_search(catalog_embeddings, queries)
        top_ids = [r["id"] for r in results]

        print(f"\n[Bass Decoy] Top results: {[(r['id'], r['title'], format(r['similarity'], '.4f')) for r in results]}")

        assert 10 in top_ids, f"Bass Lure Set (id=10) not in fishing results: {top_ids}"
        if 11 in top_ids:
            idx_lure = top_ids.index(10)
            idx_guitar = top_ids.index(11)
            assert idx_lure < idx_guitar, (
                f"Bass Guitar (id=11) ranked above Bass Lure (id=10) for fishing query"
            )

    def test_apple_tech_does_not_match_apple_cider_press(self, catalog_embeddings):
        """
        Queries about tech/gadgets should NOT rank Apple Cider Press (id=14) first.
        """
        queries = ["smartphone accessories upgrade", "tablet productivity tools", "wireless tech gadgets"]
        results = multi_query_search(catalog_embeddings, queries)

        print(f"\n[Apple Decoy] Top results: {[(r['id'], r['title'], format(r['similarity'], '.4f')) for r in results]}")

        assert results[0]["id"] != 14, (
            "Apple Cider Press (id=14) incorrectly ranked #1 for tech queries"
        )


# =============================================================================
# TEST CLASS: Gender Filtering
# =============================================================================

class TestGenderFiltering:
    """Validates that gender-specific products are correctly filtered."""

    def test_woman_filter_excludes_man_only_products(self, catalog_embeddings):
        """Searching for woman should exclude man-only items like beard trimmer."""
        queries = ["personal grooming essentials", "beauty care routine", "self-care products"]
        results = multi_query_search(
            catalog_embeddings, queries, gender="woman"
        )
        result_ids = [r["id"] for r in results]

        print(f"\n[Gender:Woman] Results: {[(r['id'], r['title'], r['audience']) for r in results]}")

        # Beard Trimmer (id=15, audience=man) must not appear
        assert 15 not in result_ids, "Beard Trimmer (man-only) appeared in woman search"
        # Dive Watch (id=17, audience=man) must not appear
        assert 17 not in result_ids, "Dive Watch (man-only) appeared in woman search"
        # Dad Apron (id=19, audience=man) must not appear
        assert 19 not in result_ids, "Dad Apron (man-only) appeared in woman search"

    def test_man_filter_excludes_woman_only_products(self, catalog_embeddings):
        """Searching for man should exclude woman-only items like makeup brushes."""
        queries = ["personal grooming essentials", "style upgrade accessories", "daily care products"]
        results = multi_query_search(
            catalog_embeddings, queries, gender="man"
        )
        result_ids = [r["id"] for r in results]

        print(f"\n[Gender:Man] Results: {[(r['id'], r['title'], r['audience']) for r in results]}")

        # Makeup Brush Set (id=16, audience=woman) must not appear
        assert 16 not in result_ids, "Makeup Brushes (woman-only) appeared in man search"
        # Charm Bracelet (id=18, audience=woman) must not appear
        assert 18 not in result_ids, "Charm Bracelet (woman-only) appeared in man search"
        # Mom Spa Basket (id=20, audience=woman) must not appear
        assert 20 not in result_ids, "Mom Spa Basket (woman-only) appeared in man search"

    def test_unisex_filter_returns_all_genders(self, catalog_embeddings):
        """Searching with unisex gender should include ALL products."""
        queries = ["personal grooming essentials", "beauty care routine", "daily accessories"]
        results = multi_query_search(
            catalog_embeddings, queries, gender="unisex", limit=5
        )
        audiences = {r["audience"] for r in results}

        print(f"\n[Gender:Unisex] Audiences in results: {audiences}")
        print(f"[Gender:Unisex] Results: {[(r['id'], r['title'], r['audience']) for r in results]}")

        # Should potentially include any audience since unisex means no filter
        # The key point: no products are excluded by gender
        assert len(results) > 0, "Unisex search returned no results"

    def test_gendered_search_includes_unisex_products(self, catalog_embeddings):
        """Man/Woman searches should still include unisex products."""
        queries = ["noise isolation listening device", "wireless audio equipment", "premium sound quality"]
        results_man = multi_query_search(
            catalog_embeddings, queries, gender="man"
        )
        results_woman = multi_query_search(
            catalog_embeddings, queries, gender="woman"
        )

        # Headphones (id=5, unisex) should appear in both
        man_ids = [r["id"] for r in results_man]
        woman_ids = [r["id"] for r in results_woman]

        print(f"\n[Gender:Both] Man results: {man_ids}, Woman results: {woman_ids}")

        assert 5 in man_ids, "Headphones (unisex) missing from man search"
        assert 5 in woman_ids, "Headphones (unisex) missing from woman search"


# =============================================================================
# TEST CLASS: Budget Filtering
# =============================================================================

class TestBudgetFiltering:
    """Validates budget/price filtering logic."""

    def test_budget_excludes_expensive_items(self, catalog_embeddings):
        """Products above budget should never appear."""
        queries = ["premium audio experience", "wireless listening device", "sound quality upgrade"]
        # Headphones cost $250 — budget of $100 should exclude them
        results = multi_query_search(
            catalog_embeddings, queries, max_price=100.0
        )
        result_ids = [r["id"] for r in results]

        print(f"\n[Budget:$100] Results: {[(r['id'], r['title'], r['price']) for r in results]}")

        assert 5 not in result_ids, (
            f"Headphones ($250) appeared in $100 budget search"
        )
        for r in results:
            assert r["price"] <= 100.0, f"{r['title']} (${r['price']}) exceeds $100 budget"

    def test_budget_includes_cheaper_items(self, catalog_embeddings):
        """Products within budget should appear."""
        queries = ["fun party entertainment", "group social activity", "card game night"]
        results = multi_query_search(
            catalog_embeddings, queries, max_price=50.0
        )

        print(f"\n[Budget:$50] Results: {[(r['id'], r['title'], r['price']) for r in results]}")

        for r in results:
            assert r["price"] <= 50.0, f"{r['title']} (${r['price']}) exceeds $50 budget"

    def test_unlimited_budget_includes_all(self, catalog_embeddings):
        """No budget filter should include all price ranges."""
        queries = ["premium audio experience", "wireless listening device", "sound quality upgrade"]
        results = multi_query_search(
            catalog_embeddings, queries, max_price=None
        )
        result_ids = [r["id"] for r in results]

        print(f"\n[Budget:None] Results: {[(r['id'], r['title'], r['price']) for r in results]}")

        # Expensive items should now be included
        assert 5 in result_ids, "Headphones ($250) missing from unlimited budget search"


# =============================================================================
# TEST CLASS: Relationship Filtering
# =============================================================================

class TestRelationshipFiltering:
    """Validates relationship-category filtering."""

    def test_parent_relationship_includes_parent_and_any(self, catalog_embeddings):
        """Parent relationship should return parent-specific AND 'any' items."""
        queries = ["grilling cookout accessories", "outdoor cooking gift", "barbecue enthusiast"]
        results = multi_query_search(
            catalog_embeddings, queries, relationship="parent", gender="man"
        )

        print(f"\n[Rel:Parent] Results: {[(r['id'], r['title'], r['relationship']) for r in results]}")

        relationships = {r["relationship"] for r in results}
        # Should only contain "parent" and/or "any"
        for rel in relationships:
            assert rel in ("parent", "any"), f"Unexpected relationship '{rel}' in parent search"

    def test_couple_relationship_excludes_parent_specific(self, catalog_embeddings):
        """Couple relationship should NOT return parent-specific items."""
        queries = ["romantic anniversary present", "love celebration surprise", "partner appreciation"]
        results = multi_query_search(
            catalog_embeddings, queries, relationship="couple"
        )
        result_ids = [r["id"] for r in results]

        print(f"\n[Rel:Couple] Results: {[(r['id'], r['title'], r['relationship']) for r in results]}")

        # Dad Apron (relationship=parent) should not appear
        assert 19 not in result_ids, "Dad Apron (parent) appeared in couple search"
        # Mom Spa (relationship=parent) should not appear
        assert 20 not in result_ids, "Mom Spa Basket (parent) appeared in couple search"

    def test_any_relationship_returns_all(self, catalog_embeddings):
        """'any' relationship should include ALL products (no filtering)."""
        queries = ["personal grooming kit", "daily care essentials", "beauty accessories"]
        results = multi_query_search(
            catalog_embeddings, queries, relationship="any"
        )

        print(f"\n[Rel:Any] Results: {[(r['id'], r['title'], r['relationship']) for r in results]}")

        # No products excluded by relationship
        assert len(results) > 0, "No results for 'any' relationship"


# =============================================================================
# TEST CLASS: Similarity Threshold Analysis
# =============================================================================

class TestSimilarityThreshold:
    """
    Analyzes similarity scores to help deduce the minimum threshold
    for a confident 'good match'. Logs scores for manual analysis.
    """

    def test_relevant_vs_irrelevant_score_gap(self, catalog_embeddings):
        """
        Measure how much higher the relevant result scores vs irrelevant ones.
        A clear gap indicates the threshold boundary.
        """
        # Highly specific query targeting Telescope (id=3)
        queries = ["celestial observation hobby", "night sky exploration", "planetary viewing equipment"]
        results = mock_search(
            catalog_embeddings, queries[0], limit=20
        )

        target_sim = None
        other_sims = []
        for r in results:
            if r["id"] == 3:
                target_sim = r["similarity"]
            else:
                other_sims.append((r["id"], r["title"], r["similarity"]))

        print(f"\n{'='*70}")
        print(f"THRESHOLD ANALYSIS: Telescope query")
        print(f"{'='*70}")
        print(f"Target (Telescope, id=3) similarity: {target_sim:.4f}")
        print(f"\nOther products ranked by similarity:")
        for pid, title, sim in sorted(other_sims, key=lambda x: x[2], reverse=True)[:10]:
            gap = target_sim - sim if target_sim else 0
            marker = "  ⚠️ CLOSE" if gap < 0.05 else ""
            print(f"  {pid:3d} | {sim:.4f} | gap={gap:+.4f} | {title}{marker}")

        assert target_sim is not None, "Telescope not found in results"
        # The target should score notably higher than the median
        median_sim = sorted([s for _, _, s in other_sims])[len(other_sims) // 2]
        print(f"\nMedian other similarity: {median_sim:.4f}")
        print(f"Target-to-median gap: {target_sim - median_sim:.4f}")

    def test_multi_product_threshold_report(self, catalog_embeddings):
        """
        Run several targeted queries and report all scores.
        This produces a comprehensive threshold reference table.
        """
        test_cases = [
            ("morning caffeine ritual",                1,  "Espresso Maker"),
            ("celestial observation hobby",            3,  "Telescope"),
            ("software developer typing setup",        7,  "Keyboard"),
            ("meditation flexibility practice",        13, "Yoga Mat"),
            ("artisan dough fermentation",             12, "Sourdough Kit"),
            ("outdoor landscape illustration",         2,  "Watercolor Set"),
            ("freshwater angling tackle",              10, "Bass Lure"),
            ("rhythm section instrument beginner",     11, "Bass Guitar"),
            ("kitchen windowsill greenery",            4,  "Herb Garden"),
            ("facial hair shaping tool",               15, "Beard Trimmer"),
        ]

        print(f"\n{'='*70}")
        print(f"COMPREHENSIVE THRESHOLD REPORT")
        print(f"{'='*70}")
        print(f"{'Query':<42} | {'Target':<16} | {'Sim':>6} | {'Rank':>4} | {'#1 Sim':>6}")
        print(f"{'-'*42}-+-{'-'*16}-+-{'-'*6}-+-{'-'*4}-+-{'-'*6}")

        target_scores = []
        non_target_scores = []

        for query, target_id, target_name in test_cases:
            results = mock_search(catalog_embeddings, query, limit=20)

            target_sim = None
            target_rank = None
            for rank, r in enumerate(results, 1):
                if r["id"] == target_id:
                    target_sim = r["similarity"]
                    target_rank = rank
                    break

            top_sim = results[0]["similarity"] if results else 0

            if target_sim is not None:
                target_scores.append(target_sim)
                for r in results:
                    if r["id"] != target_id:
                        non_target_scores.append(r["similarity"])

            status = "✅" if target_rank and target_rank <= 3 else "⚠️"
            sim_str = f"{target_sim:.4f}" if target_sim else "N/A"
            rank_str = str(target_rank) if target_rank else "N/A"

            print(f"{status} {query:<40} | {target_name:<16} | {sim_str:>6} | {rank_str:>4} | {top_sim:.4f}")

        # Statistical summary
        if target_scores and non_target_scores:
            avg_target = sum(target_scores) / len(target_scores)
            avg_non_target = sum(non_target_scores) / len(non_target_scores)
            min_target = min(target_scores)
            max_non_target = max(non_target_scores)

            # Suggested threshold: midpoint between lowest target and highest non-target
            # that appeared in the same queries
            suggested_threshold = (min_target + avg_non_target) / 2

            print(f"\n{'='*70}")
            print(f"SUMMARY STATISTICS")
            print(f"{'='*70}")
            print(f"Average TARGET similarity:     {avg_target:.4f}")
            print(f"Average NON-TARGET similarity: {avg_non_target:.4f}")
            print(f"Minimum TARGET similarity:     {min_target:.4f}")
            print(f"Maximum NON-TARGET similarity: {max_non_target:.4f}")
            print(f"")
            print(f"📊 Suggested minimum threshold: {suggested_threshold:.4f}")
            print(f"   (midpoint of min target [{min_target:.4f}] "
                  f"and avg non-target [{avg_non_target:.4f}])")
            print(f"{'='*70}")

            # Assert a meaningful gap exists
            assert avg_target > avg_non_target, (
                f"Average target similarity ({avg_target:.4f}) should exceed "
                f"average non-target ({avg_non_target:.4f})"
            )


# =============================================================================
# TEST CLASS: Budget Utility Functions
# =============================================================================

class TestBudgetUtils:
    """Tests for budget helper functions in utils.py."""

    @pytest.mark.parametrize("value,expected", [
        (75, 80),
        (74, 80),
        (70, 70),
        (150, 150),
        (225, 230),
        (145, 150),
        (1, 10),
        (11, 20),
        (99, 100),
        (100, 100),
        (155, 160),
    ])
    def test_round_budget_up_10(self, value, expected):
        assert round_budget_up_10(value) == expected

    def test_resolve_new_budget_normal(self):
        val, display = resolve_new_budget(200)
        assert val == 200.0
        assert display == "$200"

    def test_resolve_new_budget_at_threshold(self):
        val, display = resolve_new_budget(UNLIMITED_THRESHOLD)
        assert val == float(UNLIMITED_BUDGET)
        assert display == "unlimited"

    def test_resolve_new_budget_above_threshold(self):
        val, display = resolve_new_budget(15000)
        assert val == float(UNLIMITED_BUDGET)
        assert display == "unlimited"

    def test_is_unlimited_true(self):
        assert is_unlimited(UNLIMITED_BUDGET) is True
        assert is_unlimited(float(UNLIMITED_BUDGET)) is True

    def test_is_unlimited_false(self):
        assert is_unlimited(100) is False
        assert is_unlimited(0) is False
        assert is_unlimited(None) is False

    def test_format_budget_display_unlimited(self):
        assert format_budget_display(UNLIMITED_BUDGET) == "Unlimited"

    def test_format_budget_display_normal(self):
        assert format_budget_display(100.0) == "$100"
        assert format_budget_display(49.99) == "$50"


# =============================================================================
# TEST CLASS: Can Refine Logic
# =============================================================================

class TestCanRefine:
    """Tests for the can_refine() guard function."""

    def test_can_refine_happy_path(self):
        state = _make_refine_state(refine_used=False)
        assert can_refine(state) is True

    def test_cannot_refine_already_used(self):
        state = _make_refine_state(refine_used=True)
        assert can_refine(state) is False

    def test_cannot_refine_wrong_step(self):
        state = _make_state(
            current_step="ask_hobbies",
            awaiting_feedback=True,
            refine_used=False,
        )
        assert can_refine(state) is False

    def test_cannot_refine_not_awaiting(self):
        state = _make_state(
            current_step="refine",
            awaiting_feedback=False,
            refine_used=False,
        )
        assert can_refine(state) is False


# =============================================================================
# TEST CLASS: Relationship & Gender Parsing
# =============================================================================

class TestRelationshipParsing:
    """Tests for _parse_relationship_with_gender()."""

    def test_father_infers_man(self):
        rel, gender = _parse_relationship_with_gender("my father")
        assert rel == "parent"
        assert gender == "man"

    def test_mother_infers_woman(self):
        rel, gender = _parse_relationship_with_gender("mother")
        assert rel == "parent"
        assert gender == "woman"

    def test_girlfriend_infers_woman(self):
        rel, gender = _parse_relationship_with_gender("my girlfriend")
        assert rel == "couple"
        assert gender == "woman"

    def test_boyfriend_infers_man(self):
        rel, gender = _parse_relationship_with_gender("boyfriend")
        assert rel == "couple"
        assert gender == "man"

    def test_partner_is_unisex(self):
        rel, gender = _parse_relationship_with_gender("partner")
        assert rel == "couple"
        assert gender == "unisex"

    def test_friend_is_unisex(self):
        rel, gender = _parse_relationship_with_gender("friend")
        assert rel == "friend"
        assert gender == "unisex"

    def test_brother_in_law_multi_word(self):
        rel, gender = _parse_relationship_with_gender("brother-in-law")
        assert rel == "family"
        assert gender == "man"

    def test_mother_in_law_multi_word(self):
        rel, gender = _parse_relationship_with_gender("my mother-in-law")
        assert rel == "family"
        assert gender == "woman"

    def test_unknown_input_defaults(self):
        rel, gender = _parse_relationship_with_gender("xyzzy")
        assert rel == "any"
        assert gender == "unisex"

    def test_case_insensitive(self):
        rel, gender = _parse_relationship_with_gender("My GRANDMOTHER")
        assert rel == "family"
        assert gender == "woman"


# =============================================================================
# TEST CLASS: Gender Input Parsing (word-boundary fix)
# =============================================================================

class TestGenderInputParsing:
    """
    Tests for gender parsing in parse_user_input.
    Specifically validates the word-boundary fix: 'woman' should not match 'man'.
    """

    def _parse_gender(self, text: str) -> str:
        state = _make_state(
            current_step="ask_gender",
            relationship="couple",
            messages=[],
        )
        result = parse_user_input(state, text)
        return result["gender"]

    def test_woman_parses_correctly(self):
        assert self._parse_gender("woman") == "woman"

    def test_man_parses_correctly(self):
        assert self._parse_gender("man") == "man"

    def test_woman_not_matched_as_man(self):
        """Critical: 'woman' contains 'man' but should match 'woman'."""
        result = self._parse_gender("woman")
        assert result == "woman", f"'woman' incorrectly parsed as '{result}'"

    def test_female_parses_as_woman(self):
        assert self._parse_gender("female") == "woman"

    def test_male_parses_as_man(self):
        assert self._parse_gender("male") == "man"

    def test_girl_parses_as_woman(self):
        assert self._parse_gender("girl") == "woman"

    def test_guy_parses_as_man(self):
        assert self._parse_gender("guy") == "man"

    def test_unknown_defaults_to_unisex(self):
        assert self._parse_gender("robot") == "unisex"

    def test_he_parses_as_man(self):
        assert self._parse_gender("he") == "man"

    def test_she_parses_as_woman(self):
        assert self._parse_gender("she") == "woman"


# =============================================================================
# TEST CLASS: Budget Input Parsing
# =============================================================================

class TestBudgetInputParsing:
    """Tests for budget parsing in parse_user_input."""

    def _parse_budget(self, text: str) -> GiftAgentState:
        state = _make_state(
            current_step="ask_budget",
            relationship="friend",
            gender="unisex",
            hobbies_raw="enjoys outdoor hiking and photography",
            messages=[],
        )
        return parse_user_input(state, text)

    def test_numeric_budget(self):
        result = self._parse_budget("200")
        assert result["budget"] == 200.0
        assert result["current_step"] in ("search", "pre_process")

    def test_budget_with_dollar_sign(self):
        result = self._parse_budget("$150")
        assert result["budget"] == 150.0

    def test_unlimited_keyword_no(self):
        result = self._parse_budget("no")
        assert result["budget"] == float(UNLIMITED_BUDGET)

    def test_unlimited_keyword_unlimited(self):
        result = self._parse_budget("unlimited")
        assert result["budget"] == float(UNLIMITED_BUDGET)

    def test_unlimited_keyword_no_limit(self):
        result = self._parse_budget("no limit")
        assert result["budget"] == float(UNLIMITED_BUDGET)

    def test_budget_too_low(self):
        result = self._parse_budget("2")
        # Should return error message, not set budget
        assert result["budget"] is None
        assert result["current_step"] == "ask_budget"
        last_msg = result["messages"][-1]
        assert "minimum" in last_msg["content"].lower()

    def test_budget_non_numeric(self):
        result = self._parse_budget("lots of money")
        assert result["budget"] is None
        assert result["current_step"] == "ask_budget"

    def test_budget_at_threshold_becomes_unlimited(self):
        result = self._parse_budget(str(UNLIMITED_THRESHOLD))
        assert result["budget"] == float(UNLIMITED_BUDGET)


# =============================================================================
# TEST CLASS: Hobbies Input Parsing
# =============================================================================

class TestHobbiesInputParsing:
    """Tests for hobbies parsing in parse_user_input."""

    def _parse_hobbies(self, text: str) -> GiftAgentState:
        state = _make_state(
            current_step="ask_hobbies",
            relationship="friend",
            gender="unisex",
            messages=[],
        )
        return parse_user_input(state, text)

    def test_valid_hobbies_accepted(self):
        hobbies = "loves hiking in the mountains and photography of wildlife and nature"
        result = self._parse_hobbies(hobbies)
        assert result["hobbies_raw"] == hobbies
        assert result["current_step"] == "ask_budget"

    def test_empty_hobbies_rejected(self):
        result = self._parse_hobbies("")
        assert result["hobbies_raw"] is None
        assert result["current_step"] == "ask_hobbies"

    def test_too_short_hobbies_rejected(self):
        result = self._parse_hobbies("hi")
        assert result["hobbies_raw"] is None
        assert result["current_step"] == "ask_hobbies"

    def test_too_few_words_rejected(self):
        # Meets char count but not word count
        short = "a" * MIN_HOBBIES_CHARS  # long enough in chars but 1 word
        result = self._parse_hobbies(short)
        assert result["hobbies_raw"] is None
        assert result["current_step"] == "ask_hobbies"

    def test_hobbies_truncated_at_max(self):
        long_text = "hiking " * 200  # far exceeds MAX_HOBBIES_CHARS
        result = self._parse_hobbies(long_text)
        if result["hobbies_raw"]:
            assert len(result["hobbies_raw"]) <= MAX_HOBBIES_CHARS


# =============================================================================
# TEST CLASS: Feedback Handling
# =============================================================================

class TestFeedbackHandling:
    """Tests for handle_feedback() logic."""

    def test_budget_increase_keyword(self):
        state = _make_refine_state(budget=100.0)
        result = handle_feedback(state, "more budget")
        assert result["budget"] > 100.0
        assert result["current_step"] == "search"

    def test_budget_increase_when_unlimited(self):
        state = _make_refine_state(budget=float(UNLIMITED_BUDGET))
        result = handle_feedback(state, "more budget")
        # Should respond that budget is already unlimited
        last_msg = result["messages"][-1]
        assert "unlimited" in last_msg["content"].lower()

    def test_add_hobbies_first_time(self):
        state = _make_refine_state(hobbies_changed=False)
        result = handle_feedback(state, "add hobbies")
        assert result["current_step"] == "ask_hobbies"
        assert result["hobbies_changed"] is True

    def test_add_hobbies_second_time_blocked(self):
        state = _make_refine_state(hobbies_changed=True)
        result = handle_feedback(state, "add hobbies")
        # Should NOT go to ask_hobbies
        assert result["current_step"] != "ask_hobbies"
        last_msg = result["messages"][-1]
        assert "already" in last_msg["content"].lower()

    def test_refine_used_blocks_text_feedback(self):
        state = _make_refine_state(refine_used=True)
        result = handle_feedback(state, "I want something more colorful and artistic for display")
        assert result["current_step"] == "done"

    def test_refine_used_does_not_block_budget_increase(self):
        """Budget increase should work even when refine_used is True."""
        state = _make_refine_state(budget=100.0, refine_used=True)
        result = handle_feedback(state, "more budget")
        assert result["budget"] > 100.0
        assert result["current_step"] == "search"

    def test_refine_used_does_not_block_add_hobbies(self):
        """Add hobbies should work even when refine_used is True."""
        state = _make_refine_state(refine_used=True, hobbies_changed=False)
        result = handle_feedback(state, "add hobbies")
        assert result["current_step"] == "ask_hobbies"
        assert result["hobbies_changed"] is True

    def test_short_feedback_rejected(self):
        state = _make_refine_state()
        result = handle_feedback(state, "ok")
        # Should ask for more detail
        last_msg = result["messages"][-1]
        assert "more detail" in last_msg["content"].lower() or "more" in last_msg["content"].lower()

    def test_product_selection_by_number(self):
        mock_results = [
            {
                "id": 1, "title": "Portable Espresso Maker",
                "description": "Compact espresso machine for travel.",
                "price": 65.0, "similarity": 0.85,
            },
            {
                "id": 2, "title": "Watercolor Paint Set",
                "description": "Professional watercolor palette.",
                "price": 42.0, "similarity": 0.72,
            },
        ]
        state = _make_refine_state(search_results=mock_results)

        with patch("src.services.utils.extract_keywords_from_text") as mock_extract:
            mock_extract.return_value = ["travel coffee", "portable brew", "camping espresso"]
            result = handle_feedback(state, "1")

        assert result["current_step"] == "refine"
        assert len(result["sub_queries"]) > 0

    def test_budget_increase_progression(self):
        """Test that repeated budget increases follow the 1.5x + round algorithm."""
        state = _make_refine_state(budget=100.0)

        result1 = handle_feedback(state, "more budget")
        budget1 = result1["budget"]
        expected1 = round_budget_up_10(100.0 * 1.5)  # 150
        assert budget1 == float(expected1), f"First increase: {budget1} != {expected1}"

        state2 = _make_refine_state(budget=budget1)
        result2 = handle_feedback(state2, "more budget")
        budget2 = result2["budget"]
        expected2 = round_budget_up_10(budget1 * 1.5)  # 230
        assert budget2 == float(expected2), f"Second increase: {budget2} != {expected2}"

    def test_budget_increase_eventually_becomes_unlimited(self):
        """Repeatedly increasing budget should eventually hit unlimited."""
        budget = 100.0
        for _ in range(50):  # Safety limit
            if is_unlimited(budget):
                break
            state = _make_refine_state(budget=budget)
            result = handle_feedback(state, "more budget")
            budget = result["budget"]

        assert is_unlimited(budget), f"Budget never reached unlimited: {budget}"


# =============================================================================
# TEST CLASS: Keyword Extraction (LLM)
# =============================================================================

class TestKeywordExtraction:
    """Tests for extract_keywords_from_text() — uses real LLM calls (minimal)."""

    def test_returns_list_of_strings(self):
        result = extract_keywords_from_text(
            "loves Italian cooking and vintage sci-fi films"
        )
        assert isinstance(result, list)
        assert all(isinstance(k, str) for k in result)
        assert len(result) <= 3

    def test_returns_exactly_3_keywords(self):
        result = extract_keywords_from_text(
            "enjoys hiking in the mountains, photographing wildlife, "
            "and reading historical fiction novels"
        )
        assert len(result) == 3, f"Expected 3 keywords, got {len(result)}: {result}"

    def test_parse_llm_keywords_comma_separated(self):
        assert _parse_llm_keywords("Italian cuisine, vintage sci-fi, pasta making") == [
            "Italian cuisine", "vintage sci-fi", "pasta making"
        ]

    def test_parse_llm_keywords_extra_whitespace(self):
        assert _parse_llm_keywords("  a , b , c ") == ["a", "b", "c"]

    def test_parse_llm_keywords_truncates_to_3(self):
        result = _parse_llm_keywords("a, b, c, d, e")
        assert len(result) == 3

    def test_parse_llm_keywords_empty_string(self):
        assert _parse_llm_keywords("") == []


# =============================================================================
# TEST CLASS: Background Task
# =============================================================================

class TestBackgroundTask:
    """Tests for BackgroundTask thread wrapper."""

    def test_basic_task_completes(self):
        task = BackgroundTask().start(lambda: 42)
        result = task.wait(timeout=5.0)
        assert result == 42
        assert task.is_done

    def test_task_with_arguments(self):
        task = BackgroundTask().start(lambda x, y: x + y, 3, 7)
        assert task.wait(timeout=5.0) == 10

    def test_task_error_propagates(self):
        def failing():
            raise ValueError("test error")

        task = BackgroundTask().start(failing)
        with pytest.raises(ValueError, match="test error"):
            task.wait(timeout=5.0)

    def test_result_before_done_raises(self):
        import time

        task = BackgroundTask().start(lambda: time.sleep(10))
        # Don't wait — accessing result immediately should raise
        with pytest.raises(RuntimeError, match="not yet completed"):
            _ = task.result

    def test_is_done_before_completion(self):
        import time

        task = BackgroundTask().start(lambda: time.sleep(5))
        assert not task.is_done  # Should not be done yet


# =============================================================================
# TEST CLASS: Combined Filter Scenarios
# =============================================================================

class TestCombinedFilters:
    """
    Tests that combine multiple filters (gender + budget + relationship)
    to ensure they work together correctly.
    """

    def test_man_parent_low_budget(self, catalog_embeddings):
        """
        Searching for a man + parent + $30 budget should find the Dad Mug-like items.
        Dad BBQ Apron (id=19, $25, man, parent) should be a candidate.
        """
        queries = ["fatherhood celebration gift", "dad appreciation present", "paternal love token"]
        results = multi_query_search(
            catalog_embeddings, queries,
            max_price=30.0, gender="man", relationship="parent",
        )

        print(f"\n[Combined: man+parent+$30] Results: "
              f"{[(r['id'], r['title'], r['price'], r['audience'], r['relationship']) for r in results]}")

        for r in results:
            assert r["price"] <= 30.0, f"{r['title']} exceeds $30"
            assert r["audience"] in ("man", "unisex"), f"{r['title']} wrong gender: {r['audience']}"
            assert r["relationship"] in ("parent", "any"), f"{r['title']} wrong rel: {r['relationship']}"

    def test_woman_couple_medium_budget(self, catalog_embeddings):
        """
        Woman + couple + $100 budget should find romantic woman-targeted items.
        Rose Gold Charm Bracelet (id=18, $95, woman, couple) is the ideal match.
        """
        queries = ["romantic jewelry gift", "love token accessory", "sentimental keepsake"]
        results = multi_query_search(
            catalog_embeddings, queries,
            max_price=100.0, gender="woman", relationship="couple",
        )

        print(f"\n[Combined: woman+couple+$100] Results: "
              f"{[(r['id'], r['title'], r['price'], r['audience'], r['relationship']) for r in results]}")

        result_ids = [r["id"] for r in results]
        assert 18 in result_ids, "Rose Gold Bracelet (id=18) not found for woman+couple+$100"

        for r in results:
            assert r["price"] <= 100.0
            assert r["audience"] in ("woman", "unisex")
            assert r["relationship"] in ("couple", "any")

    def test_strict_filters_may_return_few_results(self, catalog_embeddings):
        """Very restrictive filters should return fewer results, not crash."""
        queries = ["premium luxury spa", "exclusive pampering", "five-star relaxation"]
        results = multi_query_search(
            catalog_embeddings, queries,
            max_price=10.0, gender="woman", relationship="parent",
        )

        print(f"\n[Combined: very restrictive] Results: {len(results)} found")
        # Should not crash, may return 0
        assert isinstance(results, list)


# =============================================================================
# TEST CLASS: Edge Cases & Robustness
# =============================================================================

class TestEdgeCases:
    """Boundary conditions and edge cases."""

    def test_empty_query(self, catalog_embeddings):
        """Empty query should still return results (just poorly ranked)."""
        results = mock_search(catalog_embeddings, "", limit=3)
        assert isinstance(results, list)

    def test_very_long_query(self, catalog_embeddings):
        """Extremely long query should not crash."""
        long_query = "gift for someone who " + "really " * 100 + "loves cooking"
        results = mock_search(catalog_embeddings, long_query, limit=3)
        assert isinstance(results, list)

    def test_special_characters_in_query(self, catalog_embeddings):
        """Queries with special chars should not crash."""
        results = mock_search(catalog_embeddings, "gift for @user! #birthday 🎂", limit=3)
        assert isinstance(results, list)

    def test_relationship_map_completeness(self):
        """Every keyword in RELATIONSHIP_MAP should be lowercase."""
        for category, keywords in RELATIONSHIP_MAP.items():
            for kw in keywords:
                assert kw == kw.lower(), f"Non-lowercase keyword '{kw}' in {category}"

    def test_gender_map_completeness(self):
        """Every keyword in GENDER_MAP should be lowercase."""
        for category, keywords in GENDER_MAP.items():
            for kw in keywords:
                assert kw == kw.lower(), f"Non-lowercase keyword '{kw}' in {category}"

    def test_gender_inference_values_are_valid(self):
        """All inferred genders should be 'man' or 'woman'."""
        for word, gender in RELATIONSHIP_GENDER_INFERENCE.items():
            assert gender in ("man", "woman"), (
                f"Invalid gender '{gender}' for '{word}'"
            )

    def test_initial_state_structure(self):
        """get_initial_state should return all required keys."""
        state = get_initial_state()
        required_keys = [
            "messages", "relationship", "gender", "hobbies_raw",
            "sub_queries", "budget", "search_results", "previous_ids",
            "current_step", "awaiting_feedback", "refine_used",
            "hobbies_changed", "no_results",
        ]
        for key in required_keys:
            assert key in state, f"Missing key '{key}' in initial state"

    def test_initial_state_defaults(self):
        state = get_initial_state()
        assert state["current_step"] == "ask_relationship"
        assert state["messages"] == []
        assert state["relationship"] is None
        assert state["gender"] is None
        assert state["budget"] is None
        assert state["refine_used"] is False
        assert state["hobbies_changed"] is False
        assert state["no_results"] is False