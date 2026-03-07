import re
import math
from src.core.constants import (
    MAX_RELATIONSHIP_CHARS,
    MAX_GENDER_CHARS,
    MAX_HOBBIES_CHARS,
    MIN_HOBBIES_CHARS,
    MIN_HOBBIES_WORDS,
    MIN_FEEDBACK_CHARS,
    MIN_FEEDBACK_WORDS,
    MIN_BUDGET_VALUE,
    UNLIMITED_BUDGET,
    UNLIMITED_THRESHOLD,
    RELATIONSHIP_MAP,
    GENDER_MAP,
    RELATIONSHIP_GENDER_INFERENCE,
    MSG_BUDGET_INCREASED,
    MSG_BUDGET_ALREADY_UNLIMITED,
    MSG_ADD_HOBBIES_PROMPT,
    MSG_ADD_HOBBIES_BLOCKED,
    MSG_REFINE_EXHAUSTED,
    MSG_SIMILAR_SEARCH,
    MSG_SHORT_FEEDBACK,
    MSG_EMPTY_HOBBIES,
    MSG_SHORT_HOBBIES,
    MSG_BUDGET_TOO_LOW,
    MSG_BUDGET_PARSE_ERROR,
)
from src.data.database import search_similar_by_id
from src.services.agent import GiftAgentState
from src.services.embedding_util import extract_keywords_from_text


# =============================================================================
# Budget helpers
# =============================================================================

def round_budget_up_10(value: float) -> int:
    """
    Round to nearest multiple of 10.
    If the units digit is exactly 5, round UP.
    Examples: 75 → 80, 74 → 70, 150 → 150, 225 → 230, 145 → 150
    """
    return int(math.ceil(value / 10.0)) * 10


def resolve_new_budget(raw_value: int | float) -> tuple[float, str]:
    """
    Given a raw budget number, return (state_value, display_string).
    Values >= UNLIMITED_THRESHOLD become unlimited.
    """
    if raw_value >= UNLIMITED_THRESHOLD:
        return float(UNLIMITED_BUDGET), "unlimited"
    return float(raw_value), f"${int(raw_value)}"


def is_unlimited(budget) -> bool:
    """Check if a budget value represents 'unlimited'."""
    if budget is None:
        return False
    try:
        return float(budget) == float(UNLIMITED_BUDGET)
    except (TypeError, ValueError):
        return False


def normalize_budget_for_query(budget):
    """Convert unlimited sentinel to None for database queries."""
    if is_unlimited(budget):
        return None
    return budget


def format_budget_display(budget) -> str:
    """Format budget for display in sidebar / labels."""
    if is_unlimited(budget):
        return "Unlimited"
    try:
        return f"${round(float(budget)):.0f}"
    except (TypeError, ValueError):
        return str(budget)


def can_refine(state: GiftAgentState) -> bool:
    return (
        state.get("current_step") == "refine"
        and state.get("awaiting_feedback", False)
        and not state.get("refine_used", False)
    )


# =============================================================================
# Relationship parser
# =============================================================================

def _parse_relationship_with_gender(text: str) -> tuple[str, str | None]:
    lowered = text.strip().lower()

    # 1. Gather ALL multi-word (space-separated) terms from both
    #    RELATIONSHIP_MAP values AND RELATIONSHIP_GENDER_INFERENCE keys.
    #    Check longest match first so "significant other" beats "other".
    multi_word_terms: set[str] = set()
    for keywords in RELATIONSHIP_MAP.values():
        multi_word_terms.update(kw for kw in keywords if " " in kw)
    multi_word_terms.update(k for k in RELATIONSHIP_GENDER_INFERENCE if " " in k)

    for term in sorted(multi_word_terms, key=len, reverse=True):
        if term in lowered:
            category = "any"
            for cat, keywords in RELATIONSHIP_MAP.items():
                if term in keywords:
                    category = cat
                    break
            inferred = RELATIONSHIP_GENDER_INFERENCE.get(term, "unisex")
            return category, inferred

    # 2. Single-word matching (supports accented characters like fiancé).
    words = re.findall(r"[\w\u00C0-\u024F]+", lowered)
    for word in words:
        for cat, keywords in RELATIONSHIP_MAP.items():
            if word in keywords:
                inferred = RELATIONSHIP_GENDER_INFERENCE.get(word, "unisex")
                return cat, inferred

        if word in RELATIONSHIP_GENDER_INFERENCE:
            return "any", RELATIONSHIP_GENDER_INFERENCE[word]

    return "any", "unisex"


# =============================================================================
# Input Parsing
# =============================================================================

def parse_user_input(state: GiftAgentState, user_message: str, bg_task=None) -> GiftAgentState:
    step = state["current_step"]
    messages = state["messages"].copy()
    messages.append({"role": "user", "content": user_message})
    new_state = {**state, "messages": messages}

    if step == "ask_relationship":
        trimmed = user_message.strip()[:MAX_RELATIONSHIP_CHARS]
        matched_rel, inferred_gender = _parse_relationship_with_gender(trimmed)
        new_state["relationship"] = matched_rel
        if inferred_gender in ("man", "woman"):
            new_state["gender"] = inferred_gender
            new_state["current_step"] = "ask_hobbies"
        else:
            new_state["current_step"] = "ask_gender"

    elif step == "ask_gender":
        trimmed = user_message.strip()[:MAX_GENDER_CHARS].lower()
        matched = "unisex"
        for category, keywords in GENDER_MAP.items():
            if any(re.search(rf'\b{re.escape(kw)}\b', trimmed) for kw in keywords):
                matched = category
                break
        new_state["gender"] = matched
        new_state["current_step"] = "ask_hobbies"

    elif step == "ask_hobbies":
        trimmed = user_message.strip()[:MAX_HOBBIES_CHARS]
        if not trimmed:
            messages.append({"role": "assistant", "content": MSG_EMPTY_HOBBIES})
            return {**new_state, "messages": messages}

        word_count = len(trimmed.split())
        if len(trimmed) < MIN_HOBBIES_CHARS or word_count < MIN_HOBBIES_WORDS:
            messages.append({"role": "assistant", "content": MSG_SHORT_HOBBIES})
            return {**new_state, "messages": messages}

        new_state["hobbies_raw"] = trimmed
        new_state["current_step"] = "pre_process"

    elif step == "ask_budget":
        raw = user_message.strip().lower()
        no_limit_keywords = ["no", "none", "unlimited", "no limit", "any", "infinite", "∞"]
        if any(kw in raw for kw in no_limit_keywords):
            new_state["budget"] = float(UNLIMITED_BUDGET)
        else:
            digits = re.sub(r"[^\d.]", "", raw)
            if digits:
                try:
                    val = float(digits)
                    if val < MIN_BUDGET_VALUE:
                        messages.append({
                            "role": "assistant",
                            "content": MSG_BUDGET_TOO_LOW.format(min_value=MIN_BUDGET_VALUE),
                        })
                        return {**new_state, "messages": messages}
                    new_state["budget"], _ = resolve_new_budget(round_budget_up_10(val))
                except ValueError:
                    pass
            else:
                messages.append({"role": "assistant", "content": MSG_BUDGET_PARSE_ERROR})
                return {**new_state, "messages": messages}

        if bg_task is not None:
            try:
                sub_queries = bg_task.wait(timeout=30.0)
                if sub_queries:
                    new_state["sub_queries"] = sub_queries
            except Exception as e:
                print(f"⚠️ Background task failed: {e}. Will fall back to pre_process.")

        if new_state.get("sub_queries"):
            new_state["current_step"] = "search"
        else:
            new_state["current_step"] = "pre_process"

    return new_state


# =============================================================================
# Feedback Handling
# =============================================================================

def handle_feedback(state: GiftAgentState, user_message: str) -> GiftAgentState:
    messages = state["messages"].copy()
    messages.append({"role": "user", "content": user_message})
    user_lower = user_message.strip().lower()

    # Option B: Budget increase (always available if not unlimited)
    budget_keywords = ["more budget", "increase budget", "higher budget",
                       "raise budget", "bigger budget", "budget up"]
    if any(kw in user_lower for kw in budget_keywords):
        current = state.get("budget", 0)
        if current and not is_unlimited(current) and current > 0:
            rounded = round_budget_up_10(current * 1.5)
            new_val, display = resolve_new_budget(rounded)
            messages.append({
                "role": "assistant",
                "content": MSG_BUDGET_INCREASED.format(display=display),
            })
            return {
                **state,
                "messages": messages,
                "budget": new_val,
                "search_results": [],
                "previous_ids": [],
                "current_step": "search",
                "awaiting_feedback": False,
            }
        else:
            messages.append({"role": "assistant", "content": MSG_BUDGET_ALREADY_UNLIMITED})
            return {**state, "messages": messages}

    # Option D: Add hobbies (one-time use)
    hobby_keywords = ["add hobbies", "add hobby", "change hobbies", "new hobbies",
                      "different hobbies", "more hobbies", "update hobbies"]
    if any(kw in user_lower for kw in hobby_keywords):
        if state.get("hobbies_changed", False):
            messages.append({"role": "assistant", "content": MSG_ADD_HOBBIES_BLOCKED})
            return {**state, "messages": messages}
        messages.append({"role": "assistant", "content": MSG_ADD_HOBBIES_PROMPT})
        return {
            **state,
            "messages": messages,
            "current_step": "ask_hobbies",
            "awaiting_feedback": False,
            "hobbies_changed": True,
        }

    # --- One-time refinement limit (global constraint) ---
    if state.get("refine_used"):
        messages.append({"role": "assistant", "content": MSG_REFINE_EXHAUSTED})
        return {**state, "messages": messages, "current_step": "done"}

    # --- Scenario A: Single digit (1, 2, or 3) → vector similarity search ---
    stripped = user_message.strip()
    if re.fullmatch(r"[1-3]", stripped):
        idx = int(stripped) - 1
        results = state.get("search_results", [])
        if idx < len(results):
            selected = results[idx]
            budget = normalize_budget_for_query(state.get("budget"))
            similar = search_similar_by_id(
                product_id=selected["id"],
                exclude_ids=state.get("previous_ids", []),
                max_price=budget,
                gender=state.get("gender"),
                relationship=state.get("relationship"),
                limit=3,
            )
            messages.append({
                "role": "assistant",
                "content": MSG_SIMILAR_SEARCH.format(title=selected["title"]),
            })
            new_previous = list(set(
                state.get("previous_ids", []) + [r["id"] for r in similar]
            ))
            return {
                **state,
                "messages": messages,
                "search_results": similar,
                "previous_ids": new_previous,
                "current_step": "refine",
                "refine_used": True,
                "awaiting_feedback": True,
            }

    # --- Scenario B: Free-text refinement → extract keywords → search ---
    trimmed = user_message.strip()
    if len(trimmed) < MIN_FEEDBACK_CHARS or len(trimmed.split()) < MIN_FEEDBACK_WORDS:
        messages.append({"role": "assistant", "content": MSG_SHORT_FEEDBACK})
        return {**state, "messages": messages}

    queries = extract_keywords_from_text(trimmed)
    return {
        **state,
        "messages": messages,
        "sub_queries": queries,
        "search_results": [],
        "current_step": "search",
        "awaiting_feedback": False,
        "refine_used": True,
    }