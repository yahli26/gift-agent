from src.core.config import llm
from src.core.constants import (
    MAX_HOBBIES_CHARS,
    GIFT_REASONING_PROMPT,
    MSG_ASK_RELATIONSHIP,
    MSG_ASK_GENDER,
    MSG_ASK_HOBBIES,
    MSG_ASK_BUDGET,
    MSG_RESULTS_INTRO,
    MSG_NO_RESULTS_FINAL,
    MSG_NO_RESULTS_RETRY,
    MSG_BUDGET_EXPANDING,
)
from src.data.database import search_gifts
from src.services.agent import GiftAgentState
from src.services.embedding_util import extract_keywords_from_text
from src.services.utils import (
    round_budget_up_10,
    resolve_new_budget,
    is_unlimited,
    normalize_budget_for_query,
)


def interviewer_node(state: GiftAgentState) -> GiftAgentState:
    step = state["current_step"]
    messages = state["messages"].copy()

    if step == "ask_relationship":
        messages.append({"role": "assistant", "content": MSG_ASK_RELATIONSHIP})
    elif step == "ask_gender":
        messages.append({"role": "assistant", "content": MSG_ASK_GENDER})
    elif step == "ask_hobbies":
        messages.append({
            "role": "assistant",
            "content": MSG_ASK_HOBBIES.format(max_chars=MAX_HOBBIES_CHARS),
        })
    elif step == "ask_budget":
        messages.append({"role": "assistant", "content": MSG_ASK_BUDGET})

    return {**state, "messages": messages}


def pre_process_node(state: GiftAgentState) -> GiftAgentState:
    hobbies = state["hobbies_raw"] or ""

    if state.get("sub_queries") and state.get("budget") is not None:
        return {**state, "current_step": "search"}

    if state.get("sub_queries"):
        return {**state, "current_step": "ask_budget"}

    queries = extract_keywords_from_text(hobbies)
    return {**state, "sub_queries": queries, "current_step": "ask_budget"}


def search_node(state: GiftAgentState) -> GiftAgentState:
    all_results: list[dict] = []
    seen_ids: set = set(state.get("previous_ids", []))

    budget = normalize_budget_for_query(state.get("budget"))
    gender = state.get("gender")
    relationship = state.get("relationship")

    for query in state["sub_queries"]:
        results = search_gifts(
            query=query,
            max_price=budget,
            gender=gender,
            relationship=relationship,
            limit=5,
        )
        for r in results:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                all_results.append(r)

    all_results.sort(key=lambda x: x["similarity"], reverse=True)
    top_results = all_results[:3]

    return {**state, "search_results": top_results, "current_step": "present"}


def _no_results_response(state, messages, refine_used):
    """Build the state dict returned when search yields zero results."""
    if refine_used:
        messages.append({"role": "assistant", "content": MSG_NO_RESULTS_FINAL})
        return {
            **state,
            "messages": messages,
            "current_step": "done",
            "awaiting_feedback": False,
            "no_results": True,
        }

    messages.append({"role": "assistant", "content": MSG_NO_RESULTS_RETRY})
    return {
        **state,
        "messages": messages,
        "current_step": "refine",
        "awaiting_feedback": True,
        "no_results": True,
    }


def present_results_node(state: GiftAgentState) -> GiftAgentState:
    results = state["search_results"]
    messages = state["messages"].copy()

    if not results:
        return _no_results_response(state, messages, state.get("refine_used", False))

    hobbies = state.get("hobbies_raw", "")
    top_gift = results[0]

    reasoning_prompt = GIFT_REASONING_PROMPT.format(
        hobbies=hobbies,
        title=top_gift["title"],
        description=top_gift["description"],
    )
    reasoning = llm.invoke(reasoning_prompt).content.strip()

    results[0]["reasoning"] = reasoning

    shown_ids = [r["id"] for r in results]
    new_previous = list(set(state.get("previous_ids", []) + shown_ids))

    messages.append({"role": "assistant", "content": MSG_RESULTS_INTRO})

    # After refinement is already used, close the session; otherwise allow feedback
    is_final = state.get("refine_used", False)
    return {
        **state,
        "search_results": results,
        "messages": messages,
        "previous_ids": new_previous,
        "awaiting_feedback": not is_final,
        "current_step": "done" if is_final else "refine",
        "no_results": False,
    }


def refiner_node(state: GiftAgentState) -> GiftAgentState:
    messages = state["messages"].copy()

    if not state["search_results"] and not state["refine_used"]:
        current_budget = state.get("budget")
        if current_budget and not is_unlimited(current_budget) and current_budget > 0:
            rounded = round_budget_up_10(current_budget * 1.5)
            new_budget_value, display = resolve_new_budget(rounded)
            messages.append({
                "role": "assistant",
                "content": MSG_BUDGET_EXPANDING.format(
                    current=current_budget, display=display,
                ),
            })
            return {
                **state,
                "messages": messages,
                "budget": new_budget_value,
                "previous_ids": [],
                "refine_used": True,
                "current_step": "search",
            }

    return {
        **state,
        "messages": messages,
        "refine_used": True,
        "current_step": "search",
    }