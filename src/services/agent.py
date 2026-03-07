from typing import TypedDict, Literal, Optional
from langgraph.graph import StateGraph, END


class GiftAgentState(TypedDict):
    messages: list[dict]
    relationship: Optional[str]
    gender: Optional[str]
    hobbies_raw: Optional[str]
    sub_queries: list[str]
    budget: Optional[float]
    search_results: list[dict]
    previous_ids: list[int]
    current_step: Literal[
        "ask_relationship", "ask_gender", "ask_hobbies",
        "pre_process", "ask_budget",
        "search", "present", "refine", "done",
    ]
    awaiting_feedback: bool
    refine_used: bool
    hobbies_changed: bool   # True after "Add New Hobbies" has been used once
    no_results: bool        # True when search/present yielded 0 results


def create_gift_agent():
    from src.services.nodes import (
        interviewer_node,
        pre_process_node,
        search_node,
        present_results_node,
        refiner_node,
    )

    def route_from_start(state: GiftAgentState) -> str:
        step = state["current_step"]
        if step in ("ask_relationship", "ask_gender", "ask_hobbies", "ask_budget"):
            return "interviewer"
        if step == "pre_process":
            return "pre_process"
        if step == "search":
            return "search"
        if step == "present":
            return "present"
        if step == "refine":
            return "refiner"
        return "end"

    def route_after_preprocess(state: GiftAgentState) -> str:
        if state.get("budget") is not None:
            return "search"
        return "interviewer"

    def route_after_search(state: GiftAgentState) -> str:
        if not state["search_results"] and not state["refine_used"]:
            return "refiner"
        return "present"

    def route_after_refiner(state: GiftAgentState) -> str:
        return "search"

    graph = StateGraph(GiftAgentState)

    graph.add_node("interviewer", interviewer_node)
    graph.add_node("pre_process", pre_process_node)
    graph.add_node("search", search_node)
    graph.add_node("present", present_results_node)
    graph.add_node("refiner", refiner_node)

    graph.add_conditional_edges(
        "__start__",
        route_from_start,
        {
            "interviewer": "interviewer",
            "pre_process": "pre_process",
            "search": "search",
            "present": "present",
            "refiner": "refiner",
            "end": END,
        },
    )

    graph.add_edge("interviewer", END)

    graph.add_conditional_edges(
        "pre_process",
        route_after_preprocess,
        {
            "search": "search",
            "interviewer": "interviewer",
        },
    )

    graph.add_conditional_edges(
        "search",
        route_after_search,
        {
            "refiner": "refiner",
            "present": "present",
        },
    )

    graph.add_conditional_edges(
        "refiner",
        route_after_refiner,
        {
            "search": "search",
        },
    )

    graph.add_edge("present", END)

    return graph.compile()


def get_initial_state() -> GiftAgentState:
    return {
        "messages": [],
        "relationship": None,
        "gender": None,
        "hobbies_raw": None,
        "sub_queries": [],
        "budget": None,
        "search_results": [],
        "previous_ids": [],
        "current_step": "ask_relationship",
        "awaiting_feedback": False,
        "refine_used": False,
        "hobbies_changed": False,
        "no_results": False,
    }


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

    state = get_initial_state()
    agent = create_gift_agent()
    state = agent.invoke(state)
    print(state["messages"][-1]["content"])