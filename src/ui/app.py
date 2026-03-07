import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import streamlit as st

# Only import pure-Python constants — no heavy libs, executes in milliseconds
from src.core.constants import (
    MAX_RELATIONSHIP_CHARS,
    MAX_GENDER_CHARS,
    MAX_HOBBIES_CHARS,
)

# --- Page Config (must be first Streamlit call) ---
st.set_page_config(
    page_title="🎁 Gift Agent",
    page_icon="🎁",
    layout="centered",
)

st.title("🎁 Gift Recommendation Agent")
st.caption("I'll interview you and find the perfect gift using AI-powered semantic search.")


# =============================================================================
# 1. Cache the compiled LangGraph agent at the server level (shared across sessions)
#    Heavy imports (langchain, langgraph, openai) live INSIDE this function so
#    they only run after the page title has already rendered.
# =============================================================================
@st.cache_resource(show_spinner="Running")
def get_cached_agent():
    """Compile the LangGraph agent exactly once per server process."""
    from src.services.agent import create_gift_agent
    return create_gift_agent()


# =============================================================================
# Custom CSS for the search loading animation
# =============================================================================
SEARCH_ANIMATION_CSS = """
<style>
@keyframes magnify-sweep {
    0%   { transform: translateX(-60px) rotate(0deg) scale(1); opacity: 0.3; }
    20%  { opacity: 1; transform: translateX(-20px) rotate(-15deg) scale(1.1); }
    50%  { transform: translateX(20px) rotate(10deg) scale(1.3); }
    80%  { opacity: 1; transform: translateX(50px) rotate(-5deg) scale(1.1); }
    100% { transform: translateX(60px) rotate(0deg) scale(1); opacity: 0.3; }
}
@keyframes pulse-glow {
    0%, 100% { box-shadow: 0 0 8px rgba(255, 140, 50, 0.2); }
    50%      { box-shadow: 0 0 25px rgba(255, 140, 50, 0.6); }
}
@keyframes dot-wave {
    0%, 80%, 100% { transform: scale(0.6); opacity: 0.3; }
    40% { transform: scale(1); opacity: 1; }
}
@keyframes float-up {
    0%   { transform: translateY(0) scale(1); opacity: 1; }
    100% { transform: translateY(-40px) scale(0.5); opacity: 0; }
}

.search-loading-container {
    display: flex; flex-direction: column; align-items: center;
    justify-content: center; padding: 40px 20px; gap: 20px;
}
.magnifier-track {
    width: 160px; height: 50px; position: relative; overflow: visible;
}
.magnifier-icon {
    font-size: 36px; position: absolute; top: 0; left: 50%;
    animation: magnify-sweep 2.5s ease-in-out infinite;
}
.gift-shelf {
    display: flex; gap: 16px; justify-content: center;
    padding: 12px 24px; border-radius: 12px;
    background: linear-gradient(135deg, #fef3e2, #fde8d0);
    animation: pulse-glow 2s ease-in-out infinite;
}
.gift-item {
    font-size: 28px; transition: transform 0.3s;
}
.gift-item:nth-child(1) { animation: float-up 3s ease-in-out 0.5s infinite; }
.gift-item:nth-child(2) { animation: float-up 3s ease-in-out 1.2s infinite; }
.gift-item:nth-child(3) { animation: float-up 3s ease-in-out 1.9s infinite; }
.gift-item:nth-child(4) { animation: float-up 3s ease-in-out 2.6s infinite; }

.loading-dots {
    display: flex; gap: 8px; justify-content: center;
}
.loading-dots span {
    width: 10px; height: 10px; border-radius: 50%;
    background: #e86c2e; display: inline-block;
}
.loading-dots span:nth-child(1) { animation: dot-wave 1.4s ease-in-out 0s infinite; }
.loading-dots span:nth-child(2) { animation: dot-wave 1.4s ease-in-out 0.2s infinite; }
.loading-dots span:nth-child(3) { animation: dot-wave 1.4s ease-in-out 0.4s infinite; }

.loading-status {
    font-size: 15px; color: #888; font-style: italic; text-align: center;
    min-height: 22px;
}
</style>
"""

SEARCH_ANIMATION_HTML = """
<div class="search-loading-container">
    <div class="magnifier-track">
        <div class="magnifier-icon">🔍</div>
    </div>
    <div class="gift-shelf">
        <span class="gift-item">🎁</span>
        <span class="gift-item">🎯</span>
        <span class="gift-item">🎀</span>
        <span class="gift-item">✨</span>
    </div>
    <div class="loading-dots">
        <span></span><span></span><span></span>
    </div>
    <div class="loading-status" id="search-status">{status_text}</div>
</div>
"""


def show_search_animation(status_text: str = "Scanning the gift universe for your perfect match..."):
    """Render the custom search loading animation."""
    st.markdown(SEARCH_ANIMATION_CSS, unsafe_allow_html=True)
    st.markdown(
        SEARCH_ANIMATION_HTML.replace("{status_text}", status_text),
        unsafe_allow_html=True,
    )


def invoke_with_animation(status_text: str = "Scanning the gift universe for your perfect match..."):
    """
    Show animation, invoke the agent, clear animation. (fix #5)
    Consolidates 5 identical boilerplate blocks into one call.
    """
    anim_placeholder = st.empty()
    with anim_placeholder.container():
        show_search_animation(status_text)
    st.session_state.state = st.session_state.agent.invoke(st.session_state.state)
    anim_placeholder.empty()


# --- Session State Initialization ---
# On the very first render "state" is absent — set a _loading flag so the
# title + animation are already visible before any heavy work starts.
if "state" not in st.session_state:
    st.session_state.agent = None   # not yet compiled
    st.session_state.state = None
    st.session_state._loading = True

if "bg_keyword_task" not in st.session_state:
    st.session_state.bg_keyword_task = None


# =============================================================================
# Loading Phase
# st.title() + st.caption() have already streamed to the browser.
# Now show the animation and do ALL heavy work (imports, compile, first invoke).
# =============================================================================
if st.session_state.get("_loading", False):
    _anim = st.empty()
    with _anim.container():
        show_search_animation("Warming up the gift engine... 🚀")

    # Heavy libs (langchain, langgraph, openai) are imported for the first time here.
    if st.session_state.agent is None:
        st.session_state.agent = get_cached_agent()

    from src.services.agent import get_initial_state
    st.session_state.state = st.session_state.agent.invoke(get_initial_state())
    st.session_state._loading = False
    _anim.empty()
    st.rerun()

# All subsequent renders: modules are already cached, these imports are instant.
from src.services.agent import get_initial_state
from src.services.utils import (
    parse_user_input,
    handle_feedback,
    round_budget_up_10,
    resolve_new_budget,
    is_unlimited,
    format_budget_display,
    can_refine,
)
from src.services.embedding_util import extract_keywords_from_text
from src.services.backgroundTask import BackgroundTask


# --- Sidebar helpers ---
STEP_LABELS = {
    "ask_relationship": "1️⃣ Relationship",
    "ask_gender": "2️⃣ Gender",
    "ask_hobbies": "3️⃣ Hobbies",
    "pre_process": "⚙️ Analyzing hobbies...",
    "ask_budget": "4️⃣ Budget",
    "search": "🔍 Searching...",
    "present": "🎁 Results",
    "refine": "🔄 Refining",
    "done": "✅ Done",
}


def get_step_label(step: str) -> str:
    return STEP_LABELS.get(step, step)


def should_show_start_over(state: dict) -> bool:
    return state.get("hobbies_raw") is None


def _is_refine_and_awaiting(state: dict) -> bool:
    return (
        state.get("current_step") == "refine"
        and state.get("awaiting_feedback", False)
    )


def should_show_add_hobbies(state: dict) -> bool:
    """One use per session. Independent of budget button."""
    return (
        not state.get("hobbies_changed", False)
        and _is_refine_and_awaiting(state)
    )


def should_show_increase_budget(state: dict) -> bool:
    """Show as long as budget is not unlimited. Independent of hobbies button."""
    budget = state.get("budget")
    return (
        budget is not None
        and not is_unlimited(budget)
        and budget > 0
        and _is_refine_and_awaiting(state)
    )


def get_increased_budget_label(current_budget: float) -> str:
    """Returns display label for the increased budget button."""
    rounded = round_budget_up_10(current_budget * 1.5)
    _, display = resolve_new_budget(rounded)
    return display


# =============================================================================
# Sidebar
# =============================================================================
state = st.session_state.state
current_step = state.get("current_step", "ask_relationship")
has_no_results = state.get("no_results", False)

with st.sidebar:
    st.header("📋 Collected Info")

    relationship = state.get("relationship")
    if relationship:
        st.success(f"✅ Relationship: {relationship}")
    else:
        st.info("❤️ Relationship: _waiting..._")

    gender = state.get("gender")
    if gender:
        st.success(f"✅ Gender: {gender}")
    else:
        st.info("👤 Gender: _waiting..._")

    hobbies = state.get("hobbies_raw")
    if hobbies:
        st.success("✅ Hobbies")
    else:
        st.info("🎯 Hobbies: _waiting..._")

    budget = state.get("budget")
    if budget is not None:
        st.success(f"✅ Budget: {format_budget_display(budget)}")
    else:
        st.info("💰 Budget: _waiting..._")

    st.divider()
    st.metric("Current Step", get_step_label(current_step))

    if state.get("refine_used"):
        st.warning("🔒 Refine used")

    sub_queries = state.get("sub_queries", [])
    if sub_queries:
        st.divider()
        st.subheader("🔍 Search Queries")
        for q in sub_queries:
            st.code(q, language=None)

    st.divider()
    if should_show_start_over(state):
        if st.button("🔄 Start Over", use_container_width=True):
            initial = get_initial_state()
            st.session_state.state = st.session_state.agent.invoke(initial)
            st.session_state.bg_keyword_task = None
            st.rerun()


# --- Render Chat History ---
for msg in state["messages"]:
    role = msg["role"]
    with st.chat_message("assistant" if role == "assistant" else "user"):
        st.markdown(msg["content"])


# =============================================================================
# Render Gift Cards (fix #8: single no_results guard)
# =============================================================================
if (state.get("search_results")
        and not has_no_results
        and current_step in ("refine", "done")):
    st.divider()
    results = state["search_results"]

    if len(results) >= 1:
        top = results[0]
        st.subheader("🏆 Top Recommendation")
        col_img, col_info = st.columns([1, 2])
        with col_img:
            if top.get("image_url"):
                st.image(top["image_url"], use_container_width=True)
            else:
                st.markdown("🎁")
        with col_info:
            st.markdown(f"### {top['title']}")
            st.markdown(f"**${top['price']:.0f}**")
            st.caption("Shipping not included. 📦")
            st.markdown(f"_{top.get('description', '')}_")
            similarity_pct = top["similarity"] * 100
            st.progress(min(similarity_pct / 100, 1.0), text=f"Match: {similarity_pct:.0f}%")
            if top.get("url"):
                st.link_button("🛒 View Product", top["url"], use_container_width=True)

        reasoning = top.get("reasoning", "")
        if reasoning:
            st.markdown("---")
            st.markdown(
                f'<h3 style="margin-top: 10px; margin-bottom: 5px;">'
                f'💡 Why we chose this for you:</h3>'
                f'<p style="font-size: 17px; line-height: 1.6;">{reasoning}</p>',
                unsafe_allow_html=True,
            )

    if len(results) > 1:
        st.divider()
        st.subheader("Also Worth Considering")
        for i, gift in enumerate(results[1:], 2):
            if i > 2:
                st.markdown("---")
            col_img, col_info = st.columns([1, 2])
            with col_img:
                if gift.get("image_url"):
                    st.image(gift["image_url"], use_container_width=True)
                else:
                    st.markdown("🎁")
            with col_info:
                st.markdown(f"**{i}. {gift['title']}**")
                st.markdown(f"**${gift['price']:.0f}**")
                st.caption("Shipping not included. 📦")
                desc = gift.get("description") or ""
                if desc:
                    display_desc = f"{desc[:120]}..." if len(desc) > 120 else desc
                    st.markdown(f"_{display_desc}_")
                similarity_pct = gift.get("similarity", 0) * 100
                st.progress(min(similarity_pct / 100, 1.0), text=f"Match: {similarity_pct:.0f}%")
                if gift.get("url"):
                    st.link_button("🛒 View Product", gift["url"], use_container_width=True)

    # Affiliate disclosure
    st.markdown("---")
    st.caption(
        "💡 Good to know: If you buy through these links, I may earn a small commission. "
        "But don't worry — this comes directly from Amazon. "
        "It doesn't cost you or the seller a single extra penny! Happy gifting! 🥰"
    )

    st.markdown("---")
    if can_refine(state):
        st.markdown(
            "**Was I on the right track?** Tell me a number to find similar gifts, "
            "or describe what to change 🔄"
        )


# =============================================================================
# Action Buttons — each button is independent (fix #1)
# =============================================================================
show_budget_btn = should_show_increase_budget(state)
show_hobbies_btn = should_show_add_hobbies(state)

if show_budget_btn or show_hobbies_btn:
    st.divider()
    st.markdown("**Quick Actions:**")

    visible_buttons = []
    if show_budget_btn:
        visible_buttons.append("budget")
    if show_hobbies_btn:
        visible_buttons.append("hobbies")

    cols = st.columns(len(visible_buttons))

    for idx, btn_type in enumerate(visible_buttons):
        with cols[idx]:
            if btn_type == "budget":
                label = get_increased_budget_label(state.get("budget"))
                if st.button(
                    f"💰 Increase Budget to {label}",
                    use_container_width=True,
                ):
                    st.session_state.state = handle_feedback(
                        st.session_state.state, "more budget"
                    )
                    if st.session_state.state["current_step"] == "search":
                        invoke_with_animation("Expanding budget and rescanning...")
                    st.rerun()

            elif btn_type == "hobbies":
                if st.button("🎯 Add New Hobbies", use_container_width=True):
                    st.session_state.state = handle_feedback(
                        st.session_state.state, "add hobbies"
                    )
                    if st.session_state.state["current_step"] == "ask_hobbies":
                        st.session_state.state = st.session_state.agent.invoke(
                            st.session_state.state
                        )
                    st.rerun()


# =============================================================================
# Chat Input (fix #6: reuses current_step and has_no_results from above)
# =============================================================================
if current_step == "done":
    st.info("Session complete! Click **🔄 Start Over** to search again.")
else:
    max_len_map = {
        "ask_relationship": MAX_RELATIONSHIP_CHARS,
        "ask_gender": MAX_GENDER_CHARS,
        "ask_hobbies": MAX_HOBBIES_CHARS,
    }
    current_max = max_len_map.get(current_step, MAX_HOBBIES_CHARS)

    user_input = st.chat_input(f"Type your answer here... (max {current_max} chars)")

    if user_input:
        user_input = user_input[:current_max]

        # =================================================================
        # HOBBIES STEP
        # =================================================================
        if current_step == "ask_hobbies":
            st.session_state.state = parse_user_input(
                st.session_state.state, user_input
            )
            if st.session_state.state["current_step"] == "ask_budget":
                hobbies_text = st.session_state.state["hobbies_raw"]
                task = BackgroundTask().start(extract_keywords_from_text, hobbies_text)
                st.session_state.bg_keyword_task = task

            st.session_state.state = st.session_state.agent.invoke(
                st.session_state.state
            )
            st.rerun()

        # =================================================================
        # BUDGET STEP — update state first so sidebar shows checkmark (fix #2)
        # =================================================================
        elif current_step == "ask_budget":
            bg_task_ref = st.session_state.bg_keyword_task
            st.session_state.state = parse_user_input(
                st.session_state.state, user_input, bg_task=bg_task_ref
            )
            # Force a rerun so sidebar renders the budget checkmark immediately,
            # then on next render the search animation plays.
            next_step = st.session_state.state["current_step"]
            if next_step in ("search", "pre_process"):
                # Budget is now set in state — rerun to show checkmark,
                # then show animation and invoke agent.
                st.rerun()
            else:
                st.session_state.state = st.session_state.agent.invoke(
                    st.session_state.state
                )
                st.rerun()

        # =================================================================
        # REFINE STEP (fix #9: uses can_refine)
        # =================================================================
        elif can_refine(st.session_state.state):
            st.session_state.state = handle_feedback(
                st.session_state.state, user_input
            )
            if st.session_state.state["current_step"] in ("refine", "ask_hobbies", "search", "present"):
                invoke_with_animation("Refining your results...")
            st.rerun()

        # =================================================================
        # OTHER INTERVIEW STEPS
        # =================================================================
        elif current_step in ("ask_relationship", "ask_gender"):
            st.session_state.state = parse_user_input(
                st.session_state.state, user_input
            )
            st.session_state.state = st.session_state.agent.invoke(
                st.session_state.state
            )
            st.rerun()

        # =================================================================
        # FALLBACK
        # =================================================================
        else:
            st.session_state.state["hobbies_raw"] = user_input[:MAX_HOBBIES_CHARS]
            st.session_state.state["current_step"] = "pre_process"
            invoke_with_animation("Processing your request...")
            st.rerun()


# =============================================================================
# Deferred search invocation — runs after sidebar has rendered budget checkmark
# =============================================================================
if current_step in ("search", "pre_process") and state.get("budget") is not None and not state.get("search_results"):
    if current_step == "search":
        invoke_with_animation()
        st.session_state.bg_keyword_task = None
        st.rerun()
    elif current_step == "pre_process":
        invoke_with_animation("Still analyzing your interests...")
        st.session_state.bg_keyword_task = None
        st.rerun()