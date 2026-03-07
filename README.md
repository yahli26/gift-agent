# Gift Recommendation Agent

A conversational AI agent built with **LangGraph** and **pgvector** that interviews users, manages complex state, and recommends a gifts using Agentic RAG and semantic search.

<div align="center">
  <video src="assets/demo.mp4" width="100%" autoplay loop muted playsinline></video>
</div>

---

## Architecture

The system uses a state machine to manage the conversation flow, handle background tasks, and dynamically construct vector search queries based on user context.

```mermaid
graph TD
    A([🎁 Start]) --> B[Interviewer Node]
    B -. background .-> E[🧠 LLM Keyword Extraction]

    B --> C{Info complete?}
    C -- No, ask more --> B
    C -- Yes --> F
    E --> F

    F[Search Node] --> G[(PostgreSQL + pgvector)]
    G -- no results --> R[Refiner: expand budget]
    R --> F
    G -- results --> H[Present Results + Reasoning]
    H --> I[Streamlit UI]

    I --> J{User feedback}
    J -- similar items --> F
    J -- new search --> B
    J -- done --> K([✅ End])

    style A fill:#4CAF50,color:#fff
    style K fill:#f44336,color:#fff
    style G fill:#1565C0,color:#fff
    style E fill:#6A1B9A,color:#fff
    style R fill:#E65100,color:#fff
    style C fill:#FF9800,color:#fff
    style J fill:#FF9800,color:#fff
```

## ⚙️ Core Architecture & Features

* **Agentic State Machine (LangGraph)**
  Manages the entire conversational flow using a typed state (`GiftAgentState`). It tracks session history, scales budgets dynamically, and prevents AI hallucination loops.

* **Hybrid Semantic Search**
  Combines OpenAI vector embeddings (`text-embedding-3-small`) with strict SQL metadata filtering (budget, gender, relationship) using PostgreSQL and `pgvector`.

* **Asynchronous UI Optimization**
  Heavy LLM tasks (like keyword extraction) are offloaded to custom background threads, keeping the Streamlit frontend highly responsive during user interviews.

* **Smart Refinement Loop**
  Seamlessly handles user feedback. It updates the state, recalculates vectors, and filters previously seen items without losing the session context.

* **Decoy Resistance & Explainable AI**
  Generates personalized, real-time reasoning for every recommendation. The search logic is rigorously tested to differentiate tricky lexical traps (e.g., "Java programming" vs. "Java coffee").

## 🛠️ Tech Stack

* **Core & AI:** Python, LangGraph, LangChain, OpenAI (GPT-4o-mini, Text-Embedding-3-small)
* **Database:** PostgreSQL with pgvector extension
* **Frontend:** Streamlit (with custom CSS animations)
* **Testing:** Pytest (Comprehensive suite covering core logic, input parsing, and embedding caches)