"""Streamlit interface for Northloop's sourced shopping assistant."""

from pathlib import Path
from threading import Lock
import logging

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
ADAPTERS = (ROOT / "outputs" / "scale" / "training" / "adapter", ROOT / "outputs" / "stage2" / "adapter")
PROMPTS = {
    "Shop by budget": "Recommend wireless headphones under $90.",
    "Compare headphones": "Compare Orbit Quiet 220 and Orbit Quiet 440.",
    "Shipping costs": "What's the standard shipping fee and delivery window?",
    "Report damage": "My order arrived damaged. How do I report it?",
}
CSS = """
<style>
    :root { color-scheme: light; }
    .stApp { background: #f5f7f5; }
    [data-testid="stMainBlockContainer"] { max-width: 57rem; padding-top: 3.25rem; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] { background: #e7eee9; }
    [data-testid="stSidebar"] > div { padding-top: 2.4rem; }
    [data-testid="stSidebar"] h2 { font-size: 1.5rem; letter-spacing: -0.045em; }
    .northloop-hero {
        background: #142e2a; color: #f6fbf7; border-radius: 1.15rem;
        padding: clamp(1.55rem, 4.4vw, 2.85rem); margin-bottom: .85rem;
        border-left: .34rem solid #8abb9f;
    }
    .northloop-hero p { margin: 0; max-width: 40ch; color: #c8ddd2; line-height: 1.55; }
    .northloop-hero h1 {
        color: #ffffff; font-size: clamp(2.25rem, 6vw, 3.9rem);
        font-weight: 720; line-height: 1; letter-spacing: -0.065em; margin: 0 0 .7rem; padding: 0;
    }
    [data-testid="stChatMessage"] { background: #ffffff; border: 1px solid #dce6df; border-radius: .85rem; }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background: #e8f0eb; }
    [data-testid="stChatMessage"] [data-testid="stText"] { white-space: pre-wrap; overflow-wrap: anywhere; }
    .st-key-starters button { border-color: #c9d9ce; background: #fff; min-height: 3rem; }
    .st-key-starters button:hover { border-color: #38745e; color: #194c3b; }
    [data-testid="stBottomBlockContainer"] { max-width: 57rem; }
    [data-testid="stBottom"] > div { background: #f5f7f5; }
    @media (max-width: 650px) {
        [data-testid="stMainBlockContainer"] { padding: 2.75rem 1rem 1.25rem; }
        .st-key-starters [data-testid="stColumn"] { min-width: 0; }
    }
</style>
"""


@st.cache_resource(show_spinner=False)
def resources(hosted):
    from shopassist.rag import StoreRag

    store_dir, db_dir = ROOT / "data" / "store", ROOT / "data" / "chroma"
    abo_path = store_dir / "catalog_abo.json"
    abo_catalog = abo_path if abo_path.is_file() else None
    if abo_catalog is not None:
        db_dir = db_dir.with_name("chroma-scale")
    if hosted:
        from shopassist.hosted_index import restore_index
        from shopassist.onnx_embeddings import OnnxMiniLM

        if abo_catalog is not None:
            restore_index(db_dir, abo_catalog, ROOT / "deploy" / "scale-index.json")
        return StoreRag(store_dir, db_dir, embedder=OnnxMiniLM(), abo_catalog=abo_catalog), Lock()

    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    return StoreRag(store_dir, db_dir, abo_catalog=abo_catalog), Lock()


@st.cache_resource(show_spinner=False, max_entries=1)
def ranking(adapter):
    from shopassist.rag import qwen_selector

    select = qwen_selector(adapter)

    def rank(question, options):
        try:
            return select(question, options)
        except (OSError, RuntimeError, ValueError):
            logging.exception("Qwen ranking unavailable")
            return None

    return rank


def queue_prompt(question):
    st.session_state.pending_question = question


def clear_chat():
    st.session_state.messages = []
    st.session_state.pop("pending_question", None)


def display_turn(turn):
    if turn["role"] == "user":
        with st.chat_message("user", avatar=":material/person:"):
            st.text(turn["question"])
        return
    with st.chat_message("assistant", avatar=":material/storefront:"):
        if turn.get("comparison"):
            st.table(turn["comparison"])
        else:
            st.markdown(turn["answer"].replace("$", r"\$"))
        if turn["sources"]:
            names = ", ".join(source["title"] for source in turn["sources"])
            with st.expander(f"Sources · {names}"):
                for source in turn["sources"]:
                    st.markdown(f"**{source['title']}** · `{source['id']}`")
                    if "url" in source:
                        st.link_button("Original listing", source["url"])


def main(hosted=False):
    st.set_page_config(page_title="ShopAssist AI · Northloop", page_icon=":material/storefront:", layout="centered")
    st.html(CSS)
    st.session_state.setdefault("messages", [])

    with st.sidebar:
        st.markdown("## Northloop")
        st.caption("Fictional store demo")
        options = {"Catalog search": None}
        mode = "Catalog search"
        if not hosted:
            options["Qwen"] = None
            adapter = next((path for path in ADAPTERS if (path / "adapter_model.safetensors").is_file()
                            and (path / "adapter_config.json").is_file()), None)
            if adapter is not None:
                options["Fine-tuned Qwen"] = adapter
            mode = st.selectbox("Recommendation ranking", list(options))
        st.button("New conversation", icon=":material/add:", on_click=clear_chat, width="stretch")

    st.html(
        '<header class="northloop-hero"><h1>ShopAssist AI</h1>'
        '<p>Find the right product, compare specs, or get help with a Northloop order.</p></header>'
    )

    if not st.session_state.messages:
        with st.container(key="starters"):
            st.markdown("### Start with a question")
            for items in (list(PROMPTS.items())[:2], list(PROMPTS.items())[2:]):
                for column, (label, question) in zip(st.columns(2), items):
                    column.button(label, on_click=queue_prompt, args=(question,), width="stretch")

    for turn in st.session_state.messages:
        display_turn(turn)

    entered = st.chat_input("Ask about products, delivery, or returns", max_chars=1000)
    question = (entered or st.session_state.pop("pending_question", "")).strip()
    if question:
        previous = st.session_state.messages[-1:] or [{}]
        previous_sources = [source["id"] for source in previous[0].get("sources", [])]
        user_turn = {"role": "user", "question": question}
        st.session_state.messages.append(user_turn)
        display_turn(user_turn)
        try:
            with st.spinner("Checking Northloop’s catalog and policies…"):
                from shopassist.chat import reply

                store, lock = resources(hosted)
                with lock:
                    select = None if mode == "Catalog search" else ranking(options[mode])
                    result = reply(store, question, select, previous_sources)
        except Exception:
            logging.exception("ShopAssist could not complete a chat turn")
            result = {"answer": "I couldn’t check the store records right now. Please try again.", "sources": []}
        st.session_state.messages.append({"role": "assistant", **result})
        st.rerun()


if __name__ == "__main__":
    main()
