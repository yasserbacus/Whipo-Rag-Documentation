"""Browser front end: chat with the documents and upload new ones."""

import logging
import uuid

import anthropic
import streamlit as st
from langgraph.errors import GraphRecursionError

import agent
import ingest
import knowledge_base
from skills.cited_answer import cited_text


def _show(text: str, sources: list[str]) -> None:
    # Streamlit renders $...$ as math, which would garble amounts like "$5 to $10".
    st.markdown(text.replace("$", r"\$"))
    if sources:
        st.caption("  \n".join(source.replace("$", r"\$") for source in sources))


def _answer(question: str) -> tuple[str, list[str]]:
    with st.status("Searching the documents...") as status:
        try:
            for message in agent.ask(question, st.session_state.thread_id):
                for search in agent.tool_calls(message):
                    status.write(f"Searching: {search['input']['query']}")
        except (anthropic.APIError, GraphRecursionError):
            # Details go to the server log, not to whoever is using the page.
            logging.exception("Could not answer a question")
            st.session_state.thread_id = uuid.uuid4().hex
            status.update(label="Could not answer", state="error")
            return "Sorry, I couldn't answer that. Please try again.", []
        status.update(label="Searched the documents", state="complete")
    return cited_text(message["content"])


def chat_page() -> None:
    st.title("Ask the documents")
    if not knowledge_base.has_documents():
        st.info("Nothing is indexed yet. Add documents on the Upload documents page.")
        return
    state = st.session_state
    if st.sidebar.button("New conversation") or "thread_id" not in state:
        state.thread_id = uuid.uuid4().hex
        state.history = []
    for turn in state.history:
        with st.chat_message(turn["role"]):
            _show(turn["text"], turn["sources"])
    if question := st.chat_input("Ask a question about the documents"):
        with st.chat_message("user"):
            _show(question, [])
        with st.chat_message("assistant"):
            text, sources = _answer(question)
            _show(text, sources)
        state.history += [
            {"role": "user", "text": question, "sources": []},
            {"role": "assistant", "text": text, "sources": sources},
        ]


def upload_page() -> None:
    st.title("Upload documents")
    st.write(
        "PDF and HTML files are saved to the documents folder and indexed. "
        "Only new or changed files are processed."
    )
    uploads = st.file_uploader(
        "Documents", type=["pdf", "html"], accept_multiple_files=True
    )
    if uploads and st.button("Add to the knowledge base", type="primary"):
        rejected = [
            upload.name
            for upload in uploads
            if not ingest.save_upload(upload.name, upload.getvalue())
        ]
        if rejected:
            st.warning(f"Skipped unsupported files: {', '.join(rejected)}")
        with st.spinner("Indexing..."):
            st.success(ingest.run())


st.set_page_config(page_title="Document assistant")
st.navigation(
    [
        st.Page(chat_page, title="Chat", default=True),
        st.Page(upload_page, title="Upload documents"),
    ]
).run()
