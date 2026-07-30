"""Streamlit front end for Graph_RAG. Talks to the API over HTTP; imports no graph_rag.

    ./scripts/run_ui.sh          # http://localhost:8501

The one thing to understand before editing: **Streamlit re-runs this entire script from
the top on every interaction.** That has three consequences the code below is shaped
around.

1. A stream may only be consumed when there is a *pending* question. Everything already
   answered is re-rendered from `st.session_state.messages`, never re-streamed -- otherwise
   clicking anything would replay the last answer token by token.
2. The HTTP client is `@st.cache_resource`, so connections survive reruns.
   `cache_resource` and not `cache_data`: it is a non-serialisable singleton.
3. Any state that must outlive a rerun goes in `st.session_state`. Local variables do not.
"""

from __future__ import annotations

import time
from typing import Any

import streamlit as st

from ui.api_client import ApiClient, ApiClientError

st.set_page_config(page_title="Graph_RAG", page_icon="📄", layout="wide")


@st.cache_resource
def get_client() -> ApiClient:
    """One HTTP client for the process, reused across reruns."""
    return ApiClient()


def init_state() -> None:
    defaults: dict[str, Any] = {
        "session_id": None,
        "messages": [],  # [{role, content, sources, citations, ...}]
        "pending": None,  # the question awaiting a streamed answer
        "document_id": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def start_new_chat() -> None:
    st.session_state.session_id = None
    st.session_state.messages = []
    st.session_state.pending = None


def load_session(session_id: int) -> None:
    """Replace the visible transcript with a stored session."""
    client = get_client()
    try:
        detail = client.get_session(session_id)
    except ApiClientError as exc:
        if exc.code == "chat_session_not_found":
            start_new_chat()
            st.warning("That conversation no longer exists.")
            return
        raise

    st.session_state.session_id = session_id
    st.session_state.document_id = detail.get("document_id")
    st.session_state.pending = None
    st.session_state.messages = [
        {
            "role": message["role"],
            "content": message["content"],
            "sources": message.get("sources") or [],
            "citations": [],
            "abstained": message.get("abstained", False),
            "usage": {
                "model": message.get("model"),
                "prompt_tokens": message.get("prompt_tokens"),
                "completion_tokens": message.get("completion_tokens"),
                "duration_ms": message.get("duration_ms"),
            },
        }
        for message in detail.get("messages", [])
    ]


# --- rendering ---------------------------------------------------------------


def format_page(source: dict[str, Any]) -> str:
    """Show a page number only when it is real.

    `page_source` exists so a UI never prints "p. 7" for a guess: `provenance` matched a
    docling.json item, `inferred` was carried from the enclosing section, and `unknown`
    means the format has no pages at all.
    """
    page, origin = source.get("page_no"), source.get("page_source")
    if page is None or origin == "unknown":
        return ""
    return f" · p. {page}" + (" (inferred)" if origin == "inferred" else "")


def render_sources(sources: list[dict[str, Any]], *, cited_only: bool = False) -> None:
    if not sources:
        return

    shown = [s for s in sources if s.get("cited")] if cited_only else sources
    if not shown:
        return

    cited_count = sum(1 for s in sources if s.get("cited"))
    label = f"Sources · {cited_count} cited of {len(sources)} retrieved"
    with st.expander(label, expanded=False):
        for source in shown:
            mark = "✅" if source.get("cited") else "○"
            heading = source.get("heading_path") or "(no heading)"
            extra = ""
            if source.get("expanded_chunk_ids"):
                extra += f" · +{len(source['expanded_chunk_ids'])} adjacent"
            if source.get("truncated"):
                extra += " · truncated to fit"
            st.markdown(
                f"{mark} **[{source['marker']}] {source['original_filename']}**"
                f"{format_page(source)} — {heading}"
                f"  \n`score {source['score']:.3f}`{extra}"
            )


def render_message(message: dict[str, Any]) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] != "assistant":
            return

        if message.get("abstained"):
            st.caption("No sufficiently relevant passage was found, so the model was not asked.")
        render_sources(message.get("sources") or [])

        invalid = message.get("invalid_citations") or []
        if invalid:
            # Worth surfacing rather than hiding: it is the signal that this model is
            # ignoring the citation rule, and the fix is a different CHAT_MODEL.
            st.caption(f"⚠️ the model cited {invalid}, which was never offered to it")

        usage = message.get("usage") or {}
        if usage.get("model"):
            parts = [usage["model"]]
            if usage.get("prompt_tokens"):
                parts.append(f"{usage['prompt_tokens']} prompt tokens")
            if usage.get("completion_tokens"):
                parts.append(f"{usage['completion_tokens']} generated")
            if usage.get("duration_ms"):
                parts.append(f"{usage['duration_ms'] / 1000:.1f}s")
            st.caption(" · ".join(parts))


# --- sidebar ----------------------------------------------------------------


def render_health(client: ApiClient) -> dict[str, Any] | None:
    try:
        report = client.health()
    except ApiClientError as exc:
        st.error(f"API unreachable: {exc.message}")
        st.caption("Start it with `./scripts/run_dev.sh`.")
        return None

    ollama = report.get("ollama") or {}
    if not ollama.get("reachable"):
        # Deliberately a warning, not an error: uploading and searching still work.
        st.warning("Ollama is not reachable — you can still upload and search.")
        if ollama.get("hint"):
            st.caption(ollama["hint"])
    elif ollama.get("model_available") is False:
        st.warning(f"Model `{ollama.get('model')}` is not pulled.")
        st.caption(ollama.get("hint") or "")
    else:
        st.success(f"Ollama ready · `{ollama.get('model')}`")
        if ollama.get("num_ctx_exceeds_model"):
            st.caption(f"⚠️ {ollama.get('hint')}")

    if not report.get("database"):
        st.error("The API cannot reach Postgres.")

    return report


def render_upload(client: ApiClient) -> None:
    """Upload and poll, so the whole pipeline is demoable from one screen."""
    uploaded = st.file_uploader(
        "Add a document",
        type=[
            "pdf", "docx", "xlsx", "pptx", "png", "jpg", "jpeg", "tiff", "bmp", "webp",
            "gif", "html", "md", "txt", "csv", "vtt", "srt", "json", "ndjson", "yaml",
        ],
        label_visibility="collapsed",
    )
    if uploaded is None:
        return

    if st.button("Ingest", use_container_width=True):
        try:
            accepted = client.upload(uploaded.name, uploaded.getvalue(), uploaded.type)
        except ApiClientError as exc:
            st.error(f"{exc.code}: {exc.message}")
            return

        if accepted.get("deduplicated"):
            st.info("Already indexed — identical content, so nothing was re-parsed.")
            return

        job_id = accepted["job_id"]
        status = st.empty()
        with st.spinner("Parsing, chunking and embedding…"):
            for _ in range(300):  # ~5 minutes; a big PDF with OCR is genuinely slow
                job = client.get_job(job_id)
                state = job["status"]
                status.caption(f"job {job_id}: {state}")
                if state in {"succeeded", "skipped", "failed"}:
                    break
                time.sleep(1.0)

        if job["status"] == "succeeded":
            st.success(f"Indexed · {job.get('chunk_count') or 0} chunks")
            st.cache_data.clear()
        elif job["status"] == "skipped":
            st.info(f"Skipped: {job.get('error_code')}")
        else:
            st.error(f"Failed: {job.get('error_code')} — {job.get('error_detail') or ''}")


@st.cache_data(ttl=30)
def cached_documents() -> list[dict[str, Any]]:
    """Cached briefly so the picker does not re-query on every keystroke."""
    return get_client().list_documents()


def render_sidebar(client: ApiClient) -> None:
    with st.sidebar:
        st.markdown("### Graph_RAG")
        render_health(client)

        st.divider()
        if st.button("New chat", use_container_width=True, type="primary"):
            start_new_chat()
            st.rerun()

        try:
            documents = cached_documents()
        except ApiClientError:
            documents = []

        if documents:
            labels = {None: "All documents"}
            labels.update(
                {
                    document["id"]: f"{document['original_filename']} "
                    f"({document.get('chunk_count') or 0} chunks)"
                    for document in documents
                }
            )
            options = list(labels)
            current = st.session_state.document_id
            st.session_state.document_id = st.selectbox(
                "Search within",
                options,
                index=options.index(current) if current in options else 0,
                format_func=lambda key: labels[key],
            )

        st.divider()
        with st.expander("Add a document", expanded=not documents):
            render_upload(client)

        st.divider()
        st.caption("Conversations")
        try:
            sessions = client.list_sessions(limit=25).get("sessions", [])
        except ApiClientError:
            sessions = []

        if not sessions:
            st.caption("_none yet_")

        for session in sessions:
            active = session["id"] == st.session_state.session_id
            title = session.get("title") or f"session {session['id']}"
            columns = st.columns([5, 1])
            if columns[0].button(
                ("• " if active else "") + title[:38],
                key=f"open-{session['id']}",
                use_container_width=True,
            ):
                load_session(session["id"])
                st.rerun()
            if columns[1].button("✕", key=f"del-{session['id']}"):
                client.delete_session(session["id"])
                if active:
                    start_new_chat()
                st.rerun()


# --- the streaming turn ------------------------------------------------------


def stream_answer(client: ApiClient, question: str) -> None:
    """Render one streamed answer, then store it in `st.session_state.messages`.

    The `meta` frame arrives before generation starts, so the sources render while the
    first token -- which on a CPU model may be 30 seconds away -- is still being computed.
    """
    with st.chat_message("assistant"):
        meta_slot = st.empty()
        text_slot = st.empty()
        pieces: list[str] = []
        meta: dict[str, Any] = {}
        done: dict[str, Any] = {}
        failure: dict[str, Any] | None = None

        try:
            with client.stream(
                question,
                session_id=st.session_state.session_id,
                document_id=st.session_state.document_id,
            ) as events:
                for event in events:
                    if event.name == "meta":
                        meta = event.data
                        st.session_state.session_id = meta.get("session_id")
                        with meta_slot.container():
                            if meta.get("abstained"):
                                st.caption("No relevant passage found — not asking the model.")
                            else:
                                render_sources(meta.get("sources") or [])
                    elif event.name == "token":
                        pieces.append(event.data["text"])
                        # A cursor, so a slow first token does not look like a hang.
                        text_slot.markdown("".join(pieces) + "▌")
                    elif event.name == "error":
                        failure = event.data.get("error") or {}
                    elif event.name == "done":
                        done = event.data
        except ApiClientError as exc:
            failure = {"code": exc.code, "message": exc.message}

        answer = "".join(pieces)
        text_slot.markdown(answer or "_no answer_")

        if failure:
            st.error(f"{failure.get('code')}: {failure.get('message')}")

    if not answer and failure:
        # Nothing to store: the turn produced no text at all.
        return

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": meta.get("sources") or [],
            "citations": done.get("citations") or [],
            "invalid_citations": done.get("invalid_citations") or [],
            "abstained": bool(meta.get("abstained") or done.get("abstained")),
            "usage": done.get("usage") or {},
        }
    )


# --- main -------------------------------------------------------------------


def main() -> None:
    init_state()
    client = get_client()
    render_sidebar(client)

    st.title("Ask your documents")
    st.caption(
        "Answers come only from the indexed chunks, with citations back to the file, "
        "heading and page."
    )

    for message in st.session_state.messages:
        render_message(message)

    # A pending question is streamed exactly once. On the rerun that follows, it has
    # moved into `messages` and is re-rendered rather than re-streamed.
    if st.session_state.pending:
        question = st.session_state.pending
        st.session_state.pending = None
        stream_answer(client, question)
        st.rerun()

    if question := st.chat_input("Ask a question about your documents…"):
        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.pending = question
        st.rerun()


main()
