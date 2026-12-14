import os
import streamlit as st
from dotenv import load_dotenv
from app.embedding_generator import LOCAL
from app.llm import request
from app.pipeline import ingest, ask
from app.vector_store import sources, remove_source

load_dotenv()
st.set_page_config(page_title="FileRAG", page_icon="📚")
s = st.session_state
s.setdefault("history", [])
s.setdefault("epoch", 0)


def reset_scope(names):
    s.history = []
    s.epoch += 1
    s.next_scope = names
    st.rerun()


def display(answer, hits, model):
    with st.chat_message("assistant"):
        st.caption(model)
        st.text(answer)
        if hits:
            with st.expander(f"Inspect {len(hits)} retrieved passages"):
                for i, h in enumerate(hits, 1):
                    page = f" · page {h['page']}" if h["page"] else ""
                    st.text(f"[{i}] {h['source']}{page} · passage {h['seq']}")
                    st.code(h["content"], language=None, wrap_lines=True)


with st.sidebar:
    st.header("Answer settings")
    provider = st.radio("Provider", ["Groq", "Ollama"], horizontal=True)
    key = ""
    if provider == "Groq":
        key = os.getenv("GROQ_API_KEY", "") or st.text_input("Groq API key", type="password")
        choices = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
        st.caption("Groq receives your question and retrieved passages when you ask.")
    else:
        if st.button("Detect installed models"):
            try:
                s.models = [m["name"] for m in request("/api/tags", timeout=5)["models"]
                            if "embed" not in m["name"].lower()]
            except ValueError as error:
                st.error(str(error))
        choices = s.get("models") or ["llama3.2:3b", "llama3.2:1b"]
        st.caption("Uses your configured Ollama server.")
    model = st.selectbox("Chat model", choices + ["Custom"], key=provider)
    if model == "Custom":
        model = st.text_input("Model ID", key=provider+"id").strip()
    k = st.slider("Passages per question", 1, 8, 4)
    st.divider()
    st.subheader("Index new files")
    encoder = st.selectbox("Retrieval mode", [LOCAL, os.getenv("EMBED_MODEL") or "nomic-embed-text"],
                           format_func=lambda v: v if v == LOCAL else "Ollama hybrid · " + v)
    st.caption("Local term counts match words offline. Hybrid search also compares meaning and requires Ollama.")
    if st.button("Clear chat"):
        s.history = []

st.title("Ask your documents")
st.caption("Files stay indexed on this computer. Each question is answered independently.")
if "notice" in s:
    st.info(s.pop("notice"))
docs = sources()
with st.expander("Upload documents", expanded=not docs):
    files = st.file_uploader("PDF, DOCX, TXT or Markdown · 20 MB each",
                             type=["pdf","docx","txt","md","markdown"],
                             accept_multiple_files=True, key=f"upload{s.epoch}")
    existing = {r["source"] for r in docs}
    names = [f.name for f in files]
    ok = len(names) == len(set(names))
    if not ok:
        st.warning("Choose distinct filenames.")
    if existing.intersection(names):
        ok = st.checkbox("Replace existing files with matching names") and ok
    if st.button("Index files", type="primary", disabled=not files or not ok):
        indexed, notes = [], []
        for f in files:
            try:
                with st.spinner(f"Indexing {f.name}"):
                    n, skipped = ingest(f.name, f.getvalue(), encoder)
                indexed.append(f.name)
                notes.append(f"{f.name} · {n} passages · {skipped} empty pages skipped")
            except Exception as error:
                notes.append(f"{f.name} failed — {error}")
        s.notice = "\n\n".join(notes)
        reset_scope(indexed)
if not docs:
    st.info("Upload a file and select Index files to start.")
    st.stop()
options = [r["source"] for r in docs]
if "next_scope" in s:
    s.scope = s.pop("next_scope")
elif "scope" not in s:
    s.scope = options if len(options) == 1 else []
selected = st.multiselect("Search these documents", options, key="scope")
if s.get("previous") != selected:
    s.history = []
    s.previous = selected.copy()
with st.expander("Manage saved documents"):
    for row in docs:
        st.text(f"{row['source']} · {row['n']} passages · {row['encoder']}")
    target = st.selectbox("Remove from disk", options)
    if st.checkbox("Confirm removal", key="confirm"+target) and st.button("Delete index"):
        remove_source(target)
        reset_scope([x for x in selected if x != target])
for q, answer, hits, label in s.history:
    st.chat_message("user").text(q)
    display(answer, hits, label)
ready = bool(selected and model and (provider != "Groq" or key.strip()))
if not ready:
    st.info("Select documents and a model. Groq also requires an API key.")
q = st.chat_input("Ask about the selected documents", disabled=not ready, max_chars=1500)
if q and q.strip():
    st.chat_message("user").text(q)
    try:
        with st.spinner("Searching selected passages…"):
            answer, hits = ask(q, selected, provider, model, key, k)
        label = f"{provider} · {model}"
        s.history.append((q, answer, hits, label))
        display(answer, hits, label)
    except Exception as error:
        st.error(str(error))
