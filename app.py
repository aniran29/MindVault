"""MindVault web GUI. Start with run_gui.bat or: py -3.12 -m streamlit run app.py"""
import os
import re

import streamlit as st

from brain import MindVault, MindVaultError, Turn, SUPPORTED_EXTS

st.set_page_config(page_title="MindVault", page_icon=":material/psychology:")


@st.cache_resource(show_spinner="Starting MindVault: loading models and indexing your notes...")
def get_vault():
    vault = MindVault(log=lambda msg: None)
    vault.sync()
    return vault


try:
    vault = get_vault()
except MindVaultError as e:
    st.error(f"Error: {e}")
    if st.button("Retry"):
        st.rerun()
    st.stop()

ss = st.session_state
ss.setdefault("history", [])
ss.setdefault("model", vault.model)
ss.setdefault("upload_key", 0)
if "flash" in ss:
    st.toast(ss.pop("flash"))


def reindex(label):
    with st.spinner(label):
        stats = vault.sync()
    parts = []
    if stats.added:
        parts.append(f"added {stats.added}")
    if stats.removed:
        parts.append(f"removed {stats.removed}")
    ss.flash = f"Index updated: {', '.join(parts)} chunk(s)." if parts else "Index is already up to date."


# === Sidebar ===
with st.sidebar:
    st.header("MindVault")

    models = vault.models
    if models:
        ss.model = st.selectbox("Model", models,
                                index=models.index(ss.model) if ss.model in models else models.index(vault.model))
    else:
        ss.model = None
        st.warning("No models installed in Ollama. Run `ollama pull llama3.1`, then press Refresh models.")
    if st.button("Refresh models", width="stretch", help="Pick up models pulled or removed in Ollama"):
        try:
            vault.refresh_models()
        except Exception as e:
            ss.flash = f"Could not refresh models: {e}"
        st.rerun()

    st.subheader("Add documents")
    uploads = st.file_uploader(
        "Notes (.txt) or PDFs",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTS],
        accept_multiple_files=True,
        key=f"uploader_{ss.upload_key}",
    )
    clashes = [os.path.basename(up.name) for up in uploads or []
               if os.path.exists(os.path.join(vault.data_dir, os.path.basename(up.name)))]
    replace_ok = True
    if clashes:
        st.warning("Already in your data folder: " + ", ".join(clashes))
        replace_ok = st.checkbox("Replace the existing file(s)")
    if uploads and st.button("Add to MindVault", type="primary", width="stretch", disabled=not replace_ok):
        os.makedirs(vault.data_dir, exist_ok=True)
        for up in uploads:
            name = os.path.basename(up.name)
            if os.path.splitext(name)[1].lower() in SUPPORTED_EXTS:
                with open(os.path.join(vault.data_dir, name), "wb") as f:
                    f.write(up.getbuffer())
        reindex(f"Indexing {len(uploads)} file(s)...")
        ss.upload_key += 1  # clears the uploader
        st.rerun()

    st.subheader("Your documents")
    counts = vault.chunk_counts()
    if counts:
        for fname in sorted(counts):
            st.markdown(f"- `{fname}`: {counts[fname]} chunk(s)")
    else:
        st.caption("Nothing indexed yet. Add files above or drop them into the data folder.")
    if vault.unreadable:
        st.warning("No text could be read from: " + ", ".join(vault.unreadable)
                   + ". Scanned PDFs need OCR first; empty or damaged files are skipped.")

    col1, col2 = st.columns(2)
    if col1.button("Re-index", width="stretch",
                   help="Pick up files added, edited or removed in the data folder"):
        reindex("Re-indexing data folder...")
        st.rerun()
    if col2.button("Clear chat", width="stretch"):
        ss.history = []
        st.rerun()

    st.caption(f"Embeddings on {vault.device.upper()} · Data folder: `{vault.data_dir}`")


# === Chat ===
def plain(text):
    """Escape Markdown so note text is shown literally (a '# heading' line stays a line)."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|>~<$])", r"\\\1", text)


def render_sources(sources):
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for s in sources:
                st.markdown(f"**{plain(s.file)}** · relevance {s.score:.2f}")
                st.caption(plain(s.text[:500]) + ("..." if len(s.text) > 500 else ""))
    else:
        st.caption("No matching notes found; answered from general knowledge.")


st.title("Ask your brain")

for turn in ss.history:
    with st.chat_message(turn.role):
        st.markdown(turn.content)
        if turn.role == "assistant":
            render_sources(turn.sources)

query = st.chat_input("Ask about your notes, or anything else..." if ss.model else "Install an Ollama model to chat",
                      disabled=not ss.model)
if query:
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your notes..."):
                sources = vault.retrieve(query, ss.history)
        except Exception as e:
            st.error(f"Retrieval error: {e}")
            sources = []
        try:
            answer = st.write_stream(vault.stream_answer(query, sources, ss.history, model=ss.model))
        except Exception as e:
            st.error(f"Error: {e}")
            answer = ""
        render_sources(sources)

    if answer:
        ss.history += [Turn("user", query), Turn("assistant", answer, sources)]
