# MindVault

[![tests](https://github.com/aniran29/MindVault/actions/workflows/tests.yml/badge.svg)](https://github.com/aniran29/MindVault/actions/workflows/tests.yml)

An offline, private **Second Brain** and local **Retrieval-Augmented Generation (RAG)** assistant powered by Llama 3.1, ChromaDB, HuggingFace embeddings, and Ollama.

![MindVault answering a question from local notes, with the matched sources expanded](docs/screenshot.jpg)

---

## Overview

MindVault lets you index your personal notes (`.txt`) and PDF documents (`.pdf`) and ask natural language questions about them completely offline. Your data never leaves your device.

- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (uses CUDA when available, otherwise CPU).
- **Vector Database**: `ChromaDB` (stored locally in `./embeddings`).
- **RAG**: ChromaDB similarity search over the embedded chunks; `LlamaIndex` wrappers for the embedding model and Ollama.
- **Local LLM Engine**: `Ollama` running `llama3.1` locally with NVIDIA RTX GPU acceleration.
- **Document Extractors**: `PyMuPDF` (`fitz`) for PDF text chunking, native UTF-8 reader for text files.

---

## Project Structure

```
MindVault-main/
├── data/                  # Place your .txt notes and .pdf documents here
│   └── my_notes.txt       # Your personal notes file
├── embeddings/            # Local ChromaDB persistent vector database (auto-generated)
├── .streamlit/config.toml # GUI settings (local-only, no usage stats)
├── brain.py               # Core RAG pipeline: indexing, retrieval, answers
├── app.py                 # Web GUI (Streamlit)
├── main.py                # Terminal app
├── run_gui.bat            # One-click launcher for the GUI
├── run_brain.bat          # One-click launcher for the terminal app
├── tests/                 # pytest suite (no Ollama or model download needed)
├── docs/                  # README assets
├── requirements.txt       # Python package dependencies
├── requirements-dev.txt   # + test dependencies
└── README.md              # Project documentation
```

---

## Setup

1. Install [Ollama](https://ollama.com) and pull a model: `ollama pull llama3.1`
2. (Optional, for GPU embeddings) install CUDA-enabled PyTorch first:
   `py -3.12 -m pip install torch --index-url https://download.pytorch.org/whl/cu121`
3. Install the Python dependencies: `py -3.12 -m pip install -r requirements.txt`

---

## How to Run

### Option 1: Web GUI (recommended)
Double-click `run_gui.bat`, or run:
```cmd
py -3.12 -m streamlit run app.py
```
from the project folder. It starts Ollama if needed and opens MindVault at http://localhost:8501.
The GUI is only reachable from this computer.

In the GUI you can:
- Chat with your notes; answers stream in and follow-up questions keep the conversation context.
- Expand **Sources** under an answer to see which notes it used and how relevant they were.
- Upload `.txt` / `.pdf` files from the sidebar, or press **Re-index** after changing the `data/` folder.
- Switch between any models installed in Ollama.

### Option 2: Terminal
Double-click `run_brain.bat`, or with Ollama running (`ollama serve`):
```cmd
py -3.12 main.py
```

---

## How to Use

1. **Add Documents**: Drop any `.pdf` or `.txt` files into the `data/` folder.
2. **Start MindVault**: Run `run_brain.bat`. On startup, new or edited chunks are embedded and chunks from removed or changed files are dropped from ChromaDB.
3. **Ask Questions**:
   - For specific questions about your notes, MindVault retrieves the relevant sections from ChromaDB and synthesizes an answer using Llama 3.1.
   - For general questions or queries without matching notes, MindVault falls back to the local LLM's knowledge base with real-time streaming output.
4. **Exit**: Type `exit` or `quit` to exit the CLI loop.

---

## Design Notes

- **Incremental indexing**: each chunk's ID is a hash of its file name and text, so a restart or
  **Re-index** embeds only new or edited text and deletes chunks whose text is gone.
- **Chunk size**: `all-MiniLM-L6-v2` reads at most 256 word pieces and silently drops the rest, so
  chunks are capped at 180 words (30-word overlap for long text).
- **Notes splitting**: each list item is its own chunk and wrapped prose lines are rejoined.
  Headings are not chunks themselves; the nearest heading is prefixed to the chunks below it.
  Repeating the full heading path was tested and rejected: a document title on every chunk made
  them all look alike to the embedding model.
- **Relevance cutoff**: chunks scoring below 0.2 (`exp(-squared L2 distance)`) are ignored; with
  none left, the question goes to the LLM as a general-knowledge question.
- **Follow-ups**: questions are also searched together with the previous question, but those
  results only fill free slots and never displace direct matches.

---

## Testing

```cmd
py -3.12 -m pip install -r requirements-dev.txt
py -3.12 -m pytest
```

The suite covers chunking, incremental indexing (including PDFs and unreadable files),
retrieval and follow-ups, model selection, and the Streamlit GUI (via Streamlit's `AppTest`).
It uses a small fake embedding model and never contacts Ollama, so it runs in seconds.
GitHub Actions runs it on Ubuntu and Windows for every push and pull request.
