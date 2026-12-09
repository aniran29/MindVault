# MindVault

An offline, private **Second Brain** and local **Retrieval-Augmented Generation (RAG)** assistant powered by Llama 3.1, ChromaDB, HuggingFace embeddings, and Ollama.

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
├── requirements.txt       # Python package dependencies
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
