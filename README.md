# MindVault 🧠

An offline, private **Second Brain** and local **Retrieval-Augmented Generation (RAG)** assistant powered by Llama 3.1, ChromaDB, HuggingFace embeddings, and Ollama.

---

## 🚀 Overview

MindVault lets you index your personal notes (`.txt`) and PDF documents (`.pdf`) and ask natural language questions about them completely offline. Your data never leaves your device.

- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (uses CUDA when available, otherwise CPU).
- **Vector Database**: `ChromaDB` (stored locally in `./embeddings`).
- **RAG & Indexing**: `LlamaIndex` (`VectorStoreIndex` with `ChromaVectorStore`).
- **Local LLM Engine**: `Ollama` running `llama3.1` locally with NVIDIA RTX GPU acceleration.
- **Document Extractors**: `PyMuPDF` (`fitz`) for PDF text chunking, native UTF-8 reader for text files.

---

## 📁 Project Structure

```
MindVault-main/
├── data/                  # Place your .txt notes and .pdf documents here
│   └── my_notes.txt       # Your personal notes file
├── embeddings/            # Local ChromaDB persistent vector database (auto-generated)
├── main.py                # Main CLI application and RAG pipeline
├── run_brain.bat          # One-click launcher script for Windows
├── requirements.txt       # Python package dependencies
└── README.md              # Project documentation
```

---

## 🛠 Setup

1. Install [Ollama](https://ollama.com) and pull a model: `ollama pull llama3.1`
2. (Optional, for GPU embeddings) install CUDA-enabled PyTorch first:
   `py -3.12 -m pip install torch --index-url https://download.pytorch.org/whl/cu121`
3. Install the Python dependencies: `py -3.12 -m pip install -r requirements.txt`

---

## ⚡ How to Run

### Option 1: One-Click Windows Launcher
Double-click `run_brain.bat` or run:
```cmd
run_brain.bat
```
This automatically starts the Ollama background server if needed and launches MindVault using Python 3.12.

### Option 2: Python Command Line
Ensure Ollama is running:
```cmd
ollama serve
```
Then run:
```cmd
py -3.12 main.py
```

---

## 💡 How to Use

1. **Add Documents**: Drop any `.pdf` or `.txt` files into the `data/` folder.
2. **Start MindVault**: Run `run_brain.bat`. On startup, new or edited chunks are embedded and chunks from removed or changed files are dropped from ChromaDB.
3. **Ask Questions**:
   - For specific questions about your notes, MindVault retrieves the relevant sections from ChromaDB and synthesizes an answer using Llama 3.1.
   - For general questions or queries without matching notes, MindVault falls back to the local LLM's knowledge base with real-time streaming output.
4. **Exit**: Type `exit` or `quit` to exit the CLI loop.
