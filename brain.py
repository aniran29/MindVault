"""MindVault core: document indexing, retrieval and answer generation.

Shared by the terminal app (main.py) and the web GUI (app.py).
"""
import os
import sys
import time
import hashlib
import subprocess
import warnings
from dataclasses import dataclass, field

# Suppress noisy warnings and telemetry (must be set before importing chromadb / HF libs)
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=UserWarning)

import requests

try:
    import pymupdf as fitz
except ImportError:
    import fitz

import torch

try:
    import chromadb.telemetry.product.posthog as _posthog
    _posthog.Posthog.capture = lambda *a, **k: None
except Exception:
    pass

import chromadb
from chromadb.config import Settings
from llama_index.core import VectorStoreIndex
from llama_index.core.llms import ChatMessage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
EMBEDDINGS_DIR = os.path.join(BASE_DIR, "embeddings")
SUPPORTED_EXTS = (".txt", ".pdf")

OLLAMA_URL = "http://localhost:11434"
COLLECTION_NAME = "my-second-brain"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
PREFERRED_MODELS = ["llama3.1", "llama3", "mistral"]

# all-MiniLM-L6-v2 truncates input at 256 word pieces, so chunks must stay well below that
# or their tails are silently dropped from the embedding.
CHUNK_WORDS = 180
CHUNK_OVERLAP = 30
TOP_K = 3
# Retrieved chunks scoring below this are treated as unrelated (score = exp(-squared L2)).
SIMILARITY_CUTOFF = 0.2
# Earlier chat turns sent to the LLM along with the current question.
HISTORY_TURNS = 6

SYSTEM_PROMPT = (
    "You are MindVault, a private offline assistant that answers questions using the "
    "user's personal notes and documents."
)
CONTEXT_PROMPT = (
    SYSTEM_PROMPT + "\n\nRelevant excerpts from the user's notes:\n{context}\n\n"
    "Answer using these excerpts where they are relevant. If they do not contain the "
    "answer, say so briefly and then answer from general knowledge."
)


class MindVaultError(RuntimeError):
    """A setup problem the user has to fix (Ollama missing, no models, ...)."""


# === Ollama helpers ===
def is_ollama_running():
    try:
        return requests.get(OLLAMA_URL, timeout=2).status_code == 200
    except requests.exceptions.RequestException:
        return False


def ensure_ollama(log=print):
    if is_ollama_running():
        return
    log("Starting Ollama server...")
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=flags)
    except FileNotFoundError:
        raise MindVaultError("'ollama' was not found on PATH. Install it from https://ollama.com and retry.")
    for _ in range(15):
        time.sleep(1)
        if is_ollama_running():
            return
    raise MindVaultError("Failed to start Ollama. Is it installed correctly?")


def list_ollama_models():
    try:
        res = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        res.raise_for_status()
        return [m.get("name", "") for m in res.json().get("models", []) if m.get("name")]
    except (requests.exceptions.RequestException, ValueError) as e:
        raise MindVaultError(f"Could not list Ollama models: {e}")


def pick_default_model(models):
    if not models:
        raise MindVaultError("No Ollama models installed. Run: ollama pull llama3.1")
    for pref in PREFERRED_MODELS:
        for m in models:
            if m == pref or m.split(":")[0] == pref:
                return m
    return models[0]


# === Document loading ===
def chunk_text(text, chunk_size=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if len(chunk) > 30:
            chunks.append(chunk)
        if i + chunk_size >= len(words):
            break
    return chunks


def load_txt(path):
    """Each non-empty line is a note; long lines are split into chunks."""
    chunks = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if len(line.split()) > CHUNK_WORDS:
                chunks.extend(chunk_text(line))
            else:
                chunks.append(line)
    return chunks


def load_pdf(path):
    with fitz.open(path) as doc:
        text = "\n".join(page.get_text() for page in doc)
    return chunk_text(text)


def list_data_files(folder=DATA_DIR):
    os.makedirs(folder, exist_ok=True)
    return [f for f in sorted(os.listdir(folder))
            if os.path.isfile(os.path.join(folder, f)) and os.path.splitext(f)[1].lower() in SUPPORTED_EXTS]


def load_documents(folder=DATA_DIR, log=print, unreadable=None):
    """Returns {chunk_id: (text, source_filename)}.

    Files that fail to load or contain no extractable text (e.g. scanned PDFs)
    are appended to `unreadable` when given.
    """
    docs = {}
    for fname in list_data_files(folder):
        path = os.path.join(folder, fname)
        try:
            chunks = load_txt(path) if fname.lower().endswith(".txt") else load_pdf(path)
        except Exception as e:
            log(f"Warning: Could not process {fname}: {e}")
            if unreadable is not None:
                unreadable.append(fname)
            continue
        if not chunks:
            log(f"Warning: No text found in {fname} (scanned or empty file?)")
            if unreadable is not None:
                unreadable.append(fname)
            continue
        for chunk in chunks:
            # Content-addressed IDs: unchanged chunks are never re-embedded,
            # edited or removed ones are detected and replaced.
            cid = hashlib.sha1(f"{fname}\0{chunk}".encode("utf-8")).hexdigest()
            docs[cid] = (chunk, fname)
    return docs


@dataclass
class SyncStats:
    added: int = 0
    removed: int = 0
    total: int = 0
    unreadable: list = field(default_factory=list)


@dataclass
class Source:
    file: str
    text: str
    score: float


@dataclass
class Turn:
    role: str  # "user" or "assistant"
    content: str
    sources: list = field(default_factory=list)


class MindVault:
    def __init__(self, model=None, log=print):
        self.log = log
        ensure_ollama(log)
        self.models = list_ollama_models()
        self.model = model if model in self.models else pick_default_model(self.models)
        self._llms = {}

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME, device=self.device)

        os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
        client = chromadb.PersistentClient(path=EMBEDDINGS_DIR, settings=Settings(anonymized_telemetry=False))
        self.collection = client.get_or_create_collection(name=COLLECTION_NAME)
        vector_store = ChromaVectorStore(chroma_collection=self.collection)
        index = VectorStoreIndex.from_vector_store(vector_store, embed_model=self.embed_model)
        self.retriever = index.as_retriever(similarity_top_k=TOP_K)

    # --- models ---
    def llm(self, model=None):
        name = model or self.model
        if name not in self._llms:
            self._llms[name] = Ollama(model=name, base_url=OLLAMA_URL, request_timeout=120.0, context_window=4096)
        return self._llms[name]

    def refresh_models(self):
        self.models = list_ollama_models()
        return self.models

    # --- indexing ---
    def sync(self):
        unreadable = []
        docs = load_documents(log=self.log, unreadable=unreadable)
        existing = set(self.collection.get(include=[])["ids"])
        stale = [cid for cid in existing if cid not in docs]
        new_ids = [cid for cid in docs if cid not in existing]

        if stale:
            self.collection.delete(ids=stale)
        if new_ids:
            texts = [docs[cid][0] for cid in new_ids]
            embeddings = self.embed_model.get_text_embedding_batch(texts)
            batch = 1000
            for start in range(0, len(new_ids), batch):
                end = start + batch
                self.collection.add(
                    ids=new_ids[start:end],
                    documents=texts[start:end],
                    embeddings=embeddings[start:end],
                    metadatas=[{"source": docs[cid][1]} for cid in new_ids[start:end]],
                )
        return SyncStats(added=len(new_ids), removed=len(stale), total=self.collection.count(),
                         unreadable=unreadable)

    def chunk_counts(self):
        counts = {}
        for meta in self.collection.get(include=["metadatas"])["metadatas"]:
            src = (meta or {}).get("source", "?")
            counts[src] = counts.get(src, 0) + 1
        return counts

    # --- answering ---
    def retrieve(self, query, history=()):
        """Search the notes. With chat history, the previous question is also used so
        follow-ups like "what does it use?" still find the right notes."""
        if self.collection.count() == 0:
            return []
        searches = [query]
        last_user = next((t.content for t in reversed(list(history)) if t.role == "user"), None)
        if last_user:
            searches.append(f"{last_user} {query}")
        # Hits for the question as typed come first; the history-augmented search
        # only fills remaining slots, so it can add context but never displace them.
        results, seen = [], set()
        for text in searches:
            for n in sorted(self.retriever.retrieve(text), key=lambda n: n.score or 0.0, reverse=True):
                score = n.score or 0.0
                key = n.node.node_id
                if score >= SIMILARITY_CUTOFF and key not in seen and len(results) < TOP_K:
                    seen.add(key)
                    results.append(Source(file=n.node.metadata.get("source", "?"),
                                          text=n.node.get_content(), score=score))
        return results

    def stream_answer(self, query, sources, history=(), model=None):
        """Yields answer text pieces. `history` is a sequence of earlier Turns."""
        if sources:
            context = "\n".join(f"[{i}] ({s.file}) {s.text}" for i, s in enumerate(sources, 1))
            system = CONTEXT_PROMPT.format(context=context)
        else:
            system = SYSTEM_PROMPT
        messages = [ChatMessage(role="system", content=system)]
        for turn in list(history)[-HISTORY_TURNS:]:
            messages.append(ChatMessage(role=turn.role, content=turn.content))
        messages.append(ChatMessage(role="user", content=query))

        for chunk in self.llm(model).stream_chat(messages):
            if chunk.delta:
                yield chunk.delta


def configure_utf8_output():
    # Windows consoles and redirected output default to cp1252, which cannot print emoji.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
