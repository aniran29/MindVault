import os
import sys
import time
import hashlib
import threading
import subprocess
import warnings

# Suppress noisy warnings and telemetry (must be set before importing chromadb / HF libs)
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=UserWarning)

# Windows consoles and redirected output default to cp1252, which cannot print emoji.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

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
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
EMBEDDINGS_DIR = os.path.join(BASE_DIR, "embeddings")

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


# === Spinner (Animated Dots) ===
class Spinner:
    def __init__(self, label="Thinking"):
        self.label = label
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        count = 0
        while not self._stop.is_set():
            print(f"\r{self.label}{'.' * (count % 4)}   ", end="", flush=True)
            count += 1
            self._stop.wait(0.4)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        print("\r" + " " * 20 + "\r", end="", flush=True)
        return False


# === Ollama helpers ===
def is_ollama_running():
    try:
        return requests.get(OLLAMA_URL, timeout=2).status_code == 200
    except requests.exceptions.RequestException:
        return False


def ensure_ollama():
    if is_ollama_running():
        print("✅ Ollama is up and running.")
        return
    print("🔄 Starting Ollama server...")
    try:
        subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        sys.exit("❌ 'ollama' was not found on PATH. Install it from https://ollama.com and retry.")
    for _ in range(15):
        time.sleep(1)
        if is_ollama_running():
            print("✅ Ollama is up and running.")
            return
    sys.exit("❌ Failed to start Ollama. Is it installed correctly?")


def get_ollama_model():
    try:
        res = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        res.raise_for_status()
        models = [m.get("name", "") for m in res.json().get("models", [])]
    except (requests.exceptions.RequestException, ValueError) as e:
        sys.exit(f"❌ Could not list Ollama models: {e}")
    if not models:
        sys.exit("❌ No Ollama models installed. Run: ollama pull llama3.1")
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
        text = "".join(page.get_text() for page in doc)
    return chunk_text(text)


def load_documents(folder=DATA_DIR):
    """Returns {chunk_id: (text, source_filename)}."""
    os.makedirs(folder, exist_ok=True)
    docs = {}
    for fname in sorted(os.listdir(folder)):
        path = os.path.join(folder, fname)
        ext = os.path.splitext(fname)[1].lower()
        if not os.path.isfile(path) or ext not in (".txt", ".pdf"):
            continue
        try:
            chunks = load_txt(path) if ext == ".txt" else load_pdf(path)
        except Exception as e:
            print(f"⚠️ Warning: Could not process {fname}: {e}")
            continue
        for chunk in chunks:
            # Content-addressed IDs: unchanged chunks are never re-embedded,
            # edited or removed ones are detected and replaced.
            cid = hashlib.sha1(f"{fname}\0{chunk}".encode("utf-8")).hexdigest()
            docs[cid] = (chunk, fname)
    return docs


def sync_collection(collection, embed_model, docs):
    existing = set(collection.get(include=[])["ids"])
    stale = [cid for cid in existing if cid not in docs]
    new_ids = [cid for cid in docs if cid not in existing]

    if stale:
        collection.delete(ids=stale)
        print(f"🧹 Removed {len(stale)} outdated chunk(s) from ChromaDB.")

    if new_ids:
        print(f"📄 Embedding {len(new_ids)} new chunk(s)...")
        texts = [docs[cid][0] for cid in new_ids]
        embeddings = embed_model.get_text_embedding_batch(texts)
        batch = 1000
        for start in range(0, len(new_ids), batch):
            end = start + batch
            collection.add(
                ids=new_ids[start:end],
                documents=texts[start:end],
                embeddings=embeddings[start:end],
                metadatas=[{"source": docs[cid][1]} for cid in new_ids[start:end]],
            )
        print(f"✅ Added {len(new_ids)} new chunk(s) to ChromaDB.")
    elif not stale:
        print("✅ ChromaDB index is up-to-date.")


def stream_llm(llm, prompt):
    printed = False
    try:
        for chunk in llm.stream_complete(prompt):
            print(chunk.delta or "", end="", flush=True)
            printed = True
    except Exception as e:
        if printed:
            print(f"\n❌ Stream interrupted: {e}")
            return
        try:
            print(llm.complete(prompt).text, end="")
        except Exception as e2:
            print(f"❌ Error: {e2}")
    print("\n")


def main():
    ensure_ollama()

    selected_model = get_ollama_model()
    print(f"🤖 Using Ollama model: {selected_model}")
    llm = Ollama(model=selected_model, base_url=OLLAMA_URL, request_timeout=120.0, context_window=4096)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🔍 Embedding model running on: {device.upper()}")
    embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME, device=device)

    os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=EMBEDDINGS_DIR, settings=Settings(anonymized_telemetry=False))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    docs = load_documents()
    if not docs:
        print(f"ℹ️ No .txt or .pdf files found in {DATA_DIR}. Answers will come from the LLM alone.")
    sync_collection(collection, embed_model, docs)

    query_engine = None
    if collection.count() > 0:
        vector_store = ChromaVectorStore(chroma_collection=collection)
        index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
        query_engine = index.as_query_engine(
            llm=llm,
            similarity_top_k=TOP_K,
            node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=SIMILARITY_CUTOFF)],
        )

    print("\n🧠 MindVault is ready! Type 'exit' to quit.")

    while True:
        try:
            query = input("\nAsk your brain:\n> ").strip().strip('"').strip("'")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! 👋")
            break

        if query.lower() in ("exit", "quit"):
            print("Goodbye! 👋")
            break
        if not query:
            continue

        response = None
        text_resp = ""
        error = None
        if query_engine is not None:
            with Spinner():
                try:
                    response = query_engine.query(query)
                    text_resp = str(response).strip()
                except Exception as e:
                    error = e

        if error is not None:
            print(f"❌ Retrieval error: {error}")

        source_nodes = getattr(response, "source_nodes", None) or []
        has_answer = bool(text_resp) and "empty response" not in text_resp.lower()

        if source_nodes and has_answer:
            print("\n🔎 Matched Context:")
            for n in source_nodes[:TOP_K]:
                content = n.node.get_content().strip().replace("\n", " ")
                source = n.node.metadata.get("source", "?")
                print(f"  • [{source}] {content[:160]}...")
            print(f"\n🧠 Response:\n{text_resp}\n")
        else:
            print("📚 Could not find matching notes. Falling back to local LLM general knowledge...\n")
            print("🧠 Response:\n")
            stream_llm(llm, query)


if __name__ == "__main__":
    main()
