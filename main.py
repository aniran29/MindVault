import os
import sys
import time
import threading
import subprocess
import requests
import warnings

# Suppress noisy warnings and telemetry
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", category=UserWarning)

try:
    import pymupdf as fitz
except ImportError:
    import fitz

import torch
try:
    import chromadb.telemetry.product.posthog as p
    p.Posthog.capture = lambda *a, **k: None
except Exception:
    pass
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import VectorStoreIndex
from llama_index.llms.ollama import Ollama

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
EMBEDDINGS_DIR = os.path.join(BASE_DIR, 'embeddings')

# === Spinner Function (Animated Dots) ===
def loading_dots():
    dot_count = 0
    global done
    done = False
    while not done:
        dots = '.' * (dot_count % 4)
        print(f'\rThinking{dots}   ', end='', flush=True)
        dot_count += 1
        time.sleep(0.4)

# === Ollama Status Check ===
def is_ollama_running():
    try:
        r = requests.get("http://localhost:11434", timeout=2)
        return r.status_code == 200
    except requests.exceptions.RequestException:
        return False

# === Resolve Best Local Ollama Model ===
def get_ollama_model():
    preferred_models = ["llama3.1", "llama3.1:latest", "llama3:latest", "llama3", "mistral"]
    try:
        res = requests.get("http://localhost:11434/api/tags", timeout=3)
        if res.status_code == 200:
            models = [m.get("name", "") for m in res.json().get("models", [])]
            for pref in preferred_models:
                for m in models:
                    if m == pref or m.startswith(pref):
                        return m
            if models:
                return models[0]
    except Exception:
        pass
    return "llama3.1"

# === Chunk PDF text into manageable pieces ===
def chunk_text(text, chunk_size=512, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = ' '.join(words[i:i + chunk_size])
        if len(chunk) > 30:
            chunks.append(chunk)
    return chunks

# === Extract and chunk text from all PDFs ===
def extract_text_from_pdfs(pdf_folder=DATA_DIR):
    all_chunks = []
    if not os.path.exists(pdf_folder):
        os.makedirs(pdf_folder, exist_ok=True)
        return all_chunks

    for filename in os.listdir(pdf_folder):
        if filename.lower().endswith('.pdf'):
            filepath = os.path.join(pdf_folder, filename)
            try:
                doc = fitz.open(filepath)
                text = ""
                for page in doc:
                    text += page.get_text()
                doc.close()
                chunks = chunk_text(text)
                all_chunks.extend(chunks)
            except Exception as e:
                print(f"⚠️ Warning: Could not process {filename}: {e}")
    return all_chunks

# === Start Ollama if not running ===
if not is_ollama_running():
    print("🔄 Starting Ollama server...")
    subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(10):
        time.sleep(1)
        if is_ollama_running():
            break

if not is_ollama_running():
    raise RuntimeError("❌ Failed to start Ollama. Is it installed correctly?")
else:
    print("✅ Ollama is up and running.")

# === Load Local LLM ===
selected_model = get_ollama_model()
print(f"🤖 Using Ollama model: {selected_model}")
llm = Ollama(model=selected_model, request_timeout=120.0, context_window=4096)

# === Load & Embed Documents ===
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"🔍 Embedding model running on: {device.upper()}")

embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
model = SentenceTransformer('all-MiniLM-L6-v2', device=device)

# Ensure data directory exists
os.makedirs(DATA_DIR, exist_ok=True)

# Load txt notes
txt_lines = []
for fname in os.listdir(DATA_DIR):
    if fname.lower().endswith('.txt'):
        fpath = os.path.join(DATA_DIR, fname)
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                txt_lines.extend([line.strip() for line in f.readlines() if line.strip()])
        except Exception as e:
            print(f"⚠️ Warning: Could not read {fname}: {e}")

# Load chunked PDF texts
pdf_chunks = extract_text_from_pdfs(DATA_DIR)

# Combine everything
documents = txt_lines + pdf_chunks
if not documents:
    documents = ["MindVault is ready. Add your .txt notes or .pdf documents into the data folder."]

# Embed all docs
print(f"📄 Indexing {len(documents)} document chunk(s)...")
embeddings = model.encode(documents).tolist()

# === Setup Chroma Vector Store ===
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
client = chromadb.PersistentClient(
    path=EMBEDDINGS_DIR,
    settings=Settings(anonymized_telemetry=False)
)
collection = client.get_or_create_collection(name="my-second-brain")

existing_ids = set(collection.get()['ids'])
new_docs = [(i, doc, emb) for i, (doc, emb) in enumerate(zip(documents, embeddings)) if f"doc{i}" not in existing_ids]

if new_docs:
    for i, doc, emb in new_docs:
        collection.add(documents=[doc], ids=[f"doc{i}"], embeddings=[emb])
    print(f"✅ Added {len(new_docs)} new document(s) to ChromaDB.")
else:
    print("✅ ChromaDB index is up-to-date.")

# === Build RAG Query Engine ===
vector_store = ChromaVectorStore(chroma_collection=collection)
index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
query_engine = index.as_query_engine(llm=llm, similarity_top_k=3)

# === CLI Loop ===
print("\n🧠 MindVault is ready! Type 'exit' to quit.")

while True:
    try:
        query = input("\nAsk your brain:\n> ").strip().strip('"').strip("'")
    except (EOFError, KeyboardInterrupt):
        print("\nGoodbye! 👋")
        break

    if query.lower() in ['exit', 'quit']:
        print("Goodbye! 👋")
        break

    if not query:
        continue

    done = False
    dots_thread = threading.Thread(target=loading_dots)
    dots_thread.start()

    response = None
    use_rag = len(query.split()) > 1

    try:
        if use_rag:
            response = query_engine.query(query)
            text_resp = str(response).strip()
        else:
            text_resp = ""
    except Exception as e:
        text_resp = f"❌ Error: {str(e)}"

    done = True
    dots_thread.join()
    print('\r' + ' ' * 20 + '\r', end='')

    # Check if context was retrieved
    source_nodes = getattr(response, 'source_nodes', []) if response else []
    has_relevant_content = bool(text_resp and "no relevant" not in text_resp.lower() and "empty response" not in text_resp.lower())

    if source_nodes and has_relevant_content:
        print("\n🔎 Matched Context:")
        for n in source_nodes[:3]:
            content = n.node.get_content().strip().replace("\n", " ")
            print(f"  • {content[:160]}...")
        print(f"\n🧠 Response:\n{text_resp}\n")
    else:
        print("📚 Could not find matching notes. Falling back to local LLM general knowledge...\n")
        print("🧠 Response:\n")
        try:
            for chunk in llm.stream_complete(query):
                print(chunk.delta, end='', flush=True)
            print("\n")
        except Exception:
            resp = llm.complete(query)
            print(resp.text)
            print("\n")
