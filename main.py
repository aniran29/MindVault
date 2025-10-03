import os
import sys
import time
import threading
import subprocess
import requests
import fitz  # PyMuPDF for PDF text extraction
import torch

from sentence_transformers import SentenceTransformer
import chromadb
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import VectorStoreIndex
from llama_index.llms.ollama import Ollama

# === Spinner Function (Animated Dots) ===
def loading_dots():
    dot_count = 0
    global done
    done = False
    while not done:
        dots = '.' * (dot_count % 4)
        print(f'\rThinking{dots}   ', end='', flush=True)
        dot_count += 1
        time.sleep(0.5)

# === Ollama Status Check ===
def is_ollama_running():
    try:
        requests.get("http://localhost:11434")
        return True
    except requests.exceptions.ConnectionError:
        return False

# === Chunk PDF text into manageable pieces ===
def chunk_text(text, chunk_size=512, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = ' '.join(words[i:i + chunk_size])
        if len(chunk) > 50:
            chunks.append(chunk)
    return chunks

# === Extract and chunk text from all PDFs ===
def extract_text_from_pdfs(pdf_folder='data'):
    all_chunks = []
    if not os.path.exists(pdf_folder):
        print(f"❌ Folder '{pdf_folder}' not found. Please create it and add your files.")
        sys.exit(1)
    for filename in os.listdir(pdf_folder):
        if filename.endswith('.pdf'):
            filepath = os.path.join(pdf_folder, filename)
            doc = fitz.open(filepath)
            text = ""
            for page in doc:
                text += page.get_text()
            doc.close()
            chunks = chunk_text(text)
            all_chunks.extend(chunks)
    return all_chunks

# === Start Ollama if not running ===
if not is_ollama_running():
    print("🔄 Starting Ollama server...")
    subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(5)

if not is_ollama_running():
    raise RuntimeError("❌ Failed to start Ollama. Is it installed correctly?")
else:
    print("✅ Ollama is up and running.")

# === Load Local LLM ===
llm = Ollama(model="llama3-speed", context_window=2048)

# === Load & Embed Documents ===
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"🔍 Embedding model running on: {device.upper()}")

embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
model = SentenceTransformer('all-MiniLM-L6-v2', device=device)

# Load txt notes
with open('C:/Users/Aniran/Desktop/offline-second-brain/data/my_notes.txt', 'r', encoding='utf-8') as f:
    txt_lines = [line.strip() for line in f.readlines() if line.strip()]

# Load chunked PDF texts
pdf_chunks = extract_text_from_pdfs('data')

# Combine everything
documents = txt_lines + pdf_chunks

# Embed all docs
embeddings = model.encode(documents).tolist()

# === Setup Chroma Vector Store ===
client = chromadb.PersistentClient(path="./embeddings")
collection = client.get_or_create_collection(name="my-second-brain")

existing_ids = set(collection.get()['ids'])
new_docs = [(i, doc, emb) for i, (doc, emb) in enumerate(zip(documents, embeddings)) if f"doc{i}" not in existing_ids]

for i, doc, emb in new_docs:
    collection.add(documents=[doc], ids=[f"doc{i}"], embeddings=[emb])

# === Build RAG Query Engine ===
vector_store = ChromaVectorStore(chroma_collection=collection)
index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
query_engine = index.as_query_engine(llm=llm)

# === CLI Loop ===
print("🧠 Your Offline Second Brain is Ready (type 'exit' to quit)")

while True:
    query = input("\nAsk your brain:\n> ")
    if query.lower() in ['exit', 'quit']:
        break

    print("\n🧠 Thinking... please wait\n")

    done = False
    dots_thread = threading.Thread(target=loading_dots)
    dots_thread.start()

    response = None
    use_rag = len(query.strip().split()) > 2

    try:
        if use_rag:
            nodes = query_engine.retrieve(query)
            print("\n🔎 Matched context:")
            for n in nodes:
                print("-", n.node.get_content()[:200].replace("\n", " "), "...\n")
            response = query_engine.synthesize(query, nodes)
            text_resp = str(response)
        else:
            text_resp = ""
    except Exception as e:
        text_resp = f"❌ Error: {str(e)}"

    done = True
    dots_thread.join()
    print('\r' + ' ' * 20 + '\r', end='')

    if not use_rag or not response or "no relevant" in text_resp.lower() or len(text_resp.strip()) < 50 or "I'm happy to help" in text_resp:
        print("📚 Couldn't find much in your notes.")
        print("🔎 Falling back to general model knowledge...\n")
        print("🧠 Response:\n")
        print("\n🧠 ", end='', flush=True)
        for chunk in llm.complete(query, stream=True):
            if isinstance(chunk, dict) and 'response' in chunk:
                print(chunk['response'], end='', flush=True)
        print("\n")
    else:
        print("\n🧠 ", end='', flush=True)
        print(text_resp)
