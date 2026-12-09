"""MindVault terminal app. For the web GUI, run app.py (see run_gui.bat)."""
import sys
import threading

from brain import MindVault, MindVaultError, Turn, DATA_DIR, configure_utf8_output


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


def main():
    configure_utf8_output()
    try:
        vault = MindVault()
    except MindVaultError as e:
        sys.exit(f"Error: {e}")

    print("Ollama is up and running.")
    print(f"Using Ollama model: {vault.model}")
    print(f"Embedding model running on: {vault.device.upper()}")

    stats = vault.sync()
    if stats.removed:
        print(f"Removed {stats.removed} outdated chunk(s) from ChromaDB.")
    if stats.added:
        print(f"Added {stats.added} new chunk(s) to ChromaDB.")
    if not stats.added and not stats.removed:
        print("ChromaDB index is up-to-date.")
    if stats.total == 0:
        print(f"No .txt or .pdf files found in {DATA_DIR}. Answers will come from the LLM alone.")

    print("\nMindVault is ready! Type 'exit' to quit.")
    history = []

    while True:
        try:
            query = input("\nAsk your brain:\n> ").strip().strip('"').strip("'")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if query.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if not query:
            continue

        sources = []
        try:
            with Spinner():
                sources = vault.retrieve(query, history)
        except Exception as e:
            print(f"Retrieval error: {e}")

        if sources:
            print("\nMatched Context:")
            for s in sources:
                print(f"  - [{s.file}] {s.text.strip().replace(chr(10), ' ')[:160]}...")
            print("\nResponse:")
        else:
            print("Could not find matching notes. Falling back to local LLM general knowledge...\n")
            print("Response:\n")

        answer = []
        try:
            for piece in vault.stream_answer(query, sources, history):
                print(piece, end="", flush=True)
                answer.append(piece)
        except Exception as e:
            print(f"\nError: {e}")
        print("\n")

        if answer:
            history += [Turn("user", query), Turn("assistant", "".join(answer), sources)]


if __name__ == "__main__":
    main()
