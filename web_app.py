"""Run the GIU orientation chatbot as a local web application."""
import json
import sys
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import bot

HOST = "127.0.0.1"
PORT = 8000
MAX_BODY_SIZE = 32_000
MAX_QUESTION_LENGTH = 1_200


def load_chatbot():
    """Load the local knowledge base and its embedding model once at startup."""
    if bot.LLM_PROVIDER != "ollama-local" and not bot.API_KEY:
        key_name = {
            "kimi": "KIMI_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "groq": "GROQ_API_KEY",
            "ollama-cloud": "OLLAMA_API_KEY",
        }.get(bot.LLM_PROVIDER, "API key")
        raise RuntimeError(f"Set {key_name} in this Terminal before starting the web app.")
    if not bot.CHUNKS_PATH.exists():
        raise RuntimeError(f"Could not find {bot.CHUNKS_PATH}.")

    chunks = json.loads(bot.CHUNKS_PATH.read_text(encoding="utf-8"))
    print(f"Loading {len(chunks)} GIU information chunks and embedding model {bot.EMBED_MODEL}...")
    embedder = bot.SentenceTransformer(bot.EMBED_MODEL, local_files_only=True)
    chunk_vectors = embedder.encode(
        [f"{chunk['category']}: {chunk['text']}" for chunk in chunks],
        normalize_embeddings=True,
    )
    return chunks, embedder, chunk_vectors


class ChatHandler(BaseHTTPRequestHandler):
    chunks = []
    embedder = None
    chunk_vectors = None

    def send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/health":
            self.send_json(200, {"provider": bot.LLM_PROVIDER, "model": bot.LLM_MODEL})
            return
        if self.path not in {"/", "/chat.html"}:
            self.send_error(404)
            return

        body = Path(__file__).with_name("chat.html").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/api/chat":
            self.send_error(404)
            return

        try:
            body_size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json(400, {"error": "Invalid request size."})
            return
        if body_size < 1 or body_size > MAX_BODY_SIZE:
            self.send_json(413, {"error": "Request is empty or too large."})
            return

        try:
            payload = json.loads(self.rfile.read(body_size))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.send_json(400, {"error": "Request must contain valid JSON."})
            return
        if not isinstance(payload, dict):
            self.send_json(400, {"error": "Request must be a JSON object."})
            return

        question = payload.get("question")
        history = payload.get("history", [])
        if not isinstance(question, str) or not question.strip() or len(question) > MAX_QUESTION_LENGTH:
            self.send_json(400, {"error": f"Enter a question of up to {MAX_QUESTION_LENGTH} characters."})
            return
        if not isinstance(history, list) or len(history) > 6:
            self.send_json(400, {"error": "Conversation history is invalid. Start a new chat and try again."})
            return
        if any(
            not isinstance(message, dict)
            or message.get("role") not in {"user", "assistant"}
            or not isinstance(message.get("content"), str)
            or len(message["content"]) > MAX_QUESTION_LENGTH
            for message in history
        ):
            self.send_json(400, {"error": "Conversation history is invalid. Start a new chat and try again."})
            return

        try:
            result = bot.answer(
                question.strip(), history, self.chunks, self.embedder,
                self.chunk_vectors, bot.API_KEY,
            )
        except urllib.error.HTTPError as error:
            print(f"Model provider returned HTTP {error.code}.")
            self.send_json(502, {"error": f"The model provider returned HTTP {error.code}. Check its configuration and try again."})
            return
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as error:
            print(f"Could not get a response from {bot.LLM_PROVIDER}: {error}")
            self.send_json(502, {"error": "Could not reach the model provider. Check the connection and try again."})
            return

        sources = [
            {"category": source.get("category", "GIU information"), "text": source.get("text", "")}
            for source in result["sources"]
        ]
        self.send_json(200, {"answer": result["answer"], "sources": sources})

    def log_message(self, format, *args):
        print(f"{self.address_string()} - {format % args}")


def main():
    try:
        ChatHandler.chunks, ChatHandler.embedder, ChatHandler.chunk_vectors = load_chatbot()
    except Exception as error:
        sys.exit(str(error))

    server = ThreadingHTTPServer((HOST, PORT), ChatHandler)
    print(f"Evie is ready at http://{HOST}:{PORT}")
    print("Press Ctrl+C to stop the server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Evie.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()