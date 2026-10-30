"""Answer questions using local retrieval and Ollama Cloud.

Set OLLAMA_API_KEY before running. OLLAMA_MODEL is optional.
"""
import json  # Parse the chunk file and Ollama's JSON request/response bodies.
import os  # Read API configuration from environment variables.
import sys  # Exit with a clear message when required setup is missing.
import urllib.error  # Catch HTTP and network errors from Ollama Cloud.
import urllib.request  # Send the HTTP request without an extra dependency.
from pathlib import Path  # Build a path to the data file beside this script.

import numpy as np  # Sort similarity scores and compare vector arrays.
from sentence_transformers import SentenceTransformer  # Convert text to semantic vectors.

CHUNKS_PATH = Path(__file__).parent / "master_chunks.json"  # Locate the knowledge-base file beside this script.
OLLAMA_URL = "https://ollama.com/api/chat"  # Use Ollama Cloud's chat API endpoint.
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:31b")  # Use the configured model or this default cloud model.
OLLAMA_API_KEY = os.environ.get("OLLAMA_API_KEY")  # Keep the API key outside the source code.

if not OLLAMA_API_KEY:
    # Stop before startup if no credential is available for the cloud request.
    sys.exit('Set OLLAMA_API_KEY first, for example: export OLLAMA_API_KEY="your_api_key"')

if not CHUNKS_PATH.exists():
    # Stop with the expected file location instead of failing during file reading.
    sys.exit(f"Could not find {CHUNKS_PATH}. Put master_chunks.json in the same folder as this script.")

chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))  # Load category/text records from the JSON knowledge base.
print(f"Loaded {len(chunks)} chunks.")  # Report how many records were loaded.

print("Loading embedding model (the first run downloads about 90 MB)...")  # Tell the user why initialization may take time.
embedder = SentenceTransformer("all-MiniLM-L6-v2")  # Load the local model used to represent text as vectors.

# Turn every chunk into a normalized vector so vector dot products compare semantic similarity.
# Include each category with its text so category terms can help match a question.
chunk_vectors = embedder.encode(
    [f"{c['category']}: {c['text']}" for c in chunks],  # Embed both the category and the chunk's content.
    normalize_embeddings=True,  # Normalize vectors so their dot product is cosine similarity.
)
print("Ready.\n")  # Tell the user that retrieval and the model are ready.


def ask_ollama(question, context):
    """Send a question and retrieved context to Ollama Cloud and return its answer."""
    payload = {
        "model": OLLAMA_MODEL,  # Select which Ollama Cloud model generates the response.
        "messages": [
            {
                "role": "system",  # Set the assistant's grounding and fallback behavior.
                "content": (
                    "You are an orientation assistant for GIU. Answer the user's question "
                    "using only the provided context. If the context does not contain the "
                    "answer, say that you do not have enough information."
                ),
            },
            {
                "role": "user",  # Mark the retrieved facts and question as the user's prompt.
                "content": f"Context:\n{context}\n\nQuestion: {question}",  # Attach evidence before the question.
            },
        ],
        "stream": False,  # Request one complete JSON response rather than streamed tokens.
    }
    request = urllib.request.Request(
        OLLAMA_URL,  # Send the request to the Ollama Cloud chat endpoint.
        data=json.dumps(payload).encode("utf-8"),  # Serialize the payload as UTF-8 JSON bytes.
        headers={
            "Authorization": f"Bearer {OLLAMA_API_KEY}",  # Authenticate using the environment-provided key.
            "Content-Type": "application/json",  # Tell the server the request body is JSON.
        },
        method="POST",  # Use POST because this request sends a chat payload.
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.loads(response.read().decode("utf-8"))  # Decode the response bytes and parse the JSON object.
    return result["message"]["content"]  # Extract the generated assistant text from Ollama's response.

while True:
    question = input("Question (or 'quit'): ").strip()  # Read a question and trim surrounding whitespace.
    if question.lower() in {"quit", "exit"}:
        break  # Leave the interactive loop when the user asks to quit.
    if not question:
        continue  # Ignore blank input and prompt for another question.

    q_vec = embedder.encode([question], normalize_embeddings=True)[0]  # Embed the question using the same model as the chunks.
    scores = chunk_vectors @ q_vec  # Compute cosine similarity against every chunk vector.
    top3 = np.argsort(scores)[::-1][:3]  # Get indices of the three chunks with the highest scores.
    context_chunks = [chunks[i] for i in top3]  # Retrieve the full text records for those indices.

    for rank, i in enumerate(top3, start=1):
        preview = chunks[i]["text"][:110]  # Shorten each retrieved chunk for readable terminal output.
        print(f"  {rank}. score={scores[i]:.2f}  [{chunks[i]['category']}]  {preview}...")  # Show ranking, score, category, and preview.

    context = "\n\n".join(
        f"[{chunk['category']}] {chunk['text']}" for chunk in context_chunks  # Label every fact with its category.
    )
    try:
        answer = ask_ollama(question, context)  # Ask Ollama to answer using the retrieved evidence.
        print(f"\nAnswer: {answer}\n")  # Print the generated answer with spacing for the next prompt.
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")  # Read the server's error details safely as text.
        print(f"\nOllama Cloud returned HTTP {error.code}: {details}\n")  # Report the HTTP status and server message.
    except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as error:
        print(f"\nCould not get a response from Ollama Cloud: {error}\n")  # Report network, timeout, or response-format problems.
