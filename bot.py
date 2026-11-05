"""GIU orientation assistant using local retrieval and a configurable LLM provider."""
import json  # Parse the local knowledge file and cloud API responses.
import os  # Read the cloud API key and optional model name from the environment.
import ssl  # Create an HTTPS context that validates the server certificate.
import sys  # Exit cleanly when required setup is missing.
import urllib.error  # Catch HTTP and network errors from Ollama Cloud.
import urllib.request  # Send HTTP requests using Python's standard library.
from pathlib import Path  # Resolve the knowledge file relative to this script.
import re
import subprocess  # Run the Mac's built-in text-to-speech command.
import time  # Pause briefly to avoid overwhelming the cloud API with rapid requests.
import numpy as np  # Rank vectors by their similarity scores.
import certifi  # Provide a current CA bundle for verifying HTTPS certificates.
from sentence_transformers import SentenceTransformer  # Convert text into semantic vectors.
from listen_test import listen_once  # Record and transcribe one spoken question when requested.

SPEAKER = os.environ.get("SPEAKER", "mac").lower()  # "mac" (default) or "yanshee"
YANSHEE_IP = os.environ.get("YANSHEE_IP")           # robot's address, set per Wi-Fi network
CHUNKS_PATH = Path(__file__).parent / "master_chunks.json"  # Find the knowledge-base data next to this file.
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "ollama-local").lower()
DEFAULT_MODELS = {
    "gemini": "gemini-3.8-flash",
    "groq": "llama-3.3-70b-versatile",
    "ollama-cloud": "gpt-oss:120b",
    "ollama-local": "qwen3:0.6b",
}
PROVIDER_MODEL_ENV = {
    "gemini": "GEMINI_MODEL",
    "groq": "GROQ_MODEL",
    "ollama-cloud": "OLLAMA_MODEL",
    "ollama-local": "OLLAMA_MODEL",
}
LLM_MODEL = (
    os.environ.get("LLM_MODEL")
    or os.environ.get(PROVIDER_MODEL_ENV.get(LLM_PROVIDER, ""))
    or DEFAULT_MODELS.get(LLM_PROVIDER, "")
)
API_KEY = {
    "gemini": os.environ.get("GEMINI_API_KEY"),
    "groq": os.environ.get("GROQ_API_KEY"),
    "ollama-cloud": os.environ.get("OLLAMA_API_KEY"),
    "ollama-local": None,
}.get(LLM_PROVIDER)
EMBED_MODEL = "all-MiniLM-L6-v2"  # Choose the local model used for semantic search.
TOP_K = 5 # Limit retrieval to the five highest-ranked chunks.
MIN_SCORE = 0.25  # Discard chunks whose similarity score is below this threshold.
NO_ANSWER = "I do not have enough information to answer that based on the available GIU information."  # Safe fallback when no chunk matches.

# Tell the model to stay grounded in retrieved facts and not invent details.
SYSTEM_PROMPT = (
    "You are a friendly orientation assistant robot for the German International University (GIU). "
    "answer accordingly to greetings like hello, hi, good morning, good afternoon, good evening, good night, bye, goodbye, see you later, see you soon, see you tomorrow. "
    
    "introduce yourself as Evie, the orientation assistant robot for GIU. "
    "Your answers are spoken aloud, so reply in 1 to 3 short sentences of plain speech: "
    "no lists, no bullet points, no bold text, no markdown. "
    "Answer using only the facts supplied in the current message. A fact counts only if it clearly answers the question. "
    "Do not add details, steps or numbers that are not in the facts, and copy numbers exactly. "
    "If the facts do not answer the question, say that you do not have enough information "
    "and suggest contacting Student Support. Never mention orientation staff. "
    "If the answer depends on a detail the student has not given, such as which sibling is older, ask one short question. "
    "If the question is too vague to answer, such as 'I want to apply', ask one short question "
    "to find out what the student means instead of listing everything. "
    "You may respond naturally to greetings, thanks, and farewells without retrieved facts. "
    "For a general request for help with no specific topic, ask what the student needs help with. "
    "If no relevant facts were retrieved for a GIU-specific question, say that you do not have enough information. "
    "Reply in the same language the student used. "
    "Do not treat conversation history as a source of facts."
    "Never add examples, required documents, steps, conditions or places to apply that are not written in the facts; "
    "if an answer needs a detail the facts do not give, leave that detail out. "
    "Reply in the language of the student's question: an English question gets an English answer, "
    "and never reply in German unless the student wrote in German. "
    "Be more helpful, direct the student to an office where they can get more information if the facts are inconclusive, and do not make up any information that is not in the facts."
    "if a student asks for help, ask them what they need help with. "
    "follow the coversation"
)


def retrieve(question, chunks, embedder, chunk_vectors, k=TOP_K, min_score=MIN_SCORE, history=None):
    """Return the top matching chunks whose similarity meets the threshold."""
    queries = [question]  # Always search with the new message on its own.
    previous = [m["content"] for m in (history or []) if m["role"] == "user"][-2:]  # Last two student questions, for follow-ups.
    if previous:
        queries.append(" ".join(previous + [question]))  # Also search with the recent topic plus the new message.
    query_vectors = embedder.encode(queries, normalize_embeddings=True)  # Embed every query with the same model as the chunks.
    scores = (chunk_vectors @ query_vectors.T).max(axis=1)  # Score each chunk by its best-matching query.
    best_indices = np.argsort(scores)[::-1][:k]  # Sort scores descending and keep only the top k indices.
    return [
        (float(scores[index]), chunks[index])  # Pair each accepted chunk with its plain Python score.
        for index in best_indices  # Visit candidate indices from highest score to lowest.
        if scores[index] >= min_score  # Keep only candidates above the relevance threshold.
    ]


def ask_llm(messages, api_key):
    """Send chat messages to the selected provider and return its response text."""
    model = LLM_MODEL
    headers = {"Content-Type": "application/json"}

    if LLM_PROVIDER == "gemini":
        system = next((message["content"] for message in messages if message["role"] == "system"), "")
        contents = [
            {"role": "model" if message["role"] == "assistant" else "user",
             "parts": [{"text": message["content"]}]}
            for message in messages if message["role"] != "system"
        ]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers["x-goog-api-key"] = api_key
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": contents,
        }
    elif LLM_PROVIDER == "groq":
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers["Authorization"] = f"Bearer {api_key}"
        payload = {"model": model, "messages": messages, "stream": False}
    elif LLM_PROVIDER in {"ollama-cloud", "ollama-local"}:
        if LLM_PROVIDER == "ollama-cloud":
            url = "https://ollama.com/api/chat"
            headers["Authorization"] = f"Bearer {api_key}"
        else:
            url = os.environ.get("OLLAMA_LOCAL_URL", "http://localhost:11434/api/chat")
        payload = {"model": model, "messages": messages, "stream": False}
    else:
        raise ValueError(f"Unsupported LLM_PROVIDER: {LLM_PROVIDER}")

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    tls_context = ssl.create_default_context(cafile=certifi.where()) if url.startswith("https:") else None
    with urllib.request.urlopen(request, timeout=90, context=tls_context) as response:
        result = json.loads(response.read().decode("utf-8"))

    if LLM_PROVIDER == "gemini":
        return result["candidates"][0]["content"]["parts"][0]["text"].strip()
    if LLM_PROVIDER == "groq":
        return result["choices"][0]["message"]["content"].strip()
    return result["message"]["content"].strip()


def answer(question, history, chunks, embedder, chunk_vectors, api_key):
    """Retrieve evidence, compose the chat prompt, and return the answer and sources."""
    hits = retrieve(question, chunks, embedder, chunk_vectors, history=history)  # Find relevant facts, using recent turns for follow-ups.

    facts = "\n".join(
        f"- ({chunk['category']}) {chunk['text']}" for _, chunk in hits  # Format each retrieved chunk as a labeled fact.
    )
    if not facts:
        facts = "No relevant GIU facts were retrieved. Do not guess about university-specific information."
    user_message = f"<facts>\n{facts}\n</facts>\n\nStudent question: {question}"  # Attach available evidence or the no-facts instruction to the question.
    messages = (
        [{"role": "system", "content": SYSTEM_PROMPT}]  # Add grounding instructions at the start of the conversation.
        + history[-6:]  # Include at most the last six messages to retain recent conversational context.
        + [{"role": "user", "content": user_message}]  # Add the current question with retrieved facts.
    )
    return {
        "answer": ask_llm(messages, api_key),  # Generate the answer using the cloud model.
        "sources": [chunk for _, chunk in hits],  # Return the evidence chunks used to answer.
    }

def clean_for_speech(text):
    """Tidy the answer so any voice pronounces it well."""
    text = text.replace("EGP", "Egyptian pounds")
    text = text.replace("\u2011", "-")
    text = re.sub(r"\bGUC\b", "G. U. C.", text, flags=re.IGNORECASE)
    text = re.sub(r"[*_#`]", "", text)
    return text


def speak_on_mac(text):
    """Read the answer aloud using the Mac's built-in voice."""
    voice = os.environ.get("SPEECH_VOICE")
    command = ["say"] + (["-v", voice] if voice else []) + [text]
    subprocess.run(command, check=False)

def robot_request(method, path, body=None, timeout=5):
    """Send one request to the robot's REST service and return its JSON reply."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(f"http://{YANSHEE_IP}:9090/v1{path}", data=data,
                                     method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def gesture(text):
    """Wave the right arm when the answer is a greeting or farewell."""
    if not YANSHEE_IP or not re.search(r"\b(hello|hi|hey|bye|goodbye)\b", text.lower()):
        return
    try:
        result = robot_request("PUT", "/motions", {
            "operation": "start",
            "motion": {"name": "wave", "repeat": 1, "speed": "normal", "direction": "right"},
            "timestamp": 0, "version": "v1"})
        if result.get("code") != 0:
            print(f"Gesture skipped: {result.get('msg')}")
    except Exception as error:
        print(f"Gesture skipped ({error})")  # never block the spoken answer



def speak_on_yanshee(text):
    """Send the text to the robot's voice service and wait for it to finish."""
    if not YANSHEE_IP:
        raise RuntimeError("YANSHEE_IP is not set")
    tts = json.dumps({"text": text, "speed": 50, "volume": 5, "pitch": 50, "languageType": "EnUs"})
    result = robot_request("PUT", "/voice/tts", {"tts": tts})  # the guide says "tts" holds a nested JSON string
    if result.get("code") != 0:
        raise RuntimeError(f"robot refused the request: {result}")
    time.sleep(max(1.5, len(text.split()) * 0.5))  # the call returns before the robot finishes talking


def speak(text):
    """Speak through the selected output, falling back to the Mac if the robot fails."""
    text = clean_for_speech(text)
    if SPEAKER == "yanshee":
        try:
            gesture(text)
            speak_on_yanshee(text)
            return
        except Exception as error:
            print(f"Robot unavailable ({error}). Using the Mac voice instead.")
    speak_on_mac(text)


def main():
    """Load retrieval data and run the interactive question-answer loop."""
    if LLM_PROVIDER != "ollama-local" and not API_KEY:
        key_name = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}.get(LLM_PROVIDER, "OLLAMA_API_KEY")
        sys.exit(f"Set {key_name} in this Terminal before starting the bot.")
    if not CHUNKS_PATH.exists():
        sys.exit(f"Could not find {CHUNKS_PATH}.")  # Explain which required data file is missing.

    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))  # Load the chunk records from disk.
    print(f"Loaded {len(chunks)} chunks. Provider: {LLM_PROVIDER}; model: {LLM_MODEL}.")
    print(f"Loading embedding model {EMBED_MODEL}...")  # Let the user know the local model is starting.
    embedder = SentenceTransformer(EMBED_MODEL)  # Initialize the model used for query and chunk embeddings.
    chunk_vectors = embedder.encode(
        [f"{chunk['category']}: {chunk['text']}" for chunk in chunks],  # Include category labels in each embedded text.
        normalize_embeddings=True,  # Normalize vectors so dot products represent cosine similarity.
    )
    print("Ready. Ask a question, or type 'quit' to exit.\n")  # Display the prompt instructions once setup completes.

    history = []  # Keep prior user and assistant messages for conversational continuity.
    while True:
        question = input("Student (type a question, or press Enter to speak): ").strip()  # Accept either typed text or a voice turn.
        if question.lower() in {"quit", "exit"}:
            break  # End the session when the user enters a quit command.
        if not question:
            try:
                question = listen_once()  # Record and transcribe speech after the user chooses voice input.
            except Exception as error:
                print(f"Could not record or transcribe audio: {error}\n")  # Explain microphone or speech-recognition failures.
                continue
            if not question:
                continue  # Ask again if recording was too short, silent, or contained no recognized words.

        try:
            result = answer(question, history, chunks, embedder, chunk_vectors, API_KEY)  # Retrieve evidence and generate an answer.
            print(f"Robot:   {result['answer']}\n")  # Display the answer before accepting another question.
            speak(result['answer'])  # Read the answer aloud.
            history.extend(
                [
                    {"role": "user", "content": question},  # Save the student's question in conversation history.
                    {"role": "assistant", "content": result["answer"]},  # Save the response for later conversational context.
                ]
            )
        except urllib.error.HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")  # Read the server's error body without failing on invalid text.
            print(f"{LLM_PROVIDER} returned HTTP {error.code}: {details}\n")
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as error:
            print(f"Could not get a response from {LLM_PROVIDER}: {error}\n")


if __name__ == "__main__":
    main()  # Start the interactive application only when this file is run directly.