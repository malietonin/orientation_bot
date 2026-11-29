# Adding and Testing Models

The bot uses the same retrieval, facts, system prompt, and evaluation questions for every model. Change `LLM_PROVIDER` in the Terminal before each run. Keep API keys in environment variables; do not put them in the source files.

Open Terminal in this folder and activate the existing environment first:

```zsh
source venv/bin/activate
```

Run the bot with `python bot.py`, or evaluate the test set with `python evaluate.py`. For a quick evaluation subset, use `python evaluate.py --quick`. Each evaluation writes a separate `results_<model>.csv` file.

## Web Chat

Start the browser-based chat using the same provider and model settings:

```zsh
python web_app.py
```

Open <http://127.0.0.1:8000>. The server loads the local embedding model at startup and listens only on this computer. Stop it with `Ctrl+C`. Set the provider and API key in the Terminal first when using a cloud model.

## Kimi (Moonshot AI)

To use Kimi's OpenAI-compatible API, create an API key in the Moonshot AI platform, then set it in the same Terminal session before running the bot, web chat, or evaluator:

```zsh
export LLM_PROVIDER=kimi
export KIMI_API_KEY='your-kimi-api-key'
unset LLM_MODEL
python bot.py
```

The default model is `kimi-k2.5`. Set `KIMI_MODEL` to another model enabled for your account. The default API endpoint is `https://api.moonshot.ai/v1/chat/completions`; set `KIMI_BASE_URL` if your account uses another Moonshot endpoint. To evaluate instead of chatting, use `python evaluate.py`.

## Offline Setup

The bot defaults to local Ollama (`qwen3:0.6b`) and uses local models for embeddings and speech recognition. Download each model once while internet is available; runtime model loading is restricted to local files.

Install and start Ollama, then download the chat model:

```zsh
ollama pull qwen3:0.6b
```

Download the embedding model and, if using the Mac microphone, the speech model into their local caches:

```zsh
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
python -c "from faster_whisper import WhisperModel; WhisperModel('base', device='cpu', compute_type='int8')"
```

Then start the local bot. With `SPEAKER=yanshee`, the bot starts speech dictation on the robot's built-in microphone and sends the recognized text to the Mac for answering. The computer and robot must be on the same local Wi-Fi network. With `SPEAKER=mac` (the default), the Mac microphone and local Whisper model are used instead.

```zsh
export LLM_PROVIDER=ollama-local
export SPEAKER=yanshee
export YANSHEE_IP='192.168.0.26'
python bot.py
```

Use `SPEAKER=mac` to use the Mac microphone and built-in voice instead. Local Ollama answering works offline after its model and the embedding model have been downloaded.

## 1. Gemini Flash (Google AI Studio)

Create an API key in Google AI Studio. The default configured model is `gemini-3.8-flash`, based on the model ID recommended by the API error returned for this account. Confirm its availability and free-tier eligibility in AI Studio.

```zsh
export LLM_PROVIDER=gemini
export GEMINI_API_KEY='your-google-api-key'
unset LLM_MODEL
python evaluate.py
```

To chat instead of evaluating, replace the last command with `python bot.py`. To choose another available Gemini Flash model, set `GEMINI_MODEL` before running.

## 2. Llama 70B-class on Groq

Create a Groq API key. The default configured model is `llama-3.3-70b-versatile`; verify the model ID is enabled in your Groq account, since provider model availability can change.

```zsh
export LLM_PROVIDER=groq
export GROQ_API_KEY='your-groq-api-key'
unset LLM_MODEL
python evaluate.py
```

Use `python bot.py` for interactive chat. Set `GROQ_MODEL` if your Groq console lists a different supported 70B-class model.

## 3. `gpt-oss:20b` on Ollama Cloud

Use the Ollama Cloud API key you already use for the baseline, and select the smaller sibling model:

```zsh
export LLM_PROVIDER=ollama-cloud
export OLLAMA_API_KEY='your-ollama-api-key'
export OLLAMA_MODEL='gpt-oss:20b'
unset LLM_MODEL
python evaluate.py
```

Use `python bot.py` for interactive chat. The existing cloud baseline remains available with `export OLLAMA_MODEL='gpt-oss:120b'`.

## 4. Other local models through Ollama

Install and start Ollama on your machine, then download another model that fits your hardware. For example:

```zsh
ollama pull qwen3:4b
```

Then select local mode. No cloud API key is needed:

```zsh
export LLM_PROVIDER=ollama-local
export OLLAMA_MODEL='qwen3:4b'
unset LLM_MODEL
python evaluate.py
```

Use `python bot.py` for interactive chat. You can try another locally installed model, such as a Llama model, by setting `OLLAMA_MODEL` to its exact Ollama tag. The local Ollama service must be running; its default address is `http://localhost:11434`.

## Compare Results

Run each model against the same full test set, then manually grade every row in each CSV. The automatic labels are only a first pass, especially for `must_refuse` and Arabic answers. Keep the system prompt and retrieval settings unchanged between model runs so model choice is the main variable. The selected provider and model are reflected in the results filename.
