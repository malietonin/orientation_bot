# Adding and Testing Models

The bot uses the same retrieval, facts, system prompt, and evaluation questions for every model. Change `LLM_PROVIDER` in the Terminal before each run. Keep API keys in environment variables; do not put them in the source files.

Open Terminal in this folder and activate the existing environment first:

```zsh
source venv/bin/activate
```

Run the bot with `python ollama_bot.py`, or evaluate the test set with `python evaluate.py`. For a quick evaluation subset, use `python evaluate.py --quick`. Each evaluation writes a separate `results_<model>.csv` file.

## 1. Gemini Flash (Google AI Studio)

Create an API key in Google AI Studio. The default configured model is `gemini-3.8-flash`, based on the model ID recommended by the API error returned for this account. Confirm its availability and free-tier eligibility in AI Studio.

```zsh
export LLM_PROVIDER=gemini
export GEMINI_API_KEY='your-google-api-key'
unset LLM_MODEL
python evaluate.py
```

To chat instead of evaluating, replace the last command with `python ollama_bot.py`. To choose another available Gemini Flash model, set `GEMINI_MODEL` before running.

## 2. Llama 70B-class on Groq

Create a Groq API key. The default configured model is `llama-3.3-70b-versatile`; verify the model ID is enabled in your Groq account, since provider model availability can change.

```zsh
export LLM_PROVIDER=groq
export GROQ_API_KEY='your-groq-api-key'
unset LLM_MODEL
python evaluate.py
```

Use `python ollama_bot.py` for interactive chat. Set `GROQ_MODEL` if your Groq console lists a different supported 70B-class model.

## 3. `gpt-oss:20b` on Ollama Cloud

Use the Ollama Cloud API key you already use for the baseline, and select the smaller sibling model:

```zsh
export LLM_PROVIDER=ollama-cloud
export OLLAMA_API_KEY='your-ollama-api-key'
export OLLAMA_MODEL='gpt-oss:20b'
unset LLM_MODEL
python evaluate.py
```

Use `python ollama_bot.py` for interactive chat. The existing cloud baseline remains available with `export OLLAMA_MODEL='gpt-oss:120b'`.

## 4. Small local model through Ollama

Install and start Ollama on your machine, then download a model that fits your hardware. Qwen3 4B is the default example here:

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

Use `python ollama_bot.py` for interactive chat. You can try another locally installed model, such as a Llama model, by setting `OLLAMA_MODEL` to its exact Ollama tag. The local Ollama service must be running; its default address is `http://localhost:11434`.

## Compare Results

Run each model against the same full test set, then manually grade every row in each CSV. The automatic labels are only a first pass, especially for `must_refuse` and Arabic answers. Keep the system prompt and retrieval settings unchanged between model runs so model choice is the main variable. The selected provider and model are reflected in the results filename.
