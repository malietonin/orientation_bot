import csv
import json
import re
import sys
import time
from pathlib import Path

import bot as bot  # reuses your bot's settings and answer() function

HERE = Path(__file__).parent
QUESTIONS_PATH = HERE / "test_questions.json"

REFUSAL_PHRASES = [
    "do not have enough information",
    "don't have enough information",
    "do not have that information",
    "don't have that information",
    "not have enough information",
    "do not have information",
    "don't have information",
]


def norm(text: str) -> str:
    """Lowercase and unify the fancy punctuation models like to use, so matching is fair."""
    text = text.lower()
    for a, b in [("’", "'"), ("‘", "'"), ("‑", "-"), ("–", "-"), ("—", "-"), (" ", " "), (" ", " ")]:
        text = text.replace(a, b)
    # Treat "173,000", "173 000" and "173000" as the same number.
    text = re.sub(r"(?<=\d)[,\s](?=\d{3}(?!\d))", "", text)
    return text


def is_refusal(answer: str) -> bool:
    a = norm(answer)
    return any(p in a for p in REFUSAL_PHRASES)


def has_keyword(normalized_answer: str, keyword: str) -> bool:
    """Short keywords like '6' must match as a whole word, so '6' does not match 'S631' or '6th'."""
    k = norm(keyword)
    if len(k) <= 2:
        return re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", normalized_answer) is not None
    return k in normalized_answer


def auto_check(item: dict, answer: str) -> str:
    """A rough first-pass label. It is NOT the final grade: you still read every answer."""
    kind = item["type"]
    if kind == "must_refuse":
        return "refused" if is_refusal(answer) else "ANSWERED - check for hallucination"
    if kind == "vague":
        return "asked a question" if "?" in answer else "NO QUESTION - check"
    # answerable and followup
    if is_refusal(answer):
        return "REFUSED - missed an answerable question"
    keywords = item.get("must_contain")
    if not keywords:
        return "review by hand"
    a = norm(answer)
    return "keyword found" if any(has_keyword(a, k) for k in keywords) else "KEYWORD MISSING - check"


def main():
    if bot.LLM_PROVIDER != "ollama-local" and not bot.API_KEY:
        key_name = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY"}.get(bot.LLM_PROVIDER, "OLLAMA_API_KEY")
        sys.exit(f"{key_name} is not set in this Terminal window.")

    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if "--quick" in sys.argv:
        questions = questions[::5]
    print(f"Running {len(questions)} questions.")

    chunks = json.loads(bot.CHUNKS_PATH.read_text(encoding="utf-8"))
    print(f"Loaded {len(chunks)} chunks. Loading embedding model...")
    embedder = bot.SentenceTransformer(bot.EMBED_MODEL)
    chunk_vectors = embedder.encode(
        [f"{c['category']}: {c['text']}" for c in chunks],
        normalize_embeddings=True,
    )

    rows = []
    for n, item in enumerate(questions, start=1):
        history = []
        shown_question = item["question"]
        try:
            # Follow-up questions: play the earlier turns first so the bot has real history.
            for earlier in item.get("setup", []):
                r = bot.answer(earlier, history, chunks, embedder, chunk_vectors, bot.API_KEY)
                history += [{"role": "user", "content": earlier}, {"role": "assistant", "content": r["answer"]}]
                time.sleep(0.5)
            shown_question = " | ".join(item.get("setup", []) + [item["question"]])
            result = bot.answer(item["question"], history, chunks, embedder, chunk_vectors, bot.API_KEY)
            answer_text = result["answer"]
            top_chunk = result["sources"][0]["text"][:80] if result["sources"] else "(none above cutoff)"
        except TypeError as e:
            sys.exit(f"bot.answer() has a different signature than expected ({e}). Paste your ollama_bot.py here.")
        except Exception as e:  # keep going so one failure does not lose the whole run
            answer_text = f"ERROR: {e}"
            top_chunk = ""

        label = auto_check(item, answer_text) if not answer_text.startswith("ERROR") else "ERROR"
        rows.append({
            "id": item["id"], "type": item["type"], "question": shown_question,
            "expected": item["expected"], "answer": answer_text, "top_chunk": top_chunk,
            "auto_check": label, "grade": "", "notes": "",
        })
        print(f"[{n}/{len(questions)}] {item['type']:<11} {label:<40} {item['question']}")
        time.sleep(0.5)

    model_tag = re.sub(r"[^\w.-]+", "_", bot.LLM_MODEL)  # "gpt-oss:120b" -> "gpt-oss_120b"; safe for file names
    out = HERE / f"results_{model_tag}.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {out.name}. Open it, read every answer, and fill in the 'grade' column.")
    print("\nAuto-check summary (a rough guide, not your final grade):")
    for kind in ["answerable", "must_refuse", "vague", "followup"]:
        subset = [r for r in rows if r["type"] == kind]
        if not subset:
            continue
        counts = {}
        for r in subset:
            counts[r["auto_check"]] = counts.get(r["auto_check"], 0) + 1
        print(f"  {kind} ({len(subset)}): " + ", ".join(f"{k}: {v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()