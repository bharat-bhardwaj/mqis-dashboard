import os
import requests
import chromadb

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_DIR = os.path.join(BASE_DIR, "knowledge")

# In-memory vector DB. Chroma embeds the text itself using its built-in
# all-MiniLM-L6-v2 model (runs through ONNX, so no PyTorch is needed).
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(
    name="factory_knowledge"
)


# ── LLM switch ────────────────────────────────────────
def _setting(name, default=None):
    # looks in environment variables first, then Streamlit secrets
    value = os.environ.get(name)
    if value and value.strip():
        return value.strip()
    try:
        import streamlit as st
        secret_val = st.secrets.get(name, default)
        return secret_val.strip() if isinstance(secret_val, str) else secret_val
    except Exception:
        return default


def ask_llm(prompt, fallback):
    provider = _setting("LLM_PROVIDER", "ollama")
    try:
        if provider == "groq":
            api_key = _setting("GROQ_API_KEY")
            model_name = _setting("LLM_MODEL", "openai/gpt-oss-20b")
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=60,
            )
            if not resp.ok:
                print(f"Groq API error ({resp.status_code}): {resp.text}")
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]

        import ollama  # only needed on your own machine
        response = ollama.chat(
            model="llama3.2",
            messages=[{"role": "user", "content": prompt}],
        )
        return response["message"]["content"]
    except Exception as e:
        print("LLM call failed:", repr(e))
        return fallback


# ── Knowledge base ────────────────────────────────────
def build_knowledge_base():
    # build only once - skip if the collection already has data
    if collection.count() > 0:
        return

    print("Building knowledge base...")
    docs, ids = [], []

    for fname in sorted(os.listdir(KNOWLEDGE_DIR)):
        if not fname.endswith(".txt"):
            continue

        with open(
            os.path.join(KNOWLEDGE_DIR, fname), "r", encoding="utf-8"
        ) as f:
            text = f.read()

        chunks = [
            p.strip()
            for p in text.split("\n\n")
            if len(p.strip()) > 30
        ]

        for i, chunk in enumerate(chunks):
            docs.append(chunk)
            ids.append(f"{fname}_{i}")

    if docs:
        collection.add(documents=docs, ids=ids)

    print("Knowledge base ready.")


def retrieve(query, n_results=4):
    total = collection.count()
    if total == 0:
        return []
    results = collection.query(
        query_texts=[query],
        n_results=min(n_results, total)
    )
    return results["documents"][0]


# ── Full report ───────────────────────────────────────
def generate_report(summary):
    if not summary:
        return "No production data recorded yet today."

    defect_types = [
        k for k in summary["by_type"].keys()
        if k != "none"
    ]

    if not defect_types:
        query = "metal nut quality inspection all clear"
    else:
        query = (
            f"causes maintenance recommendations for "
            f"{' '.join(defect_types)} defects in metal nuts"
        )

    retrieved = retrieve(query)
    knowledge_text = "\n\n".join(retrieved)

    line_text = "\n".join([
        f"{l['line_id']}: {l['inspected']} inspected, "
        f"{l['rejected']} rejected ({l['rejection_rate']}%) — {l['status']}"
        for l in summary["by_line"]
    ])

    defect_text = "\n".join([
        f"{k}: {v} occurrences"
        for k, v in summary["by_type"].items()
        if k != "none"
    ]) or "No defects found"

    prompt = f"""You are a manufacturing quality control AI.

Production data:
Total inspected: {summary['total_inspected']}
Rejected: {summary['total_rejected']}
Rejection rate: {summary['overall_rejection_rate']}%

Line status:
{line_text}

Defects:
{defect_text}

Factory knowledge:
{knowledge_text}

Write a clear report explaining:
- current status
- causes
- actions required
"""

    fallback = (
        "The AI model is not reachable right now, "
        "so here is the raw data instead.\n\n"
        f"**Line status**\n{line_text}\n\n"
        f"**Defects**\n{defect_text}\n\n"
        f"**Relevant factory notes**\n{knowledge_text}"
    )
    return ask_llm(prompt, fallback)


# ── Specific question ─────────────────────────────────
def answer_question(question, summary):
    if not summary:
        return "No production data yet."

    retrieved = retrieve(question)
    knowledge_text = "\n\n".join(retrieved)

    summary_text = (
        f"Total inspected: {summary['total_inspected']}\n"
        f"Total rejected: {summary['total_rejected']}\n"
        f"Rejection rate: {summary['overall_rejection_rate']}%\n"
        f"Defects: {summary['by_type']}"
    )

    prompt = f"""
You are a manufacturing quality control AI.

{summary_text}

Knowledge:
{knowledge_text}

Question: {question}
"""

    fallback = (
        "The AI model is not reachable right now. "
        f"Relevant factory notes:\n\n{knowledge_text}"
    )
    return ask_llm(prompt, fallback)
