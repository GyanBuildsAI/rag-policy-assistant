# Policy Assistant: a production-style RAG chatbot

**Gyan Builds AI · Video 01**: real apps built with AI, from idea to production.

▶️ **Watch the step-by-step build on YouTube:** [https://youtu.be/Um0lP5chOPM](https://youtu.be/Um0lP5chOPM)  ·  📺 [@GyanBuildsAI](https://www.youtube.com/@GyanBuildsAI?sub_confirmation=1)  ·  🌐 [gyanbuildsai.github.io](https://gyanbuildsai.github.io)

⬇️ **Download the code (no git needed):** [rag-policy-assistant-v1.0.zip](https://github.com/GyanBuildsAI/rag-policy-assistant/releases/download/v1.0/rag-policy-assistant-v1.0.zip)  ·  [Release notes v1.0](https://github.com/GyanBuildsAI/rag-policy-assistant/releases/tag/v1.0) (the exact code from the video)

An internal assistant that answers employee questions **only from company policy documents**, cites its sources,
refuses to guess, streams answers like ChatGPT, and can be embedded in any website with one script tag.

> 🧑‍🎓 **Beginner?** Start with **[GLOSSARY.md](GLOSSARY.md)**: every new word (RAG, embedding, vector database,
> BM25, reranker, streaming...) explained in simple language. Every code file also starts with a short
> "what and why" note, and the important lines have comments.

## How it works, in one picture
```text
 Employee asks: "How many sick days do I get?"
        │
        ▼
 1. SEARCH the policies ── by meaning (vectors) + by keywords (BM25) ── keep the best 4 chunks
        │
        ▼
 2. PROMPT the LLM: "Answer ONLY from these passages [1]..[4], cite them, refuse if not there"
        │
        ▼
 3. ANSWER streams back: "You get 12 days of paid sick leave [1]."  + source: leave_policy.md
```

### The full pipeline

```text
INGEST (offline, re-run when documents change)
 policies (.md/.pdf/.txt) -> split by headings -> split by size + overlap -> add "[Doc | Section]" header
                          -> embeddings (bge-small, local) -> Chroma (vectors)  +  chunks.jsonl (BM25)

ASK (every question)
 question + chat history -> rewrite follow-up as a standalone question (LLM)
   -> vector search (top 10) ┐
   -> BM25 keyword (top 10)  ┴-> Reciprocal Rank Fusion -> cross-encoder rerank -> top 4 chunks
   -> grounded prompt with numbered context [1]..[4] -> LLM (temperature 0) -> streamed answer + sources
```

## Features
- **Hybrid retrieval**: vector search for meaning + BM25 for exact terms (USB, MFA, "USD 30"), merged with RRF
- **Cross-encoder reranking** of the fused candidates
- **Citations** `[1]`, a strict **refusal rule** and a **prompt-injection rule**
- **Follow-up questions**: "Do I need a certificate?" becomes "Do I need a medical certificate for sick leave?"
- **FastAPI** with a streaming **Server-Sent Events** endpoint, a JSON endpoint and admin endpoints (upload, reindex)
- **Chat page** and an **embeddable widget** (`<script src=".../widget.js">`)
- **Unit tests** that run without an API key (fake LLM)
- **Docker** image with the index and models baked in at build time

## Stack
Python 3.12 · LangChain · Chroma · fastembed (bge-small-en-v1.5, ms-marco-MiniLM reranker) · rank-bm25 ·
Groq (`openai/gpt-oss-120b`, free tier) · FastAPI · Docker

## Project structure
```text
gyanbuildsai-policy-assistant/
├── app/
│   ├── config.py       all settings (override in .env)
│   ├── llm.py          chat-model factory (groq | openai | ollama)
│   ├── ingest.py       load -> split -> embed -> Chroma + chunks.jsonl
│   ├── retriever.py    vector | bm25 | hybrid | hybrid_rerank
│   ├── assistant.py    rewrite -> retrieve -> grounded prompt -> stream
│   ├── api.py          FastAPI app
│   └── static/         chat page, widget.js, client site example
├── data/docs/          the policy documents
├── tests/              offline unit tests
├── GLOSSARY.md         every new term explained for beginners
├── cli.py              terminal chat
├── Dockerfile, requirements.txt, .env.example
```

## Run it
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                 # add your free Groq key: https://console.groq.com/keys

python -m app.ingest                 # build the index (downloads the embedding model once)
python -m app.retriever "Are USB drives allowed?"    # compare the four retrieval modes
python cli.py                        # chat in the terminal
uvicorn app.api:app --port 8000      # http://127.0.0.1:8000  ·  /docs for Swagger
pytest -v                            # 5 tests, no API key needed
```
Versions in `requirements.txt` are pinned to the ones used in the video, and each line says what the package is for.

### Docker
```bash
docker build -t gyanbuildsai/policy-assistant:1.0 .
docker run -d --name policy-assistant -p 8000:8000 --env-file .env gyanbuildsai/policy-assistant:1.0
```

### Embed on any website
```html
<script src="https://YOUR-SERVER/widget.js" defer></script>
```
Restrict `ALLOWED_ORIGINS` in `.env` to the client's domain.

### Add a document (admin)
```bash
curl -X POST http://127.0.0.1:8000/api/documents -H "X-Admin-Token: $ADMIN_TOKEN" -F "file=@new_policy.pdf"
```

## Before you ship it to a real company
- Set a strong `ADMIN_TOKEN` and real `ALLOWED_ORIGINS`
- Add authentication (SSO) so only employees can ask questions
- Measure answer quality on 30+ real questions before and after every change
- Log questions, sources and refusals (without personal data) to find gaps in the documents
- Rate-limit the chat endpoint

---
Built on the **Gyan Builds AI** YouTube channel ([@GyanBuildsAI](https://www.youtube.com/@GyanBuildsAI)). I'm Gyan. Keep building.

## Notes
- "Northwind Retail" and its policies in `data/docs/` are fictional sample data.
- This is a teaching project: the 12-question check in the video is a functional demo, not a production benchmark.
  Before real use, add sign-in, protect the admin endpoints, rate-limit the chat and evaluate on real questions.

## License
MIT. Use it, learn from it, build on it. If it helped you, a ⭐ and a subscribe on
[YouTube](https://www.youtube.com/@GyanBuildsAI) are appreciated.

