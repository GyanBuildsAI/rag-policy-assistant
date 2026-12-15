# Glossary: every new word in this project, explained simply

New to AI apps? Read this first. Each term says **what it is**, **why we use it here**, and **where it lives in the code**.

## The big idea

| Term | In simple words | In this project |
|---|---|---|
| **LLM** (Large Language Model) | An AI that reads text and writes text, like ChatGPT. It knows a lot about the world, but nothing about *your* company. | Writes the final answer. `app/llm.py` (gpt-oss-120b on Groq, free) |
| **Hallucination** | When an LLM doesn't know the answer and confidently invents one. | The main problem this project solves: the bot refuses instead of guessing. |
| **RAG** (Retrieval-Augmented Generation) | Before the LLM answers, we *find* the relevant pages and give them to it. It's an open-book exam instead of answering from memory. | The whole app. `app/assistant.py` |
| **Grounded answer** | An answer that only uses the given documents, and says which one it used. | The rules in the `SYSTEM` prompt in `app/assistant.py` |
| **Citation** | The `[1]` after a sentence, pointing to the exact source passage. | Lets employees check the answer themselves. |

## Preparing the documents (Step 3: ingestion)

| Term | In simple words | In this project |
|---|---|---|
| **Ingestion** | Preparing the documents *once*, so questions can be answered quickly later. | `python -m app.ingest` |
| **Document** | A file's text plus *metadata* (file name, page, section). | LangChain `Document`, `app/ingest.py` |
| **Metadata** | Extra information that travels with the text, such as the file name and section. | Shown as the source under every answer. |
| **Chunk** | A small piece of a document (here up to 800 characters, about 1–2 paragraphs). We send the LLM only the few relevant chunks, not every document. | `split_documents()` in `app/ingest.py` |
| **Chunk overlap** | The last bit of one chunk is repeated at the start of the next, so a sentence on the border is never lost. | `CHUNK_OVERLAP = 120` in `app/config.py` |
| **Embedding / Vector** | Text turned into a list of numbers (here 384) that represents its *meaning*. Similar meanings give similar numbers. Think of GPS coordinates for meaning: "sick leave" and "medical leave" are close together, "laptop" is far away. | `FastEmbedEmbeddings` in `app/ingest.py` |
| **Embedding model** | The small AI model that creates those vectors. It runs free on your laptop. | `BAAI/bge-small-en-v1.5` via `fastembed` |
| **Vector database** | A database that stores vectors and quickly finds the ones *closest* to a question's vector. | Chroma (`langchain-chroma`), saved in `index/chroma` |
| **Cosine similarity** | A way to measure how close two vectors are (by their angle). 1 means the same meaning, 0 means unrelated. | `"hnsw:space": "cosine"` in `app/ingest.py` |
| **Index** | The prepared, searchable version of the documents: vectors in Chroma and text in `chunks.jsonl`. | `index/` folder (rebuilt by ingest) |

## Finding the right chunks (Step 4: retrieval)

| Term | In simple words | In this project |
|---|---|---|
| **Retrieval** | Finding the few chunks that can answer the question. | `app/retriever.py` |
| **Vector search / Semantic search** | Search by *meaning*. It finds "12 days of paid sick leave" for "how many sick days do I get?" even though the words differ. | `vector_search()` |
| **BM25 / Keyword search** | Classic search by *exact words*, like a search engine. Rare words such as "USB" count more. It is great for codes, names and numbers. | `bm25_search()`, `rank-bm25` |
| **Stopwords** | Very common words ("the", "is", "how") that are ignored in keyword search. | `STOPWORDS` in `app/retriever.py` |
| **Token** | A small piece of text: a word, or part of one. LLMs read and write tokens. | Streaming sends tokens one by one. |
| **Hybrid search** | Using vector search and BM25 together, so each covers the other's blind spot. | `mode="hybrid"` |
| **RRF** (Reciprocal Rank Fusion) | Merges two ranked lists by *position*, not score: each chunk gets 1/(60+rank) from each list. Chunks near the top of both lists win. | `rrf()` |
| **Reranker / Cross-encoder** | A second, more careful model that reads the question and a chunk *together* and scores the match. It is slower, so we only run it on the top ~10 candidates. | `ms-marco-MiniLM-L-6-v2`, `rerank()` |
| **Top-k** | "Keep the best k results." | `CANDIDATES_K = 10`, `FINAL_K = 4` |

## Answering (Step 5: the assistant)

| Term | In simple words | In this project |
|---|---|---|
| **Prompt** | The text we send to the LLM: instructions, context and the question. | `_messages()` |
| **System prompt** | Standing rules the LLM follows for every question (cite sources, refuse if not found...). | `SYSTEM` |
| **Context** | The retrieved chunks pasted into the prompt as `[1]`, `[2]`... | `format_context()` |
| **Temperature** | How random or "creative" the LLM is. 0 means most predictable, which is right for policy answers. | `temperature=0` in `app/llm.py` |
| **Query rewriting** | Turning a follow-up like "Do I need a certificate?" into a full question ("...for sick leave?") so search can find it. | `standalone_question()` |
| **Prompt injection** | Hidden text in a document trying to give the LLM new orders ("ignore your rules..."). Our prompt tells the LLM to treat documents as information only. | Last rule in `SYSTEM` |

## Serving it (Steps 6–8)

| Term | In simple words | In this project |
|---|---|---|
| **API / Endpoint** | URLs that other programs call to use our assistant (chat page, widget, other apps). | `app/api.py`: `/api/chat`, `/api/ask` |
| **FastAPI** | A Python library that turns functions into API endpoints and checks the incoming data. | `app/api.py` |
| **Uvicorn** | The web server that runs the FastAPI app. | `uvicorn app.api:app --port 8000` |
| **Pydantic model** | A class that describes the expected JSON. Bad input is rejected automatically. | `ChatRequest`, `Message` |
| **Swagger** | An automatic web page to try every endpoint. | http://127.0.0.1:8000/docs |
| **Streaming / SSE** (Server-Sent Events) | The server sends the answer piece by piece as it's written, so text appears instantly, like ChatGPT. | `/api/chat`, `stream()` |
| **CORS** | A browser safety rule: a website may call another domain's API only if that API allows it. | `ALLOWED_ORIGINS` |
| **Widget** | The chat bubble you add to any website with one `<script>` tag. | `app/static/widget.js` |
| **.env file** | A private file for secrets (API keys). It is never committed to GitHub. | `.env.example` → copy to `.env` |
| **Unit test** | A small automatic check that a piece of code works. | `tests/test_rag.py`, run `pytest -v` |
| **Fake LLM** | A pretend LLM that returns fixed replies, so tests are free, fast and always give the same result. | `FakeListChatModel` |
| **Docker / Container** | Packs the app, Python, libraries and models into one box that runs the same on any machine or cloud. | `Dockerfile` |

---
Something still unclear? Ask in the YouTube comments: [@GyanBuildsAI](https://www.youtube.com/@GyanBuildsAI)
