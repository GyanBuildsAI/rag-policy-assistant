"""Web API: chat page, streaming chat endpoint, embeddable widget and admin endpoints.
Run:  uvicorn app.api:app --reload --port 8000
  http://127.0.0.1:8000/            chat page
  http://127.0.0.1:8000/docs        Swagger (try the endpoints)
  app/static/client_site_example.html   a client website with the chat bubble embedded

API = a set of URLs ("endpoints") that other programs call to use our assistant: the chat page,
the website widget, a mobile app or another company system can all talk to the same backend.
FastAPI turns normal Python functions into endpoints and checks the incoming data for us.
"""
import json
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import config
from app.assistant import PolicyAssistant
from app.ingest import build_index
from app.retriever import HybridRetriever

STATIC = Path(__file__).parent / "static"
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once when the server starts: build the index if missing, then load the models
    if not (config.INDEX_DIR / "chunks.jsonl").exists():
        build_index()
    state["bot"] = PolicyAssistant()            # load models ONCE at startup, not per request
    yield


app = FastAPI(title="Policy Assistant API", version="1.0", lifespan=lifespan)
# CORS: browsers block a website from calling an API on another domain unless the API allows it.
# This lets the widget on a client's website call our server. Restrict ALLOWED_ORIGINS in production.
app.add_middleware(CORSMiddleware, allow_origins=config.ALLOWED_ORIGINS, allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=STATIC), name="static")


# Pydantic models describe the JSON we accept. FastAPI validates every request against them
# and rejects bad input (wrong role, empty or huge question) with a clear error, before our code runs.
class Message(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    history: list[Message] = []


def require_admin(token: str | None):
    if token != config.ADMIN_TOKEN:
        raise HTTPException(401, "invalid admin token")         # 401 = not authorised


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/widget.js")
def widget():
    # One <script> tag on any website loads this file and adds the chat bubble
    return FileResponse(STATIC / "widget.js", media_type="application/javascript")


@app.get("/health")
def health():
    # Used by Docker, load balancers and monitoring to check that the app is alive
    return {"status": "ok", "chunks": len(state["bot"].retriever.chunks)}


@app.post("/api/chat")
def chat(req: ChatRequest):
    """Server-Sent Events stream: each line 'data: {json}' (sources, tokens, done).
    SSE = the server keeps the HTTP response open and pushes small messages as they are ready.
    That is how the answer appears word by word in the browser."""
    history = [m.model_dump() for m in req.history]

    def events():
        try:
            for ev in state["bot"].stream(req.question, history):
                yield f"data: {json.dumps(ev)}\n\n"
        except Exception as e:                   # never leak stack traces to users
            yield f"data: {json.dumps({'type': 'error', 'content': f'Sorry, something went wrong ({type(e).__name__}).'})}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/api/ask")
def ask(req: ChatRequest):
    """Non-streaming JSON answer (easier for integrations and tests)."""
    return state["bot"].answer(req.question, [m.model_dump() for m in req.history])


@app.post("/api/documents")
async def upload_document(file: UploadFile = File(...), x_admin_token: str | None = Header(None)):
    """Admin: add a policy document (.md/.txt/.pdf) and rebuild the index."""
    require_admin(x_admin_token)
    name = Path(file.filename).name                             # drop any folder path (blocks "../../" tricks)
    if Path(name).suffix.lower() not in (".md", ".txt", ".pdf"):
        raise HTTPException(400, "allowed: .md .txt .pdf")
    with (config.DOCS_DIR / name).open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return reindex(x_admin_token)


@app.post("/api/reindex")
def reindex(x_admin_token: str | None = Header(None)):
    """Admin: re-read all documents and rebuild the search index (after policies change)."""
    require_admin(x_admin_token)
    n = build_index()
    state["bot"].retriever = HybridRetriever()
    return {"indexed_chunks": n}
