"""Offline tests: chunking, RRF fusion and the assistant flow with a fake LLM (no API key).

Run:  pytest -v
Why tests? When you change something (chunk size, prompt, model), they tell you in seconds if you broke it.
The LLM and the retriever are replaced with fakes, so the tests are fast, free and give the same result every time.
"""
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app import config
from app.assistant import PolicyAssistant, format_context
from app.ingest import load_documents, split_documents
from app.retriever import rrf, tokenize


def test_rrf_prefers_items_ranked_high_in_both_lists():
    fused = rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert fused[:2] in (["a", "b"], ["b", "a"]) and fused[-1] in ("c", "d")


def test_tokenize_removes_stopwords():
    assert tokenize("How many sick days do I get?") == ["sick", "days", "get"]


def test_chunks_keep_section_and_header():
    chunks = split_documents(load_documents(config.DOCS_DIR), 800, 120)
    leave = [c for c in chunks if c.metadata["source"] == "leave_policy.md"]
    assert any("Carry forward" in c.metadata["section"] for c in leave) or \
           any("Carry forward" in c.page_content for c in leave)
    assert all(c.page_content.startswith("[") for c in chunks)        # contextual header added
    assert len({c.metadata["chunk_id"] for c in chunks}) == len(chunks)


class FakeRetriever:
    """Pretends to search: always returns one known chunk, so the test checks only the assistant's logic."""
    chunks = {}

    def retrieve(self, q, mode):
        return [{"id": "x", "score": 1.0, "text": "[Leave] Employees receive 12 days of paid sick leave.",
                 "source": "leave_policy.md", "section": "3. Sick leave"}]


def test_assistant_answer_and_stream():
    # FakeListChatModel replies with these strings in order, instead of calling a real LLM
    llm = FakeListChatModel(responses=["You get 12 days of sick leave [1].", "standalone?", "Yes [1]."])
    bot = PolicyAssistant(retriever=FakeRetriever(), llm=llm)
    out = bot.answer("How many sick days?")
    assert "[1]" in out["answer"] and out["sources"][0]["source"] == "leave_policy.md"
    events = list(bot.stream("certificate needed?", history=[{"role": "user", "content": "sick days?"}]))
    assert events[0]["type"] == "sources" and events[-1]["type"] == "done"
    assert "".join(e["content"] for e in events if e["type"] == "token") == "Yes [1]."


def test_context_numbering():
    ctx = format_context([{"text": "a", "source": "s.md", "section": "1"}, {"text": "b", "source": "t.md", "section": ""}])
    assert ctx.startswith("[1] (source: s.md, 1)") and "[2] (source: t.md)" in ctx
