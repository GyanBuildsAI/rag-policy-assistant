"""One factory for the chat model, so the rest of the code never depends on a vendor."""
import os

from app import config  # noqa: F401  (loads .env)

DEFAULT_MODELS = {"groq": "openai/gpt-oss-120b", "openai": "gpt-4o-mini", "ollama": "llama3.2"}


def get_chat_model(temperature: float = 0.0):
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    model = os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider]
    if provider == "groq":
        if not os.getenv("GROQ_API_KEY"):
            raise SystemExit("GROQ_API_KEY is missing. Copy .env.example to .env and add your key.")
        from langchain_groq import ChatGroq
        return ChatGroq(model=model, temperature=temperature)
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=temperature)
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model, temperature=temperature)
    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use groq | openai | ollama")
