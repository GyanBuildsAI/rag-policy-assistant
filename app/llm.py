"""One factory for the chat model, so the rest of the code never depends on a vendor.

LLM = Large Language Model: the AI that writes the final answer (here gpt-oss-120b on Groq's free API).
Switching to OpenAI or a local Ollama model is one line in .env:  LLM_PROVIDER=openai
(install the matching package first: pip install langchain-openai  or  langchain-ollama).
"""
import os

from app import config  # noqa: F401  (loads .env)

DEFAULT_MODELS = {"groq": "openai/gpt-oss-120b", "openai": "gpt-4o-mini", "ollama": "llama3.2"}


def get_chat_model(temperature: float = 0.0):
    # temperature = how "creative" (random) the model is. 0 = most predictable,
    # which is what we want for policy answers: same question -> same answer, no invention.
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    model = os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider]
    if provider == "groq":
        if not os.getenv("GROQ_API_KEY"):
            raise SystemExit("GROQ_API_KEY is missing. Copy .env.example to .env and add your key.")
        from langchain_groq import ChatGroq          # imported here, so you only install the provider you use
        return ChatGroq(model=model, temperature=temperature)
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=temperature)
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model, temperature=temperature)
    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use groq | openai | ollama")
