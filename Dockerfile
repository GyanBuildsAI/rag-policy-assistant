FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 MODEL_CACHE_DIR=/app/.cache/fastembed
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Build the index and download both models at BUILD time -> fast container start
RUN python -m app.ingest && python -c "from app.retriever import HybridRetriever; HybridRetriever().reranker"
EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
