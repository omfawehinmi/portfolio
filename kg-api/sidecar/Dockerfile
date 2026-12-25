FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY server.py ./
ENV KG_EMBED_MODEL=BAAI/bge-small-en-v1.5
ENV KG_RERANK_MODEL=BAAI/bge-reranker-base
ENV SIDECAR_LOAD_MODELS=1
ENV SIDECAR_PORT=8798
EXPOSE 8798
CMD ["python", "server.py"]
