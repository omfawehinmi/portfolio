#!/usr/bin/env python3
"""CPU embedding and re-ranker sidecar. Same model embeds ingest and queries."""
from __future__ import annotations

import hashlib
import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

EMBED_MODEL = os.environ.get("KG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.environ.get("KG_RERANK_MODEL", "BAAI/bge-reranker-base")
LOAD_MODELS = os.environ.get("SIDECAR_LOAD_MODELS", "0") == "1"
HOST = os.environ.get("SIDECAR_HOST", "0.0.0.0")
PORT = int(os.environ.get("SIDECAR_PORT", "8798"))
DIM = 384

_embedder = None
_reranker = None


def _hash_vector(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    values = []
    seed = digest
    while len(values) < DIM:
        seed = hashlib.sha256(seed).digest()
        for byte in seed:
            values.append((byte / 127.5) - 1.0)
            if len(values) >= DIM:
                break
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


def load_models() -> None:
    global _embedder, _reranker
    if not LOAD_MODELS:
        return
    from sentence_transformers import CrossEncoder, SentenceTransformer

    _embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
    _reranker = CrossEncoder(RERANK_MODEL, device="cpu")


def embed_texts(texts: list[str], model: str) -> dict:
    if model and model != EMBED_MODEL:
        raise ValueError("sidecar embedding model does not match ingest model")
    if _embedder is not None:
        vectors = _embedder.encode(texts, normalize_embeddings=True).tolist()
    else:
        vectors = [_hash_vector(text) for text in texts]
    return {"model": EMBED_MODEL, "vectors": vectors, "dimensions": len(vectors[0]) if vectors else DIM}


def rerank(query: str, passages: list[dict], model: str) -> dict:
    if model and model != RERANK_MODEL:
        raise ValueError("sidecar re-ranker model mismatch")
    scored = []
    if _reranker is not None:
        pairs = [(query, str(item.get("text") or "")) for item in passages]
        scores = _reranker.predict(pairs).tolist()
        for item, score in zip(passages, scores):
            scored.append({"node_id": item.get("node_id"), "score": float(score)})
    else:
        q = set(query.lower().split())
        for item in passages:
            tokens = set(str(item.get("text") or "").lower().split())
            overlap = len(q & tokens) / (len(q) or 1)
            scored.append({"node_id": item.get("node_id"), "score": overlap})
    scored.sort(key=lambda row: (-row["score"], str(row["node_id"])))
    return {"model": RERANK_MODEL, "results": scored}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A003
        return

    def _send(self, status: int, body: dict) -> None:
        payload = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):  # noqa: N802
        if self.path.split("?", 1)[0] == "/health":
            self._send(
                200,
                {
                    "ok": True,
                    "online": True,
                    "model": EMBED_MODEL,
                    "rerankModel": RERANK_MODEL,
                    "loaded": bool(_embedder),
                },
            )
            return
        self._send(404, {"error": "Not found"})

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "Invalid JSON body"})
            return
        path = self.path.split("?", 1)[0]
        try:
            if path == "/embed":
                texts = body.get("texts") or []
                if not isinstance(texts, list) or not texts:
                    self._send(400, {"error": "texts required"})
                    return
                self._send(200, embed_texts([str(item) for item in texts], str(body.get("model") or EMBED_MODEL)))
                return
            if path == "/rerank":
                self._send(
                    200,
                    rerank(str(body.get("query") or ""), body.get("passages") or [], str(body.get("model") or RERANK_MODEL)),
                )
                return
        except ValueError as err:
            self._send(409, {"error": str(err)})
            return
        self._send(404, {"error": "Not found"})


def main() -> None:
    load_models()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"sidecar listening on {HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
