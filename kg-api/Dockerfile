FROM node:20-alpine
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --omit=dev
COPY src ./src
COPY fixtures ./fixtures
ENV KG_RUNTIME=container
ENV KG_MODE=internal
ENV KG_GRAPH_BACKEND=azure-neo4j
ENV KG_EMBED_MODEL=BAAI/bge-small-en-v1.5
ENV KG_RERANK_MODEL=BAAI/bge-reranker-base
ENV KG_CHAT_MODEL=gpt-4.1-nano
ENV KG_CHAT_DEPLOYMENT=gpt-4.1-nano
ENV KG_API_PORT=8787
ENV KG_REQUEST_TIMEOUT_MS=25000
ENV KG_REQUIRE_JWT=1
EXPOSE 8787
USER node
CMD ["node", "src/server.js"]
