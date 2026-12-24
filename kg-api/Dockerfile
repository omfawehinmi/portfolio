FROM node:20-alpine
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --omit=dev
COPY src ./src
COPY fixtures ./fixtures
ENV KG_RUNTIME=container
ENV KG_MODE=internal
ENV KG_GRAPH_BACKEND=pc-kg-api
ENV KG_API_PORT=8787
ENV KG_REQUEST_TIMEOUT_MS=25000
ENV KG_REQUIRE_JWT=1
EXPOSE 8787
USER node
CMD ["node", "src/server.js"]
