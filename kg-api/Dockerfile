FROM node:20-alpine
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --omit=dev
COPY src ./src
COPY fixtures ./fixtures
ENV KG_RUNTIME=container
ENV KG_MODE=public
ENV KG_GRAPH_BACKEND=synthetic
ENV KG_API_PORT=8787
ENV KG_REQUEST_TIMEOUT_MS=25000
ENV KG_REQUIRE_JWT=0
EXPOSE 8787
USER node
CMD ["node", "src/server.js"]
