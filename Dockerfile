FROM node:22-slim

# node-llama-cpp needs cmake + build tools for native compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake g++ make python3 git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy package files and install
COPY package.json ./
RUN npm install --production

# Copy source
COPY src/ ./src/
COPY bin/ ./bin/

# The model will be auto-downloaded on first run
# Or mount a volume with a pre-downloaded model

ENV EMBEDDING_PORT=3457
ENV EMBEDDING_NO_AUTH=true

EXPOSE 3457

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD node -e "fetch('http://localhost:3457/health').then(r=>r.json()).then(d=>{if(d.status!=='ok')throw 1}).catch(()=>process.exit(1))"

CMD ["node", "src/server.js"]
