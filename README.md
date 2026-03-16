# local-embed

**Run a local embedding server in one command. OpenAI-compatible API, zero API calls, your data never leaves your machine.**

```bash
npx local-embed
```

That's it. You now have `http://localhost:3457/v1/embeddings` — a drop-in replacement for OpenAI's embedding API.

---

## Why?

| | OpenAI API | local-embed |
|---|---|---|
| **Privacy** | Your data goes to OpenAI | Data stays on your machine |
| **Cost** | $0.13/M tokens (and climbing) | Free forever |
| **Latency** | Network round-trip | ~0.4ms per embedding |
| **Rate limits** | Yes | No |
| **Internet required** | Yes | Only for first model download |
| **Setup** | API key, billing, SDK | `npx local-embed` |

## How it works

`local-embed` uses [node-llama-cpp](https://github.com/withcatai/node-llama-cpp) to run Google's [EmbeddingGemma](https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF) 300M parameter model locally. The model is only ~300MB, loads in seconds, and produces high-quality 256-dimensional embeddings.

On first run, the model downloads automatically from HuggingFace (~300MB). After that, it's fully offline.

## Quick Start

### npx (no install)

```bash
npx local-embed
```

### Global install

```bash
npm install -g local-embed
local-embed
```

### Docker

```bash
docker compose up
```

### Test it

```bash
curl http://localhost:3457/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello world", "model": "embeddinggemma-300M"}'
```

## Use with OpenAI SDKs

`local-embed` is a drop-in replacement. Point any OpenAI-compatible client at it:

### Python

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:3457/v1",
    api_key="not-needed"  # any string works when auth is disabled
)

response = client.embeddings.create(
    input="The quick brown fox",
    model="embeddinggemma-300M"
)

print(response.data[0].embedding[:5])  # [0.0234, -0.0891, ...]
```

### JavaScript/TypeScript

```javascript
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://localhost:3457/v1",
  apiKey: "not-needed",
});

const response = await client.embeddings.create({
  input: "The quick brown fox",
  model: "embeddinggemma-300M",
});

console.log(response.data[0].embedding.length); // 256
```

### LangChain

```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(
    base_url="http://localhost:3457/v1",
    api_key="not-needed",
    model="embeddinggemma-300M"
)
```

## API Reference

### `POST /v1/embeddings`

Generate embeddings for one or more texts.

**Request:**
```json
{
  "input": "text to embed",
  "model": "embeddinggemma-300M"
}
```

`input` can be a string or array of strings:
```json
{
  "input": ["first text", "second text", "third text"],
  "model": "embeddinggemma-300M"
}
```

**Response:**
```json
{
  "object": "list",
  "data": [
    {
      "object": "embedding",
      "index": 0,
      "embedding": [0.0234, -0.0891, ...]
    }
  ],
  "model": "embeddinggemma-300M",
  "usage": {
    "prompt_tokens": 4,
    "total_tokens": 4
  }
}
```

### `GET /v1/models`

List available models (OpenAI-compatible).

### `GET /v1/stats`

Usage analytics: total requests, tokens, per-client breakdown, hourly buckets.

### `GET /health`

Health check. Returns `{"status": "ok"}` when the model is loaded and ready.

## Configuration

### CLI Options

```
-p, --port <port>       Port to listen on (default: 3457)
-m, --model <path>      Model path or HuggingFace GGUF URI
-k, --api-key <key>     Require this API key for requests
    --no-auth           Disable API key authentication (default)
    --stats-file <path> Path to persist analytics JSON
-h, --help              Show help
-v, --version           Show version
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `EMBEDDING_PORT` | `3457` | Server port |
| `EMBEDDING_MODEL` | EmbeddingGemma 300M | GGUF model path or HuggingFace URI |
| `EMBEDDING_API_KEY` | *(none)* | API key for authentication |
| `EMBEDDING_NO_AUTH` | `true` | Set to `"true"` to skip auth |
| `EMBEDDING_STATS_FILE` | `./stats.json` | Path to analytics file |

### Using a Different Model

Any GGUF embedding model works:

```bash
# Local file
local-embed --model ./nomic-embed-text-v1.5.Q8_0.gguf

# From HuggingFace
local-embed --model "hf:nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q8_0.gguf"
```

## Analytics

`local-embed` tracks lightweight usage analytics (persisted to `stats.json`):

- Total requests, texts embedded, tokens processed
- Per-client IP breakdown  
- Hourly usage buckets (auto-pruned after 30 days)
- Average latency

View live stats:
```bash
curl http://localhost:3457/v1/stats
```

## Production Deployment

### With Docker

```bash
docker compose up -d
```

### With systemd

```ini
[Unit]
Description=local-embed server
After=network.target

[Service]
Type=simple
ExecStart=/usr/bin/npx local-embed --port 3457
Restart=always
RestartSec=5
Environment=EMBEDDING_API_KEY=your-secret-key

[Install]
WantedBy=multi-user.target
```

### Behind a Reverse Proxy (nginx)

```nginx
location /v1/ {
    proxy_pass http://127.0.0.1:3457/v1/;
    proxy_set_header X-Forwarded-For $remote_addr;
}
```

## Performance

With EmbeddingGemma 300M on modest hardware:

- **Model load:** ~3 seconds
- **Memory:** ~500MB RSS
- **Latency:** ~0.4ms per embedding
- **Throughput:** handles hundreds of requests/second
- **Dimensions:** 256 (normalized L2 vectors)

The model is small enough to run alongside your app on the same box. No GPU required.

## Use Cases

- **RAG pipelines** — Embed documents and queries locally for retrieval-augmented generation
- **Semantic search** — Build search without sending your corpus to a third party
- **AI agents** — Give agents memory search without API dependencies
- **Dev/testing** — Drop-in OpenAI replacement for local development
- **Privacy-sensitive data** — Medical, legal, financial text that can't leave your infrastructure

## License

MIT

---

**Built with** [node-llama-cpp](https://github.com/withcatai/node-llama-cpp) and [EmbeddingGemma](https://huggingface.co/google/EmbeddingGemma_300M) by Google.
