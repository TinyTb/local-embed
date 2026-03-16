/**
 * OpenAI-compatible Embedding API
 * 
 * Exposes local node-llama-cpp embeddings via a REST API that's compatible
 * with the OpenAI /v1/embeddings endpoint format.
 * 
 * Other OpenClaw instances can use this by setting:
 *   memorySearch.provider = "openai"
 *   memorySearch.remote.baseUrl = "https://<this-server>/v1"
 *   memorySearch.remote.apiKey = "<your-api-key>"
 */

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { getLlama, resolveModelFile, LlamaLogLevel } from "node-llama-cpp";

const PORT = parseInt(process.env.EMBEDDING_PORT || "3457", 10);
const API_KEY = process.env.EMBEDDING_API_KEY || "";
const NO_AUTH = process.env.EMBEDDING_NO_AUTH === "true" || !API_KEY;
const MODEL_PATH = process.env.EMBEDDING_MODEL || "hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf";
const MODEL_NAME = "embeddinggemma-300M";
const STATS_FILE = process.env.EMBEDDING_STATS_FILE || path.join(
  path.dirname(new URL(import.meta.url).pathname), "..", "stats.json"
);

// Global state
let llama = null;
let model = null;
let embeddingContext = null;
let ready = false;
let initError = null;
const startedAt = new Date().toISOString();

// Analytics — lightweight in-memory counters, flushed to disk periodically
const stats = {
  startedAt,
  totalRequests: 0,
  totalTexts: 0,
  totalTokens: 0,
  totalErrors: 0,
  totalLatencyMs: 0,
  byClient: {},      // keyed by IP or API key prefix
  byHour: {},        // keyed by YYYY-MM-DDTHH
  lastRequest: null,
  lastFlush: null,
};

function loadStats() {
  try {
    if (fs.existsSync(STATS_FILE)) {
      const saved = JSON.parse(fs.readFileSync(STATS_FILE, "utf8"));
      // Merge cumulative counters from disk (survive restarts)
      stats.totalRequests = saved.totalRequests || 0;
      stats.totalTexts = saved.totalTexts || 0;
      stats.totalTokens = saved.totalTokens || 0;
      stats.totalErrors = saved.totalErrors || 0;
      stats.totalLatencyMs = saved.totalLatencyMs || 0;
      stats.byClient = saved.byClient || {};
      stats.byHour = saved.byHour || {};
    }
  } catch { /* start fresh */ }
}

function flushStats() {
  try {
    stats.lastFlush = new Date().toISOString();
    fs.writeFileSync(STATS_FILE, JSON.stringify(stats, null, 2));
  } catch (err) {
    console.error("Failed to flush stats:", err.message);
  }
}

function recordRequest(req, textCount, tokenCount, latencyMs, error = false) {
  stats.totalRequests++;
  stats.totalTexts += textCount;
  stats.totalTokens += tokenCount;
  stats.totalLatencyMs += latencyMs;
  if (error) stats.totalErrors++;
  stats.lastRequest = new Date().toISOString();

  // Per-client (by source IP)
  const clientIp = req.headers["x-forwarded-for"]?.split(",")[0]?.trim()
    || req.socket.remoteAddress || "unknown";
  if (!stats.byClient[clientIp]) {
    stats.byClient[clientIp] = { requests: 0, texts: 0, tokens: 0, errors: 0, lastSeen: null };
  }
  const c = stats.byClient[clientIp];
  c.requests++;
  c.texts += textCount;
  c.tokens += tokenCount;
  if (error) c.errors++;
  c.lastSeen = stats.lastRequest;

  // Per-hour bucket
  const hourKey = new Date().toISOString().slice(0, 13); // YYYY-MM-DDTHH
  if (!stats.byHour[hourKey]) {
    stats.byHour[hourKey] = { requests: 0, texts: 0, tokens: 0, errors: 0 };
  }
  const h = stats.byHour[hourKey];
  h.requests++;
  h.texts += textCount;
  h.tokens += tokenCount;
  if (error) h.errors++;

  // Prune hourly buckets older than 30 days
  const cutoff = new Date(Date.now() - 30 * 86400000).toISOString().slice(0, 13);
  for (const key of Object.keys(stats.byHour)) {
    if (key < cutoff) delete stats.byHour[key];
  }
}

// Flush stats every 60 seconds
loadStats();
setInterval(flushStats, 60_000);

function sanitizeAndNormalize(vec) {
  const sanitized = vec.map(v => Number.isFinite(v) ? v : 0);
  const mag = Math.sqrt(sanitized.reduce((s, v) => s + v * v, 0));
  if (mag < 1e-10) return sanitized;
  return sanitized.map(v => v / mag);
}

async function init() {
  try {
    console.log("Loading llama runtime...");
    llama = await getLlama({ logLevel: LlamaLogLevel.error });
    
    console.log(`Resolving model: ${MODEL_PATH}`);
    const resolved = await resolveModelFile(MODEL_PATH);
    console.log(`Model resolved to: ${resolved}`);
    
    console.log("Loading model...");
    model = await llama.loadModel({ modelPath: resolved });
    
    console.log("Creating embedding context...");
    embeddingContext = await model.createEmbeddingContext();
    
    ready = true;
    console.log(`✓ Embedding API ready on port ${PORT}`);
    console.log(`  Model: ${MODEL_NAME}`);
    console.log(`  Endpoint: http://localhost:${PORT}/v1/embeddings`);
    console.log(`  Auth: ${NO_AUTH ? "disabled (open access)" : "API key required"}`);
  } catch (err) {
    initError = err;
    console.error("Failed to initialize embedding model:", err.message);
  }
}

async function embedTexts(texts) {
  const results = [];
  for (let i = 0; i < texts.length; i++) {
    const embedding = await embeddingContext.getEmbeddingFor(texts[i]);
    results.push({
      object: "embedding",
      index: i,
      embedding: sanitizeAndNormalize(Array.from(embedding.vector)),
    });
  }
  return results;
}

function parseBody(req) {
  return new Promise((resolve, reject) => {
    let data = "";
    req.on("data", chunk => data += chunk);
    req.on("end", () => {
      try { resolve(JSON.parse(data)); }
      catch (e) { reject(new Error("Invalid JSON")); }
    });
    req.on("error", reject);
  });
}

function json(res, status, body) {
  res.writeHead(status, { "Content-Type": "application/json", "Access-Control-Allow-Origin": "*" });
  res.end(JSON.stringify(body));
}

const server = http.createServer(async (req, res) => {
  // CORS preflight
  if (req.method === "OPTIONS") {
    res.writeHead(204, {
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type, Authorization",
    });
    return res.end();
  }

  const url = new URL(req.url, `http://localhost:${PORT}`);

  // Health check
  if (url.pathname === "/health" || url.pathname === "/") {
    return json(res, 200, {
      status: ready ? "ok" : "initializing",
      model: MODEL_NAME,
      uptime: process.uptime(),
      startedAt,
      error: initError?.message || null,
    });
  }

  // Stats endpoint
  if (url.pathname === "/v1/stats" && req.method === "GET") {
    const avgLatency = stats.totalRequests > 0
      ? Math.round(stats.totalLatencyMs / stats.totalRequests) : 0;
    return json(res, 200, {
      ...stats,
      avgLatencyMs: avgLatency,
      uptime: process.uptime(),
    });
  }

  // Models endpoint (for compatibility)
  if (url.pathname === "/v1/models" && req.method === "GET") {
    return json(res, 200, {
      object: "list",
      data: [{
        id: MODEL_NAME,
        object: "model",
        created: Date.now(),
        owned_by: "local",
        permission: [],
      }],
    });
  }

  // Embedding endpoint
  if (url.pathname === "/v1/embeddings" && req.method === "POST") {
    // Auth check
    if (!NO_AUTH) {
      const authHeader = req.headers.authorization;
      if (!authHeader?.startsWith("Bearer ") || authHeader.slice(7) !== API_KEY) {
        return json(res, 401, { error: { message: "Invalid API key", type: "authentication_error" } });
      }
    }

    if (!ready) {
      return json(res, 503, { error: { message: "Model still loading, try again shortly", type: "server_error" } });
    }

    try {
      const body = await parseBody(req);
      const input = Array.isArray(body.input) ? body.input : [body.input];
      
      if (!input.length || input.some(t => typeof t !== "string")) {
        return json(res, 400, { error: { message: "input must be a string or array of strings", type: "invalid_request_error" } });
      }

      const start = Date.now();
      const data = await embedTexts(input);
      const elapsed = Date.now() - start;

      // Estimate tokens (~4 chars per token)
      const totalTokens = input.reduce((s, t) => s + Math.ceil(t.length / 4), 0);

      recordRequest(req, input.length, totalTokens, elapsed);

      return json(res, 200, {
        object: "list",
        data,
        model: body.model || MODEL_NAME,
        usage: {
          prompt_tokens: totalTokens,
          total_tokens: totalTokens,
        },
        _meta: { elapsed_ms: elapsed },
      });
    } catch (err) {
      console.error("Embedding error:", err);
      recordRequest(req, 0, 0, Date.now() - Date.now(), true);
      return json(res, 500, { error: { message: err.message, type: "server_error" } });
    }
  }

  json(res, 404, { error: { message: "Not found", type: "not_found" } });
});

server.listen(PORT, "0.0.0.0", () => {
  console.log(`Embedding API server starting on port ${PORT}...`);
  init();
});

// Graceful shutdown — flush stats
for (const sig of ["SIGINT", "SIGTERM"]) {
  process.on(sig, () => {
    console.log(`\n${sig} received, flushing stats...`);
    flushStats();
    process.exit(0);
  });
}
