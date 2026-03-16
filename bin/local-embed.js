#!/usr/bin/env node

/**
 * local-embed CLI
 * 
 * Run a local OpenAI-compatible embedding server with one command.
 * No API keys needed. No data leaves your machine.
 */

import { parseArgs } from "node:util";

const { values: args } = parseArgs({
  options: {
    port: { type: "string", short: "p", default: "3457" },
    model: { type: "string", short: "m", default: "hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf" },
    "api-key": { type: "string", short: "k", default: "" },
    "no-auth": { type: "boolean", default: false },
    "stats-file": { type: "string", default: "" },
    help: { type: "boolean", short: "h", default: false },
    version: { type: "boolean", short: "v", default: false },
  },
  strict: false,
  allowPositionals: true,
});

if (args.version) {
  const { createRequire } = await import("node:module");
  const require = createRequire(import.meta.url);
  const pkg = require("../package.json");
  console.log(`local-embed v${pkg.version}`);
  process.exit(0);
}

if (args.help) {
  console.log(`
  local-embed — Local OpenAI-compatible embedding server

  Usage:
    local-embed [options]
    npx local-embed [options]

  Options:
    -p, --port <port>       Port to listen on (default: 3457)
    -m, --model <path>      Model path or HuggingFace URI
                            (default: embeddinggemma-300M-Q8_0)
    -k, --api-key <key>     Require this API key for requests
        --no-auth           Disable API key authentication entirely
        --stats-file <path> Path to persist analytics (default: ./stats.json)
    -h, --help              Show this help
    -v, --version           Show version

  Environment Variables:
    EMBEDDING_PORT          Same as --port
    EMBEDDING_API_KEY       Same as --api-key
    EMBEDDING_MODEL         Same as --model
    EMBEDDING_STATS_FILE    Same as --stats-file

  Examples:
    # Quick start — downloads model automatically
    npx local-embed

    # Custom port, no auth
    local-embed --port 8080 --no-auth

    # Use a different GGUF model
    local-embed --model ./my-model.gguf

  API:
    POST /v1/embeddings     OpenAI-compatible embedding endpoint
    GET  /v1/models         List available models
    GET  /v1/stats           Usage analytics
    GET  /health             Health check
`);
  process.exit(0);
}

// Set environment variables from CLI args before importing server
if (args.port) process.env.EMBEDDING_PORT = args.port;
if (args.model) process.env.EMBEDDING_MODEL = args.model;
if (args["api-key"]) process.env.EMBEDDING_API_KEY = args["api-key"];
if (args["no-auth"]) process.env.EMBEDDING_NO_AUTH = "true";
if (args["stats-file"]) process.env.EMBEDDING_STATS_FILE = args["stats-file"];

// Import and start the server
await import("../src/server.js");
