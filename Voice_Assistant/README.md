# 🎙️ Voice Assistant — ASR → LLM → TTS Pipeline

A production-grade, real-time voice assistant with full latency instrumentation.
Every millisecond is tracked: ASR processing, LLM time-to-first-token, TTS time-to-first-byte, and all overhead in between.

---

## Architecture

```
Browser Mic → WebSocket → [ASR] → [LLM Streaming] → [TTS Streaming] → WebSocket → Browser Speaker
                  ↑                                                         ↑
                  └──────────── Latency Tracker (all stages) ───────────────┘
```

### Pipeline Stages

| Stage | Provider Options | Metric Tracked |
|-------|-----------------|----------------|
| **ASR** | OpenAI Whisper, Deepgram Nova-2 | Processing latency |
| **LLM** | Anthropic Claude, OpenAI GPT | Time-to-first-token (TTFT) |
| **TTS** | ElevenLabs Turbo v2.5, Cartesia Sonic | Time-to-first-byte (TTFB) |
| **Transport** | WebSocket (binary audio chunks) | Stage-to-stage overhead |

---

## Project Structure

```
voice-assistant/
├── server/                     # Node.js WebSocket server
│   ├── src/
│   │   ├── index.ts            # Entry point
│   │   ├── config/             # Zod-validated env config
│   │   ├── orchestration/
│   │   │   └── orchestrator.ts # Pipeline orchestration engine
│   │   ├── asr/
│   │   │   ├── index.ts        # Factory + interface
│   │   │   ├── whisper.ts      # OpenAI Whisper
│   │   │   └── deepgram.ts     # Deepgram Nova-2
│   │   ├── llm/
│   │   │   ├── index.ts        # Factory + interface
│   │   │   ├── claude.ts       # Anthropic Claude (streaming)
│   │   │   └── openai.ts       # OpenAI GPT (streaming)
│   │   ├── tts/
│   │   │   ├── index.ts        # Factory + interface
│   │   │   ├── elevenlabs.ts   # ElevenLabs streaming
│   │   │   └── cartesia.ts     # Cartesia streaming
│   │   ├── middleware/
│   │   │   ├── health.ts       # /health, /health/live, /health/ready
│   │   │   ├── metrics.ts      # /metrics (p50/p95/p99 latency stats)
│   │   │   ├── cors.ts         # CORS + error handler
│   │   │   └── error-handler.ts
│   │   └── utils/
│   │       ├── latency-tracker.ts  # ⚡ Core latency measurement
│   │       ├── messages.ts         # WS message type definitions
│   │       ├── logger.ts           # Pino structured logger
│   │       └── timeout.ts          # Promise timeout helper
│   └── tests/
│       ├── setup.ts
│       └── latency-tracker.test.ts
│
├── client/                     # React + Vite frontend
│   ├── src/
│   │   ├── main.tsx
│   │   ├── App.tsx             # Full UI with latency visualisation
│   │   ├── hooks/
│   │   │   └── useVoiceAssistant.ts  # WebSocket + recording + audio playback
│   │   └── styles/
│   │       └── app.css
│   └── index.html
│
├── docker/
│   ├── Dockerfile.server
│   ├── Dockerfile.client
│   └── nginx.conf
├── scripts/
│   └── setup.sh
├── docker-compose.yml
├── .env.example
└── package.json
```

---

## Quick Start

### 1. Setup

```bash
bash scripts/setup.sh
# or manually:
cp .env.example .env
npm install
```

### 2. Configure `.env`

Choose your providers and add API keys:

```env
# ASR
ASR_PROVIDER=whisper          # or deepgram
OPENAI_API_KEY=sk-...

# LLM
LLM_PROVIDER=claude           # or openai
ANTHROPIC_API_KEY=sk-ant-...

# TTS
TTS_PROVIDER=elevenlabs       # or cartesia
ELEVENLABS_API_KEY=...
ELEVENLABS_VOICE_ID=EXAVITQu4vr4xnSDxMaL
```

### 3. Run

```bash
# Development (hot reload)
npm run dev

# Production via Docker
docker-compose up --build
```

Open **http://localhost:5173** and hold the mic button to speak.

---

## Latency Tracking

Every pipeline request produces a `LatencyReport`:

```typescript
{
  latencies: {
    asrMs: 420,               // Whisper/Deepgram processing
    llmTimeToFirstToken: 312, // Claude/GPT TTFT
    llmTotalMs: 1850,         // Full LLM streaming duration
    ttsTimeToFirstByte: 280,  // ElevenLabs/Cartesia TTFB
    ttsTotalMs: 2100,         // Full TTS streaming duration
    asrToLlmOverhead: 8,      // Network + serialization gap
    llmToTtsOverhead: 5,      // Internal handoff gap
    endToEndMs: 4975,         // Total wall-clock time
    timeToFirstAudio: 1020    // From request → first audio chunk
  }
}
```

Aggregate stats (p50/p95/p99) are exposed at `GET /metrics`.

---

## WebSocket Protocol

### Client → Server

| Message | Format | Description |
|---------|--------|-------------|
| Audio | `Binary (ArrayBuffer)` | WebM/Opus audio blob |
| Interrupt | `{"type":"interrupt"}` | Stop current pipeline |
| Reset | `{"type":"reset"}` | Clear conversation history |
| Ping | `{"type":"ping"}` | Heartbeat |

### Server → Client

| Message | Description |
|---------|-------------|
| `asr_start / asr_result` | Transcription lifecycle |
| `llm_start / llm_chunk / llm_first_token / llm_result` | LLM streaming |
| `tts_start / tts_first_byte / tts_done` | TTS lifecycle |
| `Binary chunks` | Raw MP3 audio data |
| `latency_report` | Full `LatencyReport` after each turn |
| `error` | Pipeline error with message |

---

## Resilience Features

- **AbortController** — every provider call is cancellable; interrupt stops mid-stream
- **Pipeline timeout** — hard 30s wall-clock timeout per request (configurable)
- **WebSocket heartbeat** — stale connections terminated after missed pongs
- **Auto-reconnect** — client reconnects every 3s on disconnect
- **Per-provider error mapping** — rate limits, auth failures, overloads surfaced clearly
- **Audio queue drain** — corrupt audio chunks are skipped without crashing playback
- **Graceful shutdown** — SIGTERM/SIGINT drains connections before exit

---

## Swap Providers

All providers are behind clean interfaces — swap with a single env var:

```bash
# Switch ASR
ASR_PROVIDER=deepgram DEEPGRAM_API_KEY=...

# Switch LLM
LLM_PROVIDER=openai LLM_MODEL=gpt-4o-mini

# Switch TTS  
TTS_PROVIDER=cartesia CARTESIA_API_KEY=... CARTESIA_VOICE_ID=...
```

---

## API Keys

| Service | URL |
|---------|-----|
| OpenAI (Whisper + GPT) | https://platform.openai.com/api-keys |
| Anthropic (Claude) | https://console.anthropic.com/keys |
| Deepgram | https://console.deepgram.com |
| ElevenLabs | https://elevenlabs.io/app/settings/api-keys |
| Cartesia | https://play.cartesia.ai |
