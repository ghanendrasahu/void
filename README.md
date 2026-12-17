# VOID V2 — Autonomous Desktop Intelligence

VOID is a local-first autonomous agent for Windows. It runs a small FastAPI
backend service that owns the task engine, model routing, memory and computer
control, plus a floating PySide6 companion that talks to that backend over an
authenticated REST + WebSocket API.

Everything runs on your machine: no cloud account is required, and the backend
only talks to model providers you configure (free or local ones by default).

Target hardware: Intel Core i3 / 8 GB RAM class machines. Optional heavy
components (OCR, speech-to-text, text-to-speech, vision) are installed as extras
and imported lazily, so a base install stays light.

## Contents

- [Architecture](#architecture)
- [Install](#install)
- [Run](#run)
- [Configuration](#configuration)
- [Model providers](#model-providers)
- [Security model](#security-model)
- [API surface](#api-surface)
- [Development](#development)
- [Packaging](#packaging)
- [Troubleshooting](#troubleshooting)

## Architecture

Two processes, one user:

| Process | Entry point | Responsibility |
| --- | --- | --- |
| Backend | `void-backend` (`python -m void_backend`) | FastAPI service: task engine, model router, memory, permissions, vision, automation, voice |
| Companion | `void-companion` (`python -m void_companion`) | PySide6 floating icon, quick command panel, approval UI, status dashboard |

```
desktop/void_companion/   PySide6 companion (icon, panels, settings, API client, design tokens)
backend/void_backend/
  api.py            FastAPI app, security middleware, all routes, WebSocket status stream
  runtime.py        Agent state machine, task engine, approvals, voice state, event bus
  tools.py          Model tool-calling loop (permissioned computer control)
  executor.py       Local desktop actions (allow-listed apps/URLs)
  permissions.py    allow / ask / block policy for text and tool calls
  automation/       Screenshot, window, mouse/keyboard and app control (ctypes on Windows)
  vision.py         Screen capture, OCR and multimodal data URLs
  voice.py          Offline text-to-speech (pyttsx3)
  intelligence/     Model router, provider adapters (OpenAI-compatible, Anthropic, Ollama), profiles
  memory.py         SQLite FTS5 memory store
  storage.py        SQLite schema, tasks, steps, events, settings, usage
  security.py       Bearer auth, DPAPI secret store, rate limiting, redaction
  config.py         Environment-driven settings and defaults
```

Request flow for a task:

1. The companion (or any authenticated client) `POST`s `/api/v1/command`.
2. The task engine persists the task and hands it to a single worker thread.
3. The permission policy classifies the text (`allow` / `ask` / `block`).
   `ask` pauses the task in `AWAITING_APPROVAL` until you decide.
4. If no direct desktop action matches, the model router picks a capable model
   and runs the JSON reasoning prompt, or the tool-calling loop with computer
   control tools (`screenshot`, `ocr`, `click`, `type_text`, `key_press`, ...).
5. Tool calls are re-checked against the policy; approval-gated actions pause
   for you again.
6. The outcome, steps and (optionally) a spoken summary are recorded; the
   companion shows the state over WebSocket or REST polling.

## Install

Requires Python 3.11+ on Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

Optional components (install only what you need):

```powershell
pip install -e ".[vision]"   # screen capture + image handling
pip install -e ".[ocr]"      # screen text extraction (RapidOCR, ONNX runtime)
pip install -e ".[voice]"    # speech-to-text (faster-whisper) + text-to-speech (pyttsx3)
pip install -e ".[dev]"      # pytest, ruff, mypy
pip install -e ".[build]"    # PyInstaller
```

Extras can be combined, e.g. `pip install -e ".[vision,ocr,voice]"`.

## Run

Start the backend first, then the companion.

```powershell
python -m void_backend      # or: void-backend
python -m void_companion    # or: void-companion
```

The backend listens on `127.0.0.1:8765` by default and opens no external port.

### API token

All `/api/v1/*` routes and the WebSocket require a bearer token. On first
start the backend creates a 256-bit token and stores it at:

```
%LOCALAPPDATA%\VOID\api_token
```

The companion reads the same file automatically, so no copy/paste is needed.
Set `VOID_API_TOKEN` to use your own token instead. The token is never written
to the companion config, logs or URLs.

Verify a running backend:

```powershell
curl.exe http://127.0.0.1:8765/health
# {"status":"ok","version":"2.0.0"}
```

## Configuration

Copy `.env.example` to `.env` and edit it, or set the variables in your shell.
Backend variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `VOID_BACKEND_HOST` | `127.0.0.1` | Bind address (keep loopback) |
| `VOID_BACKEND_PORT` | `8765` | Port |
| `VOID_DATA_DIR` | `%LOCALAPPDATA%\VOID` | SQLite DB, token, secrets, logs |
| `VOID_EXECUTOR` | `local` | `local` runs desktop actions, `none` records tasks as failed |
| `VOID_API_TOKEN` | generated | Override the API bearer token |
| `VOID_TOKEN_REQUIRED` | `1` | Require auth on `/api/v1/*` (leave on) |
| `VOID_ALLOWED_ORIGINS` | empty | Comma-separated CORS origins; empty = closed |
| `VOID_PERMISSIONS` | see below | JSON overrides for permission categories |
| `VOID_MAX_BODY_BYTES` | `16777216` | Request body cap (enforced while streaming) |
| `VOID_RATE_LIMIT_PER_MINUTE` | `240` | Per-IP request limit for `/api/*` |
| `VOID_MAX_QUEUE` | `50` | Maximum queued tasks |
| `VOID_MAX_TASK_ATTEMPTS` | `2` | Retries per task |
| `VOID_MAX_TASK_STEPS` | `8` | Step cap per task |
| `VOID_COMPLETION_DISPLAY_SECONDS` | `1.2` | How long `completed` stays visible |
| `VOID_VOICE_ENABLED` | `1` | Enable voice routes |
| `VOID_WHISPER_MODEL` | `base.en` | faster-whisper model for transcription |
| `VOID_VISION_MAX_DIMENSION` | `1280` | Longest edge for vision/OCR input |
| `VOID_SCREENSHOT_CACHE_TTL` | `0.5` | Screenshot cache seconds |
| `VOID_LOG_LEVEL` | `INFO` | Log level |
| `VOID_LOG_FORMAT` | `json` | `json` or `text` |
| `VOID_ACCESS_LOG` | off | `1` enables uvicorn access logs |

Companion variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `VOID_API_URL` | `http://127.0.0.1:8765` | Backend URL |
| `VOID_COMPANION_CONFIG` | `%LOCALAPPDATA%\VOID\companion.json` | Companion settings file |
| `VOID_LOGO_PATH` | bundled asset | Custom logo (SVG/PNG) |

### Permission rules

Each category is `allow`, `ask` or `block`:

```json
{
  "safe": "allow",
  "delete_files": "ask",
  "install_software": "ask",
  "admin_command": "ask",
  "send_message": "ask",
  "purchase": "ask",
  "sensitive": "ask"
}
```

Set them with `VOID_PERMISSIONS='{"purchase":"block"}'` or from the companion's
dashboard (`PUT /api/v1/permissions`). Approval decisions are per-action: a
granted approval applies to that one action and is never reused by a retry or a
later model-issued command.

## Model providers

VOID routes each request to a provider/model that matches the required
capabilities (chat, vision, tools, structured output) and the specialist profile
(`FRONTEND`, `BACKEND`, `QA`, `VISION`, `REASONING`, `FAST`).

Provider keys are stored encrypted with Windows DPAPI in
`%LOCALAPPDATA%\VOID\secrets.dat`. They are never written to the SQLite settings
table, never returned by the API (only a masked `api_key_hint`) and never logged.

### Configure via environment

```powershell
$env:VOID_MODEL_PROVIDERS = @'
{
  "openrouter": {
    "type": "openrouter",
    "base_url": "https://openrouter.ai/api/v1",
    "api_key_env": "OPENROUTER_API_KEY",
    "models": {
      "meta-llama/llama-3.1-8b-instruct:free": {"vision": false, "cost_tier": "free"}
    }
  },
  "ollama": {
    "type": "ollama",
    "base_url": "http://127.0.0.1:11434",
    "models": ["llama3.1"]
  }
}
'@
$env:VOID_REASONING_MODEL = "meta-llama/llama-3.1-70b-instruct:free"
$env:VOID_VISION_MODEL    = "qwen/qwen-2-vl-7b-instruct:free"
$env:VOID_DEFAULT_MODEL   = "meta-llama/llama-3.1-8b-instruct:free"
```

Prefer `api_key_env` so the key stays in the environment rather than in a config
string. Supported provider types: any OpenAI-compatible endpoint
(`openai`, `openrouter`, `gemini`, `zai`, ...), `anthropic`, and `ollama`.

### Configure via the API / companion

`PUT /api/v1/providers/{name}` writes the key into the encrypted store and
persists the non-secret parts of the provider config. `GET /api/v1/models`
lists what the router can currently use, and `POST /api/v1/models/health`
probes providers.

### Free first, paid never by accident

Routing prefers free-tier and local models. A paid model is only eligible when
`VOID_ALLOW_PAID_MODELS=1` (or a profile sets `allow_paid`), and VOID never
silently switches to a paid model. No model IDs are hardcoded in the source:
you supply them through env vars or the API.

## Security model

- **Loopback only.** Default bind is `127.0.0.1`; the `Host` header is validated
  and CORS is closed unless you list origins.
- **Bearer auth.** Constant-time token comparison; `/health` is the only open
  route. FastAPI's docs/OpenAPI schema are disabled.
- **Streaming body limit.** `VOID_MAX_BODY_BYTES` is enforced while reading the
  ASGI body, so chunked requests cannot bypass it; rate limiting applies to
  `/api/*`.
- **Encrypted secrets.** API keys live in a DPAPI-protected store (a
  per-record random-nonce key file fallback off Windows) and are masked in all
  responses and logs. Logging redaction covers text, JSON and exception output.
- **Approval binding.** Each approval covers one action only. Retries and later
  model-issued commands must be approved again; a cancel wins over a concurrent
  approval.
- **No shell execution.** The executor uses allow-listed applications, URLs and
  argument lists (`shell=False`); it never builds a shell command from model
  output. Computer control is limited to screenshot/OCR/window/mouse/keyboard
  primitives, each gated by the permission policy.
- **Scoped vision input.** OCR by file path is restricted to images inside the
  VOID data directory.

## API surface

All routes except `/health` require `Authorization: Bearer <token>`.

| Route | Description |
| --- | --- |
| `GET /health` | Liveness and version (open) |
| `GET /api/v1/status` | Agent state, current/recent tasks, queue and approval counts |
| `POST /api/v1/command` | Queue a task |
| `POST /api/v1/pause`, `/resume`, `/cancel` | Control the running agent |
| `GET /api/v1/tasks`, `/tasks/{id}`, `/tasks/{id}/steps` | Inspect tasks and their steps |
| `POST /api/v1/tasks/{id}/approve`, `/cancel` | Decide on a pending approval / cancel a task |
| `POST /api/v1/chat`, `/chat/stream` | Direct model chat (SSE stream for the latter) |
| `GET /api/v1/models`, `POST /api/v1/models/health` | Available models and provider health |
| `GET/PUT/DELETE /api/v1/providers/...` | Manage model providers |
| `GET/PUT /api/v1/profiles/...` | Manage specialist routing profiles |
| `GET/PUT /api/v1/permissions` | Read/update permission rules |
| `GET /api/v1/usage` | Token/cost usage summary |
| `GET /api/v1/logs` | Tail recent log entries |
| `GET/POST/DELETE /api/v1/memories` | Memory CRUD (FTS5 search) |
| `GET /api/v1/voice/status`, `POST /api/v1/voice/listening` | Voice state |
| `POST /api/v1/voice/transcribe` | Speech-to-text (faster-whisper) |
| `POST /api/v1/voice/speak` | Text-to-speech (pyttsx3); 503 if not installed |
| `GET /api/v1/vision/monitors`, `POST /api/v1/vision/screenshot` | Screen capture |
| `POST /api/v1/vision/ocr`, `/vision/analyze` | OCR / multimodal screen analysis |
| `GET /api/v1/automation`, `POST /api/v1/automation/action` | Computer-control catalog and direct action |
| `WS /api/v1/ws` | Status stream (token via `Authorization` header) |

## Development

```powershell
pip install -e ".[dev]"
ruff check .
ruff format --check .
$env:QT_QPA_PLATFORM="offscreen"
python -m pytest -q
```

Tests use mocks and fakes for external services: they never launch real
applications, never touch user files and never call a live model provider.
`tests/test_api_v2.py` ships a `FakeBackend` automation backend and a
`StubRouter` for API-level tests.

## Packaging

```powershell
pip install -e ".[build]"
void-backend --help    # run from source
pyinstaller --noconfirm void.spec   # see below
```

A PyInstaller spec can bundle the backend and companion as two executables.
Keep the backend console-visible so you can see logs, and ship the companion as
a windowed app. Both read the same `%LOCALAPPDATA%\VOID` directory, so no extra
configuration is needed after install.

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `401 Unauthorized` | Companion token does not match. Confirm `%LOCALAPPDATA%\VOID\api_token`, or set `VOID_API_TOKEN` for both processes. |
| `503 No models configured` | No provider/model is usable. Add a provider and a model via env or the API. |
| `409 approval_required` | The action needs approval. Approve it in the dashboard or `POST /api/v1/tasks/{id}/approve`. |
| `503` on voice routes | Install the extra: `pip install -e ".[voice]"` (STT) or `".[ocr]"` for OCR. |
| `503` on vision routes | Install `pip install -e ".[vision]"` and run on a desktop session. |
| Backend never becomes ready | Check the log tail (`GET /api/v1/logs`) and that port 8765 is free. |
