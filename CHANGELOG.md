# Changelog

All notable changes to VOID are documented here.

## [2.0.0] - 2026-12-17

### Added
- **Model tool-calling loop** (`backend/void_backend/tools.py`) — model-driven computer control with permission checks, approval gating, and result truncation
- **Offline text-to-speech** (`backend/void_backend/voice.py`) — pyttsx3-based TTS with `/api/v1/voice/speak` endpoint and companion "Speak Replies" toggle
- **Specialist routing profiles** — FRONTEND, BACKEND, REASONING, VISION, CODING, FAST, QA with keyword-based classification
- **Vision capability** — screen capture, OCR (RapidOCR), multimodal analysis via `/api/v1/vision/*`
- **Memory engine** — SQLite FTS5 with BM25 ranking for semantic search
- **Full API surface** — 30+ endpoints covering tasks, models, providers, permissions, usage, logs, memories, voice, vision, automation
- **WebSocket status stream** — authenticated real-time agent state
- **Security hardening** — DPAPI-encrypted secrets, bearer auth on `/api/v1/*`, body cap while streaming, Origin validation, docs disabled
- **Companion V2 UI** — floating icon, task panel, approval dashboard, design tokens, auto-speak
- **Packaging** — PyInstaller spec for `void-backend.exe` (console) + `void-companion.exe` (windowed)
- **Documentation** — complete README, `.env.example`, CONTRIBUTING, issue/PR templates

### Fixed
- **Profile classification** — word-boundary matching prevents "windows" → "window" false VISION match; tool-loop prompt no longer leaks tool names
- **WebSocket auth** — token via Authorization header only (no query string); Origin validated
- **Secrets** — API keys never persisted to SQLite; legacy plaintext keys migrate to encrypted store
- **Approval binding** — approvals cover one action only; retries and later model commands need fresh approval; cancel beats concurrent approval
- **Streaming body limit** — `VOID_MAX_BODY_BYTES` enforced while reading ASGI chunks
- **Chat stream backpressure** — unbounded queue + closed flag prevents router-loop block on client disconnect
- **Anthropic parallel tools** — multiple tool results merged into one user message
- **Ollama tool calls** — arguments sent as objects, `tool_call_id` preserved
- **Context trimming** — assistant `tool_calls` and tool results kept together
- **Companion position persistence** — saved on drag release, not every mouse move

### Changed
- **Model providers** — free-tier-first routing; paid models blocked unless `VOID_ALLOW_PAID_MODELS=1`
- **Executor** — allow-listed apps/URLs/args only; no shell construction from model output
- **Dependencies** — `websockets>=14`, optional extras `[vision]`, `[ocr]`, `[voice]`, `[build]`

### Security
- Loopback-only bind by default (`127.0.0.1:8765`)
- Constant-time token comparison
- Rate limiting (240 req/min default)
- Logging redaction (headers, bodies, exceptions)

---

## [1.0.0] - 2024-xx-xx

### Added
- Initial VOID release (pre-V2)
- Basic task engine, local executor, simple chat
- Minimal PySide6 companion

---

*Generated from git history and commit messages. For full details, see `git log --oneline`.*