# Contributing to VOID

Thank you for contributing! VOID is a local-first autonomous desktop agent for Windows. We prioritize:

- **Local-first**: No cloud account required; everything runs on your machine
- **Free-tier-first**: Prefer free models; paid models never selected without explicit opt-in
- **Low resource use**: Target hardware i3-1115G4 / 8 GB RAM
- **Security**: Encrypted secrets, approval gates, no shell execution

## Quick Start

```powershell
# Clone
git clone https://github.com/ghanendrasahu/void.git
cd void

# Create environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install with dev tools
pip install -e ".[dev]"

# Run tests
$env:QT_QPA_PLATFORM="offscreen"
python -m pytest -q

# Lint
ruff check .
ruff format --check .

# Start backend
python -m void_backend

# Start companion (separate terminal)
python -m void_companion
```

## Optional Extras

```powershell
pip install -e ".[vision]"   # screen capture + image handling
pip install -e ".[ocr]"      # RapidOCR (ONNX)
pip install -e ".[voice]"    # faster-whisper + pyttsx3
pip install -e ".[build]"    # PyInstaller
# Combine: pip install -e ".[vision,ocr,voice]"
```

## Development Workflow

1. **Branch from `main`**: `git checkout -b feat/your-feature`
2. **Write tests first** — TDD is preferred
3. **Run the full suite**: `python -m pytest -q`
4. **Lint**: `ruff check . && ruff format --check .`
5. **Open a PR** against `main` with a clear description
6. **CI must pass** before merge

## Commit Convention

We use [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add new computer control tool
fix(security): tighten WebSocket origin validation
docs: update README with vision setup
refactor(tools): extract ToolLoop into separate module
test: add regression test for profile classification
chore(deps): bump websockets to >=14
```

## Architecture Overview

```
backend/void_backend/          FastAPI service
  api.py                       Routes, middleware, WebSocket
  runtime.py                   Agent state machine, task engine
  tools.py                     Model tool-calling loop
  automation/                  Screen, window, mouse, keyboard
  vision.py                    Capture, OCR, multimodal
  voice.py                     Offline TTS (pyttsx3)
  intelligence/                Router, providers, profiles, memory
  storage.py                   SQLite schema (tasks, steps, settings)
  security.py                  Auth, DPAPI secrets, rate limiting
  config.py                    Environment-driven settings

desktop/void_companion/        PySide6 floating UI
  app.py                       Main window, panels, status
  api_client.py                Authenticated REST + WS client
  widgets.py                   Draggable icon, settings dialog
  theme.py                     Design tokens (single source)
  config.py                    Companion settings
```

## Adding a Provider

1. Add to `DEFAULT_BASE_URLS` / `DEFAULT_KEY_ENVS` in `providers.py` if new type
2. Extend `parse_provider_config` in `config.py` if new config fields
3. Add tests in `test_intelligence.py` (mocked, no live calls)
4. Update `.env.example` and `README.md`

## Adding a Computer-Control Tool

1. Add `_do_<name>` method in `automation/service.py`
2. Add schema to `TOOL_DEFINITIONS` in same file
3. Add permission check in `assess` method
4. Add test in `test_tools_v2.py` (use `FakeBackend`)

## Security

- Never commit API keys, tokens, or local DB files
- All provider keys go through `SecretStore` (DPAPI on Windows)
- Report security issues via GitHub Security Advisories, not public issues

## Issue / PR Guidelines

- Use the issue templates
- Search existing issues before filing
- PRs must pass CI (lint + 185+ tests)
- Keep PRs focused; one logical change per PR
- Update docs when behavior changes

## Release Process

Maintainers only:
1. `gh workflow run release.yml -f version=vX.Y.Z -f notes="..."`
2. CI builds, tags, creates GitHub Release with `void-backend.exe` + `void-companion.exe`
3. SHA256 checksums included

## Questions?

Open a Discussion or issue — we're happy to help!