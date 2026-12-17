# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 2.0.x   | :white_check_mark: |
| < 2.0   | :x:                |

## Reporting a Vulnerability

**Please do not open a public issue for security vulnerabilities.**

Report vulnerabilities privately via GitHub Security Advisories:

1. Go to the repository's **Security** tab
2. Click **Report a vulnerability**
3. Describe the issue, impact, and reproduction steps

You can also email the maintainer directly if preferred.

We aim to acknowledge reports within **72 hours** and provide a fix or
mitigation plan within **14 days**.

## Security Model

VOID is designed for local-first operation on a user's own machine.

### Trust boundaries
- The backend binds to `127.0.0.1` by default — it is not network-exposed
- All `/api/v1/*` routes and the WebSocket require a bearer token
- `/health` is the only open route
- Model output is never passed to a shell; the executor uses allow-listed
  applications, URLs and argument lists

### Secrets
- Provider API keys are stored DPAPI-encrypted on Windows
  (`%LOCALAPPDATA%\VOID\secrets.dat`), never in SQLite settings
- Keys are never returned by the API (only a masked hint), never logged
- The API token is a 256-bit value in `%LOCALAPPDATA%\VOID\api_token`
  (or `VOID_API_TOKEN`), compared in constant time
- The token is never placed in URLs or query strings

### Approvals
- Every privileged action is gated by the permission policy
- An approval covers exactly one action and one attempt
- Retries and later model-issued commands require fresh approval
- A cancel always wins over a concurrent approval

### Known limitations
- The local companion and backend share the same user account; VOID does not
  defend against a compromised local process running as that user
- OCR by file path is restricted to the VOID data directory
- `LocalKeyProtector` (non-Windows fallback) is a keyed stream cipher and is
  not as strong as DPAPI; Windows DPAPI is the supported path
