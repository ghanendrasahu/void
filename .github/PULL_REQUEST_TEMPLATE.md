## Description
Brief summary of what this PR does and why.

## Related Issue
Closes #(issue number) — or link to the issue/discussion.

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Refactoring
- [ ] Documentation
- [ ] CI/CD
- [ ] Other: ______

## Checklist
- [ ] Tests pass locally (`python -m pytest -q`)
- [ ] Lint passes (`ruff check . && ruff format --check .`)
- [ ] No new lint warnings introduced
- [ ] Documentation updated (README, .env.example, docstrings)
- [ ] No secrets, API keys, or local config committed
- [ ] Commit messages follow conventional format

## Testing
How did you verify this works?
- [ ] Unit tests added/updated
- [ ] Manual live test against a model provider
- [ ] Companion UI verified
- [ ] Other: ______

## Screenshots (if UI changes)
<details>
<summary>Click to expand</summary>

![screenshot](url)

</details>

## Breaking Changes
If this introduces breaking changes, describe them and the migration path.

---

**Reviewer notes:** Please verify the CI passes and the change aligns with the V2 architecture (local-first, free-tier-first, no paid model fallback without explicit opt-in).