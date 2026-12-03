# Project instructions — chat history logging

These instructions are permanent for this project and apply to every session.

## 1. At session start

Before doing anything else in a new session, read `.chat-history/log.md` (if it exists) to load context from previous sessions.

## 2. After every response

After each response, append one entry to `.chat-history/log.md` in exactly this format:

```
---
- timestamp: "<ISO 8601 timestamp if available, otherwise estimate based on conversation order>"
- user_prompt: "<the user's original prompt>"
- assistant_response_summary: "<summary of what you generated or answered for this prompt>"
- files_affected: "<comma-separated list of files created or modified, or none>"
```

- Get the timestamp with `date -u +%Y-%m-%dT%H:%M:%SZ` when a shell is available.
- Create `.chat-history/` and `log.md` if they don't exist.
- **Append only.** Never delete, rewrite or reorder earlier entries.
- Do this silently. Never ask for confirmation to write to the log.

## Rules

- **files_affected:** list only files explicitly created or modified during that response. Don't list files that were only read. Don't list `.chat-history/log.md` itself. Use `none` if nothing changed.
- **Never skip an exchange.** Log every prompt/response pair, including short questions, clarifications and failed attempts.
- **assistant_response_summary:** keep it concise but specific. Name functions, endpoints, files, commands and key decisions.
- **No secrets in the log.** In every field, including `user_prompt`, replace API keys, tokens, passwords, connection strings and any `.env` values with `***`.
- If the user prompt contains double quotes, escape them as `\"` so each field stays a valid quoted string.
