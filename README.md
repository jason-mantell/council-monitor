# council-monitor

Monitors Maroondah City Council meeting records (agendas, attachments, and
published minutes) and produces resident-focused markdown digests, MongoDB
records, and optional email briefings.

## Pipeline

```
scraper → parser (LiteParse / pdfplumber) → batched LLM (Gemini Free Tier) → MongoDB Atlas / SQLite + Markdown/JSON + Gmail email
```

- **Agendas + Attachments:** Extracted via spatial-layout PDF parsing (LiteParse), scored and summarised in a single batched pass (~2–4 calls instead of ~50), followed by one executive briefing call.
- **Minutes:** Tracked independently from agendas. When unconfirmed/confirmed minutes publish after a meeting, the compact minutes PDF is extracted and summarised in a single LLM call into an *"Outcomes & Resolutions"* digest.
- **Cloud schedule:** `.github/workflows/check.yml` runs twice weekly (Wednesday & Friday mornings Melbourne time) on GitHub Actions, connecting to MongoDB Atlas M0 and emailing you only when something new publishes.

## Prerequisites

- **Python ≥ 3.11** and **[uv](https://github.com/astral-sh/uv)**
- **[LiteParse](https://github.com/run-llama/liteparse)** for PDF parsing:
  ```bash
  brew install run-llama/liteparse/llamaindex-liteparse
  # or
  npm i -g @llamaindex/liteparse
  ```
- **Free-tier API / Cloud accounts** (all $0):
  - **Google AI Studio** (`GEMINI_API_KEY`) for free Gemini Flash inference (or use `--provider claude_cli` locally with Claude Code CLI)
  - **MongoDB Atlas M0** (`MONGODB_URI`) for cloud persistence (optional — falls back automatically to local SQLite if unset)
  - **Gmail App Password** (`GMAIL_ADDRESS`, `GMAIL_APP_PASSWORD`) for email notifications (optional)

## Install

```bash
uv sync
cp config.toml.example config.toml
```

Add credentials to `.env` (gitignored) for local runs, or GitHub Actions Secrets for scheduled cloud runs:

```bash
MONGODB_URI="mongodb+srv://..."
GEMINI_API_KEY="..."
GMAIL_ADDRESS="you@gmail.com"
GMAIL_APP_PASSWORD="xxxx xxxx xxxx xxxx"
# Optional: send notifications to a different recipient
# NOTIFY_TO="other@example.com"
```

## Commands

```bash
# Discover and process any new agendas or newly published minutes
uv run council-monitor check

# Safe dry run (fetches & parses without calling LLM, saving to DB, or emailing)
uv run council-monitor check --dry-run --limit 1

# Specific year, capped to N meetings
uv run council-monitor check --year 2025 --limit 2

# Force-fetch a known meeting ID (agenda + minutes if available)
uv run council-monitor fetch 3174

# Re-run analysis on a tracked meeting
uv run council-monitor digest 3174

# Re-run analysis on every tracked meeting
uv run council-monitor reprocess --limit 3

# List all tracked meetings and their Agenda / Minutes status
uv run council-monitor list

# Verify Gmail SMTP notification settings
uv run council-monitor test-notify

# Show resolved configuration and env status (redacted)
uv run council-monitor config

# Side-by-side parser comparison for a cached meeting
uv run council-monitor compare-parsers 3174
```

### Per-run overrides

- `--provider openai_compat | claude_cli` overrides the LLM provider
- `--storage auto | mongodb | sqlite` overrides the persistence backend
- `--parser liteparse | pdfplumber` overrides the PDF parser engine
- `--backend claude | ollama | keywords` enables legacy two-pass classifier mode
- `--no-notify` suppresses email delivery for a run
- `--skip-minutes` only processes agendas
- `--dry-run` (on `check`) parses & inspects without LLM calls, DB writes, or emails
- `-v` / `--verbose` enables DEBUG logging

## GitHub Actions cloud schedule

`.github/workflows/check.yml` runs every **Wednesday and Friday at 07:00 AEST / 08:00 AEDT** (`0 21 * * 2,4` UTC) and supports manual runs via **Actions → Check Council Meetings → Run workflow**.

Configure these repository secrets in GitHub:
- `MONGODB_URI`
- `LLM_API_KEY` *(or `GEMINI_API_KEY`)*
- `GMAIL_ADDRESS`
- `GMAIL_APP_PASSWORD`
- `NOTIFY_TO` *(optional — defaults to `GMAIL_ADDRESS`)*

## Keeping personal preferences private

`config.toml` and `*.env` are gitignored. Keep personal suburb names, topics, and API keys in your local `config.toml` / `.env`, then run:

```bash
uv run council-monitor sync-interests
```

This stores your `[interests]` profile in MongoDB Atlas (`council_monitor.settings`, `_id: "interests"`), which scheduled GitHub Actions runs load automatically — so the public repository never contains personal preferences.

## Development

```bash
uv run pytest
```
