"""CLI entry point using Typer."""

import logging
import os
import time
from datetime import date as _date
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .analyst import Analyst
from .classifier import Classifier
from .config import load_config, resolve_paths
from .digest_writer import write_digest, write_digest_json
from .llm import build_llm_client
from .models import DigestResult, Meeting
from .notifier import send_digest_email, send_test_email
from .parser_minutes import extract_minutes_text
from .scraper import Scraper
from .state import Store, open_store, resolve_storage_backend

app = typer.Typer(help="Monitor Maroondah City Council meeting records.")
console = Console()

DEFAULT_CONFIG_PATH = Path("config.toml")

_BACKEND_HELP = "Override legacy classifier backend: claude | ollama | keywords (disables single-pass)"
_PARSER_HELP = "Override parser engine: liteparse | pdfplumber"
_PROVIDER_HELP = "Override LLM provider: openai_compat | claude_cli"
_STORAGE_HELP = "Override storage backend: auto | mongodb | sqlite"


def _get_config(config_path: Path) -> dict:
    cfg = load_config(config_path)
    return resolve_paths(cfg)


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _get_parser_module(cfg: dict):
    engine = cfg.get("parser", {}).get("engine", "liteparse")
    if engine == "liteparse":
        from . import parser_liteparse as mod
        return mod
    if engine == "pdfplumber":
        from . import parser as mod
        return mod
    raise typer.BadParameter(f"Unknown parser engine: {engine!r} (use liteparse or pdfplumber)")


def _apply_overrides(
    cfg: dict,
    *,
    backend: Optional[str] = None,
    parser: Optional[str] = None,
    provider: Optional[str] = None,
    storage: Optional[str] = None,
    no_notify: bool = False,
) -> dict:
    if backend is not None:
        if backend not in ("claude", "ollama", "keywords"):
            console.print(f"[red]Invalid --backend {backend!r}; choose claude, ollama, or keywords.[/red]")
            raise typer.Exit(2)
        cfg.setdefault("classifier", {})["backend"] = backend
        cfg.setdefault("llm", {})["single_pass"] = False

    if parser is not None:
        if parser not in ("liteparse", "pdfplumber"):
            console.print(f"[red]Invalid --parser {parser!r}; choose liteparse or pdfplumber.[/red]")
            raise typer.Exit(2)
        cfg.setdefault("parser", {})["engine"] = parser

    if provider is not None:
        if provider not in ("openai_compat", "claude_cli"):
            console.print(f"[red]Invalid --provider {provider!r}; choose openai_compat or claude_cli.[/red]")
            raise typer.Exit(2)
        cfg.setdefault("llm", {})["provider"] = provider

    if storage is not None:
        if storage not in ("auto", "mongodb", "sqlite"):
            console.print(f"[red]Invalid --storage {storage!r}; choose auto, mongodb, or sqlite.[/red]")
            raise typer.Exit(2)
        cfg.setdefault("storage", {})["backend"] = storage

    if no_notify:
        cfg.setdefault("notifications", {})["enabled"] = False

    return cfg


def _resolve_models(cfg: dict) -> tuple[str, str]:
    llm_cfg = cfg.get("llm", {})
    analysis_cfg = cfg.get("analysis", {})
    provider = llm_cfg.get("provider", "openai_compat")
    if provider == "claude_cli":
        item_model = analysis_cfg.get("item_model", "claude-haiku-4-5")
        digest_model = analysis_cfg.get("digest_model", "claude-sonnet-4-6")
        # If analysis_cfg still holds Gemini model names while overriding to claude_cli, default sensibly
        if item_model.startswith("gemini"):
            item_model = "claude-haiku-4-5"
        if digest_model.startswith("gemini"):
            digest_model = "claude-sonnet-4-6"
        return item_model, digest_model
    return (
        llm_cfg.get("item_model") or analysis_cfg.get("item_model", "gemini-3.5-flash-lite"),
        llm_cfg.get("digest_model") or analysis_cfg.get("digest_model", "gemini-3.8-flash"),
    )


def _build_classifier(cfg: dict) -> Classifier:
    clf_cfg = cfg["classifier"]
    interests = cfg["interests"]
    return Classifier(
        backend=clf_cfg["backend"],
        keywords=interests["keywords"],
        topics=interests["topics"],
        fallback_to_keywords=clf_cfg.get("fallback_to_keywords", True),
        claude_model=clf_cfg.get("claude_model", "claude-haiku-4-5"),
        ollama_url=clf_cfg.get("ollama_url", "http://localhost:11434/v1/chat/completions"),
        ollama_model=clf_cfg.get("ollama_model", "llama3.2"),
        ollama_timeout=float(clf_cfg.get("ollama_timeout", 120.0)),
    )


def _load_store_interests(cfg: dict, store: Store) -> dict:
    """Merge interests stored in MongoDB Atlas (if present) into resolved config."""
    remote = store.get_interests()
    if not remote:
        return cfg
    interests = cfg.setdefault("interests", {})
    # Env var overrides still take precedence if explicitly set
    if not os.environ.get("INTEREST_FOCUS") and remote.get("focus_area"):
        interests["focus_area"] = remote["focus_area"]
    if not os.environ.get("INTEREST_KEYWORDS") and remote.get("keywords"):
        interests["keywords"] = remote["keywords"]
    if not os.environ.get("INTEREST_TOPICS") and remote.get("topics"):
        interests["topics"] = remote["topics"]
    return cfg


def _build_analyst(cfg: dict) -> Analyst:
    llm_cfg = cfg.get("llm", {})
    analysis_cfg = cfg.get("analysis", {})
    interests_cfg = cfg.get("interests", {})
    item_model, digest_model = _resolve_models(cfg)
    client = build_llm_client(cfg)
    return Analyst(
        item_model=item_model,
        digest_model=digest_model,
        max_tokens_per_item=int(analysis_cfg.get("max_tokens_per_item", 4000)),
        llm_client=client,
        batch_max_chars=int(llm_cfg.get("batch_max_chars", 48000)),
        batch_max_items=int(llm_cfg.get("batch_max_items", 12)),
        focus_area=interests_cfg.get("focus_area", "local residents"),
    )


@app.command()
def check(
    config: Path = typer.Option(DEFAULT_CONFIG_PATH, help="Path to config.toml"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Parse and inspect without calling LLM, saving, or emailing"),
    limit: int = typer.Option(0, "--limit", help="Process at most N meetings with pending work (0 = all)"),
    year: Optional[int] = typer.Option(None, "--year", help="Fetch meetings for a specific year (e.g. 2025)"),
    backend: Optional[str] = typer.Option(None, "--backend", help=_BACKEND_HELP),
    parser: Optional[str] = typer.Option(None, "--parser", help=_PARSER_HELP),
    provider: Optional[str] = typer.Option(None, "--provider", help=_PROVIDER_HELP),
    storage: Optional[str] = typer.Option(None, "--storage", help=_STORAGE_HELP),
    no_notify: bool = typer.Option(False, "--no-notify", help="Disable email notifications for this run"),
    skip_minutes: bool = typer.Option(False, "--skip-minutes", help="Only process new agendas, skip minutes"),
):
    """Run the full pipeline for any new agendas or newly published minutes."""
    _setup_logging(verbose)
    cfg = _apply_overrides(
        _get_config(config),
        backend=backend,
        parser=parser,
        provider=provider,
        storage=storage,
        no_notify=no_notify,
    )
    if skip_minutes:
        cfg.setdefault("analysis", {})["track_minutes"] = False
    _run_pipeline(cfg, dry_run=dry_run, limit=limit, year=year)


@app.command()
def fetch(
    meeting: int = typer.Argument(..., help="Meeting ID to force-fetch"),
    config: Path = typer.Option(DEFAULT_CONFIG_PATH),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
    year: Optional[int] = typer.Option(None, "--year", help="Index year if meeting is historical"),
    backend: Optional[str] = typer.Option(None, "--backend", help=_BACKEND_HELP),
    parser: Optional[str] = typer.Option(None, "--parser", help=_PARSER_HELP),
    provider: Optional[str] = typer.Option(None, "--provider", help=_PROVIDER_HELP),
    storage: Optional[str] = typer.Option(None, "--storage", help=_STORAGE_HELP),
    no_notify: bool = typer.Option(False, "--no-notify", help="Disable email notifications"),
    include_minutes: bool = typer.Option(True, "--minutes/--no-minutes", help="Also process minutes if published"),
):
    """Force-fetch and analyse a specific meeting by ID."""
    _setup_logging(verbose)
    cfg = _apply_overrides(
        _get_config(config),
        backend=backend,
        parser=parser,
        provider=provider,
        storage=storage,
        no_notify=no_notify,
    )

    with Scraper(cfg["source"]["base_url"], Path(cfg["source"]["cache_dir"])) as scraper:
        html = scraper.fetch_index(year=year)
        meetings = scraper.parse_meetings(html)

    target = next((m for m in meetings if m.id == meeting), None)
    if not target:
        console.print(f"[red]Meeting {meeting} not found in index.[/red]")
        raise typer.Exit(1)

    console.print(f"Found meeting {meeting}: {target.type_label} on {target.date_str}")
    with open_store(cfg) as store:
        _load_store_interests(cfg, store)
        _process_agenda(target, cfg, store, force=True)
        if include_minutes and target.minutes_url:
            _process_minutes(target, cfg, store, force=True)


@app.command()
def digest(
    meeting: int = typer.Argument(..., help="Meeting ID to re-analyse"),
    config: Path = typer.Option(DEFAULT_CONFIG_PATH),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
    backend: Optional[str] = typer.Option(None, "--backend", help=_BACKEND_HELP),
    parser: Optional[str] = typer.Option(None, "--parser", help=_PARSER_HELP),
    provider: Optional[str] = typer.Option(None, "--provider", help=_PROVIDER_HELP),
    storage: Optional[str] = typer.Option(None, "--storage", help=_STORAGE_HELP),
    no_notify: bool = typer.Option(False, "--no-notify", help="Disable email notifications"),
    include_minutes: bool = typer.Option(True, "--minutes/--no-minutes", help="Also re-run minutes if published"),
):
    """Re-run analysis on a previously tracked meeting (uses cached PDFs when available)."""
    _setup_logging(verbose)
    cfg = _apply_overrides(
        _get_config(config),
        backend=backend,
        parser=parser,
        provider=provider,
        storage=storage,
        no_notify=no_notify,
    )

    with open_store(cfg) as store:
        _load_store_interests(cfg, store)
        meta = store.get_meeting_metadata(meeting)
        if not meta:
            console.print(f"[red]Meeting {meeting} not found in store. Run 'fetch' first.[/red]")
            raise typer.Exit(1)

        meeting_year = int(meta["date"][:4])
        year_arg = None if meeting_year == _date.today().year else meeting_year

        with Scraper(cfg["source"]["base_url"], Path(cfg["source"]["cache_dir"])) as scraper:
            html = scraper.fetch_index(year=year_arg)
            meetings = scraper.parse_meetings(html)

        target = next((m for m in meetings if m.id == meeting), None)
        if not target:
            console.print(f"[red]Meeting {meeting} not in {meeting_year} index.[/red]")
            raise typer.Exit(1)

        _process_agenda(target, cfg, store)
        if include_minutes and target.minutes_url:
            _process_minutes(target, cfg, store)


@app.command()
def reprocess(
    config: Path = typer.Option(DEFAULT_CONFIG_PATH),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
    backend: Optional[str] = typer.Option(None, "--backend", help=_BACKEND_HELP),
    parser: Optional[str] = typer.Option(None, "--parser", help=_PARSER_HELP),
    provider: Optional[str] = typer.Option(None, "--provider", help=_PROVIDER_HELP),
    storage: Optional[str] = typer.Option(None, "--storage", help=_STORAGE_HELP),
    no_notify: bool = typer.Option(True, "--no-notify/--notify", help="Suppress notifications while reprocessing"),
    limit: int = typer.Option(0, "--limit", help="Process at most N meetings (0 = all)"),
):
    """Re-run analysis on all previously seen meetings."""
    _setup_logging(verbose)
    cfg = _apply_overrides(
        _get_config(config),
        backend=backend,
        parser=parser,
        provider=provider,
        storage=storage,
        no_notify=no_notify,
    )

    with open_store(cfg) as store:
        _load_store_interests(cfg, store)
        all_metas = store.all_meetings()
        if not all_metas:
            console.print("[yellow]No meetings in store.[/yellow]")
            return

        years = sorted({m["date"][:4] for m in all_metas}, reverse=True)
        ids_wanted = {m["id"] for m in all_metas}
        console.print(f"Found {len(all_metas)} meeting(s) across years: {', '.join(years)}")

        meeting_lookup: dict[int, Meeting] = {}
        current_year = str(_date.today().year)
        with Scraper(cfg["source"]["base_url"], Path(cfg["source"]["cache_dir"])) as scraper:
            for year in years:
                console.print(f"Fetching index for {year}...")
                html = scraper.fetch_index(year=None if year == current_year else int(year))
                for m in scraper.parse_meetings(html):
                    if m.id in ids_wanted:
                        meeting_lookup[m.id] = m

        found = [meeting_lookup[m["id"]] for m in all_metas if m["id"] in meeting_lookup]
        missing = [m for m in all_metas if m["id"] not in meeting_lookup]
        if missing:
            console.print(
                f"[yellow]Could not find {len(missing)} meeting(s) in current index (may have been removed).[/yellow]"
            )

        if limit:
            found = found[:limit]

        console.print(f"Reprocessing {len(found)} meeting(s)...")
        track_minutes = cfg.get("analysis", {}).get("track_minutes", True)
        for meeting in found:
            _process_agenda(meeting, cfg, store)
            if track_minutes and meeting.minutes_url:
                _process_minutes(meeting, cfg, store)


@app.command(name="list")
def list_cmd(
    config: Path = typer.Option(DEFAULT_CONFIG_PATH),
    storage: Optional[str] = typer.Option(None, "--storage", help=_STORAGE_HELP),
):
    """List meetings tracked in the store and their agenda/minutes status."""
    cfg = _apply_overrides(_get_config(config), storage=storage)
    backend = resolve_storage_backend(cfg)

    with open_store(cfg) as store:
        rows = store.all_meetings()

    if not rows:
        console.print(f"[yellow]No meetings in {backend} store. Run 'check' to populate.[/yellow]")
        return

    table = Table(title=f"Meetings ({len(rows)}) — {backend}", show_header=True)
    table.add_column("ID")
    table.add_column("Date")
    table.add_column("Type")
    table.add_column("Agenda")
    table.add_column("Minutes")
    table.add_column("Digest")
    for r in rows:
        agn_status = "[green]done[/green]" if r.get("processed_at") else "[yellow]pending[/yellow]"
        min_status = "[green]done[/green]" if r.get("minutes_processed_at") else "[dim]—[/dim]"
        digest_file = r.get("digest_path") or ""
        table.add_row(
            str(r["id"]),
            r["date"],
            r["type"],
            agn_status,
            min_status,
            Path(digest_file).name if digest_file else "—",
        )
    console.print(table)


@app.command(name="test-notify")
def test_notify_cmd(
    config: Path = typer.Option(DEFAULT_CONFIG_PATH),
):
    """Send a test email via Gmail SMTP to verify credentials."""
    _get_config(config)  # loads .env
    send_test_email()
    console.print("[green]Test email sent successfully.[/green]")


@app.command(name="sync-interests")
def sync_interests_cmd(
    config: Path = typer.Option(DEFAULT_CONFIG_PATH),
    storage: Optional[str] = typer.Option(None, "--storage", help=_STORAGE_HELP),
):
    """Upload [interests] from local config.toml into MongoDB Atlas settings collection."""
    cfg = _apply_overrides(_get_config(config), storage=storage)
    backend = resolve_storage_backend(cfg)
    if backend != "mongodb":
        console.print("[red]sync-interests requires MongoDB storage (set MONGODB_URI or --storage mongodb).[/red]")
        raise typer.Exit(1)
    interests = cfg.get("interests", {})
    with open_store(cfg) as store:
        store.save_interests(interests)
    console.print(
        f"[green]Synced interests to MongoDB Atlas[/green] "
        f"(focus_area={interests.get('focus_area')!r}, "
        f"{len(interests.get('keywords', []))} keywords, "
        f"{len(interests.get('topics', []))} topics)."
    )


@app.command(name="compare-parsers")
def compare_parsers_cmd(
    meeting: int = typer.Argument(..., help="Meeting ID (must already be in cache)"),
    config: Path = typer.Option(DEFAULT_CONFIG_PATH),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Run pdfplumber and LiteParse parsers on a cached meeting; print side-by-side."""
    _setup_logging(verbose)
    cfg = _get_config(config)
    cache_dir = Path(cfg["source"]["cache_dir"])

    agn = next(cache_dir.glob(f"*AGN_{meeting}*.PDF"), None)
    att = next(cache_dir.glob(f"*ATT_{meeting}*.PDF"), None)
    if not agn:
        console.print(f"[red]No cached agenda PDF found for meeting {meeting} in {cache_dir}.[/red]")
        raise typer.Exit(1)

    from . import parser as parser_pdf
    from . import parser_liteparse as parser_lp

    console.print(f"\n[bold]Agenda PDF:[/bold] {agn.name}")
    t = time.monotonic()
    pdf_agn = parser_pdf.extract_agenda_items(meeting, agn)
    pdf_agn_s = time.monotonic() - t
    t = time.monotonic()
    lp_agn = parser_lp.extract_agenda_items(meeting, agn)
    lp_agn_s = time.monotonic() - t
    _print_compare_table("Agenda items", pdf_agn, lp_agn, pdf_agn_s, lp_agn_s)

    if att:
        console.print(f"\n[bold]Attachments PDF:[/bold] {att.name}")
        t = time.monotonic()
        pdf_att = parser_pdf.extract_attachment_items(meeting, att)
        pdf_att_s = time.monotonic() - t
        t = time.monotonic()
        lp_att = parser_lp.extract_attachment_items(meeting, att)
        lp_att_s = time.monotonic() - t
        _print_compare_table("Attachment items", pdf_att, lp_att, pdf_att_s, lp_att_s)


def _print_compare_table(header: str, pdf_items, lp_items, pdf_secs: float, lp_secs: float) -> None:
    title = (
        f"{header}: "
        f"pdfplumber ({len(pdf_items)} items, {pdf_secs:.1f}s) vs "
        f"LiteParse ({len(lp_items)} items, {lp_secs:.1f}s)"
    )
    table = Table(title=title)
    table.add_column("pdfplumber item")
    table.add_column("p")
    table.add_column("LiteParse item")
    table.add_column("p")
    n = max(len(pdf_items), len(lp_items))
    for i in range(n):
        a = pdf_items[i] if i < len(pdf_items) else None
        b = lp_items[i] if i < len(lp_items) else None
        a_str = f"{a.item_no:<14} {a.title[:40]}" if a else "—"
        a_pg = str(a.page_start) if a and a.page_start else ""
        b_str = f"{b.item_no:<14} {b.title[:40]}" if b else "—"
        b_pg = str(b.page_start) if b and b.page_start else ""
        match = a and b and a.item_no == b.item_no and a.title.strip() == b.title.strip()
        style = "" if match else "yellow"
        table.add_row(
            f"[{style}]{a_str}[/{style}]" if style else a_str,
            a_pg,
            f"[{style}]{b_str}[/{style}]" if style else b_str,
            b_pg,
        )
    console.print(table)


def config_cmd(
    config: Path = typer.Option(DEFAULT_CONFIG_PATH),
):
    """Validate and display current configuration and redacted environment status."""
    cfg = _get_config(config)
    table = Table(title="council-monitor config", show_header=True)
    table.add_column("Key")
    table.add_column("Value")
    for section, values in cfg.items():
        if isinstance(values, dict):
            for k, v in values.items():
                table.add_row(f"\\[{section}] {k}", str(v))
        else:
            table.add_row(section, str(values))

    table.add_row("\\[resolved] storage_backend", resolve_storage_backend(cfg))
    api_key_var = cfg.get("llm", {}).get("api_key_env", "GEMINI_API_KEY")
    env_vars = ["MONGODB_URI", api_key_var]
    if "LLM_API_KEY" not in env_vars:
        env_vars.append("LLM_API_KEY")
    env_vars.extend(["GMAIL_ADDRESS", "GMAIL_APP_PASSWORD"])
    for var in env_vars:
        status = "[green]set[/green]" if os.environ.get(var) else "[dim]not set[/dim]"
        table.add_row(f"\\[env] {var}", status)
    console.print(table)


app.command(name="config")(config_cmd)


def _run_pipeline(cfg: dict, dry_run: bool = False, limit: int = 0, year: Optional[int] = None) -> None:
    with Scraper(cfg["source"]["base_url"], Path(cfg["source"]["cache_dir"])) as scraper:
        console.print(f"Fetching meeting index{f' for {year}' if year else ''}...")
        html = scraper.fetch_index(year=year)
        meetings = scraper.parse_meetings(html)

    console.print(f"Found {len(meetings)} meeting(s) in index.")
    track_minutes = cfg.get("analysis", {}).get("track_minutes", True)
    backend = resolve_storage_backend(cfg)

    with open_store(cfg) as store:
        _load_store_interests(cfg, store)
        work: list[tuple[Meeting, bool, bool]] = []
        for m in meetings:
            need_agenda = not store.is_agenda_seen(m.id)
            need_minutes = bool(track_minutes and m.minutes_url and not store.is_minutes_seen(m.id))
            if need_agenda or need_minutes:
                work.append((m, need_agenda, need_minutes))

        console.print(
            f"Storage: [cyan]{backend}[/cyan] · {len(work)} meeting(s) with pending work."
        )
        if not work:
            console.print("[green]Everything up to date.[/green]")
            return

        if limit:
            work = work[:limit]

        for meeting, need_agenda, need_minutes in work:
            if need_agenda:
                _process_agenda(meeting, cfg, store, dry_run=dry_run)
            if need_minutes:
                _process_minutes(meeting, cfg, store, dry_run=dry_run)


def _maybe_notify(result: DigestResult, cfg: dict) -> None:
    notif_cfg = cfg.get("notifications", {})
    if not notif_cfg.get("enabled", True):
        return
    if notif_cfg.get("provider", "gmail") != "gmail":
        return
    try:
        sent = send_digest_email(result)
        if sent:
            console.print("[green]Notification email sent.[/green]")
    except Exception as exc:
        console.print(f"[yellow]Email notification failed (continuing): {exc}[/yellow]")


def _process_agenda(
    meeting: Meeting,
    cfg: dict,
    store: Store,
    force: bool = False,
    dry_run: bool = False,
) -> None:
    console.print(f"\n[bold]Processing Agenda: {meeting.type_label} — {meeting.date_str} (ID {meeting.id})[/bold]")

    cache_dir = Path(cfg["source"]["cache_dir"])
    digest_dir = Path(cfg["source"]["digest_dir"])
    threshold = float(cfg["analysis"]["interest_threshold"])
    keywords = cfg["interests"]["keywords"]
    topics = cfg["interests"]["topics"]

    with Scraper(cfg["source"]["base_url"], cache_dir) as scraper:
        agenda_path = scraper.download_pdf(meeting.agenda_url, force=force)
        att_path = None
        if meeting.attachments_url:
            att_path = scraper.download_pdf(meeting.attachments_url, force=force)

    parser_mod = _get_parser_module(cfg)
    engine = cfg.get("parser", {}).get("engine", "liteparse")
    console.print(f"Agenda downloaded: {agenda_path.name} (parser: [cyan]{engine}[/cyan])")
    items = parser_mod.extract_agenda_items(meeting.id, agenda_path)
    console.print(f"Extracted {len(items)} agenda items.")

    if att_path:
        att_items = parser_mod.extract_attachment_items(meeting.id, att_path)
        for ai in att_items:
            ai.doc_type = "attachment"
        console.print(f"Extracted {len(att_items)} attachment items.")
        items = items + att_items

    if not items:
        console.print("[yellow]No items extracted — marking agenda seen so it won't retry forever.[/yellow]")
        if not dry_run:
            store.mark_seen(meeting)
        return

    single_pass = cfg.get("llm", {}).get("single_pass", True)

    if dry_run:
        with Classifier(backend="keywords", keywords=keywords, topics=topics) as clf:
            scored = clf.score_items(items)
        _print_scores(scored)
        console.print("[dim]Dry run — skipping LLM analysis, storage write, and email.[/dim]")
        return

    if single_pass:
        provider = cfg.get("llm", {}).get("provider", "openai_compat")
        item_model, digest_model = _resolve_models(cfg)
        console.print(
            f"Single-pass batched analysis via [cyan]{provider}[/cyan] "
            f"(items: {item_model}, digest: {digest_model})..."
        )
        t0 = time.monotonic()
        with _build_analyst(cfg) as analyst:
            def _log_batch(idx: int, total: int, batch) -> None:
                console.print(f"  [dim]Batch {idx}/{total} complete ({len(batch)} items)[/dim]")

            scored = analyst.analyse_items_batched(
                items,
                keywords=keywords,
                topics=topics,
                update_scores=True,
                on_batch_done=_log_batch,
            )
            high = [i for i in scored if i.score >= threshold]
            low = [i for i in scored if i.score < threshold]
            console.print(
                f"Analysed {len(scored)} items in {time.monotonic() - t0:.1f}s "
                f"({len(high)} above threshold {threshold}, {len(low)} below)."
            )

            t1 = time.monotonic()
            result = analyst.produce_digest(meeting, high, low)
            console.print(f"[dim]Digest produced in {time.monotonic() - t1:.1f}s[/dim]")
    else:
        backend_label = cfg["classifier"]["backend"]
        console.print(f"Classifying via [cyan]{backend_label}[/cyan] backend...")
        with _build_classifier(cfg) as classifier:
            scored = classifier.score_items(items)

        high = [i for i in scored if i.score >= threshold]
        low = [i for i in scored if i.score < threshold]
        console.print(f"Classified: {len(high)} above threshold ({threshold}), {len(low)} below — all will be analysed.")

        with _build_analyst(cfg) as analyst:
            for item in scored:
                t0 = time.monotonic()
                analyst.analyse_item(item, keywords=keywords, topics=topics)
                elapsed = time.monotonic() - t0
                rating = item.rating or "?"
                console.print(
                    f"  [dim]{elapsed:5.1f}s[/dim]  {item.item_no:<14} [[cyan]{rating}[/cyan]] {item.title[:60]}"
                )
            t1 = time.monotonic()
            result = analyst.produce_digest(meeting, high, low)
            console.print(f"[dim]Digest produced in {time.monotonic() - t1:.1f}s[/dim]")

    digest_path = write_digest(result, digest_dir)
    json_path = write_digest_json(result, digest_dir)
    console.print(f"[green]Agenda digest written:[/green] {digest_path}")
    console.print(f"[green]JSON sidecar:[/green] {json_path}")

    store.mark_seen(meeting, digest_path=str(digest_path), digest_result=result)
    store.save_items(scored, doc_type="agenda")
    _maybe_notify(result, cfg)


def _process_minutes(
    meeting: Meeting,
    cfg: dict,
    store: Store,
    force: bool = False,
    dry_run: bool = False,
) -> None:
    if not meeting.minutes_url:
        return

    console.print(f"\n[bold]Processing Minutes: {meeting.type_label} — {meeting.date_str} (ID {meeting.id})[/bold]")

    cache_dir = Path(cfg["source"]["cache_dir"])
    digest_dir = Path(cfg["source"]["digest_dir"])
    threshold = float(cfg["analysis"]["interest_threshold"])
    keywords = cfg["interests"]["keywords"]
    topics = cfg["interests"]["topics"]

    with Scraper(cfg["source"]["base_url"], cache_dir) as scraper:
        minutes_path = scraper.download_pdf(meeting.minutes_url, force=force)

    minutes_text, page_count = extract_minutes_text(minutes_path)
    console.print(f"Minutes extracted: {minutes_path.name} ({page_count} pages, {len(minutes_text):,} chars)")

    if not minutes_text.strip():
        console.print("[yellow]No text extracted from minutes PDF — skipping.[/yellow]")
        return

    if dry_run:
        console.print("[dim]Dry run — skipping minutes LLM summary, storage write, and email.[/dim]")
        return

    prior_agenda_items = store.get_items(meeting.id, doc_type="agenda")
    t0 = time.monotonic()
    with _build_analyst(cfg) as analyst:
        result = analyst.produce_minutes_digest(
            meeting=meeting,
            minutes_text=minutes_text,
            keywords=keywords,
            topics=topics,
            threshold=threshold,
            prior_agenda_items=prior_agenda_items,
        )
    console.print(
        f"[dim]Minutes digest produced in {time.monotonic() - t0:.1f}s "
        f"({result.items_reviewed} outcomes extracted)[/dim]"
    )

    digest_path = write_digest(result, digest_dir)
    json_path = write_digest_json(result, digest_dir)
    console.print(f"[green]Minutes digest written:[/green] {digest_path}")
    console.print(f"[green]JSON sidecar:[/green] {json_path}")

    all_outcomes = result.high_interest + result.skipped
    store.mark_minutes_seen(meeting, digest_path=str(digest_path), digest_result=result)
    store.save_items(all_outcomes, doc_type="minutes")
    _maybe_notify(result, cfg)


def _print_scores(items) -> None:
    table = Table(title="Item scores")
    table.add_column("Item")
    table.add_column("Title", max_width=50)
    table.add_column("Score")
    table.add_column("Reason")
    for item in items:
        colour = "green" if item.score >= 0.5 else "yellow" if item.score >= 0.3 else "dim"
        table.add_row(
            item.item_no,
            item.title[:50],
            f"[{colour}]{item.score:.2f}[/{colour}]",
            item.score_reason[:60],
        )
    console.print(table)


if __name__ == "__main__":
    app()
