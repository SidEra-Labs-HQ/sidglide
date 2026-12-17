"""Command line: sidglide run "task", sidglide check, sidglide models, sidglide shot."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence

from sidglide import __version__
from sidglide.config import PROVIDERS, SPEEDS, ConfigError, Settings, load_settings
from sidglide.llm import ChatClient, LLMError

EXIT_OK, EXIT_FAIL, EXIT_CONFIG = 0, 1, 2


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sidglide",
        description="Tell your computer what to do. SidGlide looks at the screen and clicks and types for you.",
    )
    p.add_argument("--version", action="version", version=f"sidglide {__version__}")
    sub = p.add_subparsers(dest="command")

    run = sub.add_parser("run", help="carry out a task on this computer")
    run.add_argument("task", nargs="*", help="what to do, in plain words (asked for if left out)")
    run.add_argument("--provider", choices=list(PROVIDERS), help="which model endpoint to use")
    run.add_argument("--model", help="model id (overrides SIDGLIDE_MODEL / SIDGLIDE_LOCAL_MODEL)")
    run.add_argument("--speed", choices=list(SPEEDS), help="default, fast or careful")
    run.add_argument("--max-steps", type=int, help="give up after this many steps (default 40)")
    run.add_argument("--max-actions", type=int, choices=range(1, 11), metavar="1-10",
                     help="most actions the model may batch in one step (default 5)")
    run.add_argument("--reasoning", action="store_true", help="let the model think first (slower)")
    run.add_argument("--grid", action="store_true", help="draw a coordinate grid on screenshots to help aiming")
    run.add_argument("--dry-run", action="store_true",
                     help="show the first step it would take, without touching mouse or keys")
    run.add_argument("--start-delay", type=float, default=2.0, help="seconds before starting (default 2)")
    run.add_argument("--no-takeover", action="store_true", help="don't pause when you move the mouse")
    run.add_argument("--log", help="write a text-only JSONL log of each step to this file")
    run.add_argument("--save-frames", metavar="DIR", help="save each screenshot sent to the model (off by default)")

    check = sub.add_parser("check", help="show the model setup and test the connection")
    check.add_argument("--provider", choices=list(PROVIDERS))
    models = sub.add_parser("models", help="list models the endpoint offers")
    models.add_argument("--provider", choices=list(PROVIDERS))
    models.add_argument("--all", action="store_true", help="show every model, not only vision ones")
    shot = sub.add_parser("shot", help="save the screenshot exactly as the model would see it")
    shot.add_argument("path", help="where to save the JPEG")
    shot.add_argument("--grid", action="store_true")
    shot.add_argument("--speed", choices=list(SPEEDS))
    return p


def _settings(args) -> Settings:
    import os

    env = dict(os.environ)
    if getattr(args, "model", None):
        if getattr(args, "provider", None) == "local":
            env["SIDGLIDE_LOCAL_MODEL"] = args.model
        elif getattr(args, "provider", None) == "gemini":
            env["SIDGLIDE_GEMINI_MODEL"] = args.model
        else:
            env["SIDGLIDE_MODEL"] = args.model
    s = load_settings(env, provider=getattr(args, "provider", None), speed=getattr(args, "speed", None))
    return s.with_overrides(
        max_steps=getattr(args, "max_steps", None),
        max_actions_per_step=getattr(args, "max_actions", None),
        reasoning=True if getattr(args, "reasoning", False) else None,
        grid=True if getattr(args, "grid", False) else None,
    )


def _client(s: Settings) -> ChatClient:
    return ChatClient(s.endpoints, timeout=s.request_timeout, max_retries=s.max_retries)


def cmd_run(args) -> int:
    from sidglide.agent import Agent, JsonlLog
    from sidglide.control import ConsoleIO, ControlState, InterruptMonitor
    from sidglide.inputs import AgentInputFlag, RecordingBackend, default_backend, make_dpi_aware
    from sidglide.screen import PILScreenSource

    s = _settings(args)
    if s.max_steps < 1:
        raise ConfigError("--max-steps must be at least 1")
    ui = ConsoleIO()
    task = " ".join(args.task).strip()
    if not task:
        ui.info("What should SidGlide do?")
        task = (ui.ask("Describe the task") or "").strip()
        if not task:
            ui.info("No task given.")
            return EXIT_FAIL

    make_dpi_aware()
    flag = AgentInputFlag()
    screen = PILScreenSource()
    if args.dry_run:
        size = screen.grab().size
        backend = RecordingBackend(size=size, flag=flag)
    else:
        backend = default_backend(flag)
    state = ControlState()
    monitor = None
    if not args.dry_run and sys.platform == "win32":
        esc = getattr(backend, "key_down", None)
        monitor = InterruptMonitor(
            state, flag,
            esc_down=(lambda: esc(0x1B)) if esc else None,
            cursor_pos=None if args.no_takeover else backend.cursor_pos,
        ).start()

    eps = ", ".join(f"{e.name} ({e.model})" for e in s.endpoints)
    ui.info(f"SidGlide {__version__} | model: {eps} | speed: {s.speed.name}{' | DRY RUN' if args.dry_run else ''}")
    if not args.dry_run:
        stop_hint = "press Escape twice" if monitor else "press Ctrl+C in this window"
        ui.info(f"To stop, {stop_hint}. Moving the mouse pauses it. Type here at any time to give it guidance.")
    if args.start_delay > 0:
        ui.info(f"Starting in {args.start_delay:g}s...")
        time.sleep(args.start_delay)
    if not args.dry_run:
        flag.expected_pos = backend.cursor_pos()

    client = _client(s)
    agent = Agent(client, screen, backend, s, ui, state=state, log=JsonlLog(args.log) if args.log else None,
                  frame_dir=args.save_frames, dry_run=args.dry_run)
    try:
        result = agent.run(task)
    except KeyboardInterrupt:
        ui.info("\nStopped.")
        return EXIT_FAIL
    finally:
        if monitor:
            monitor.close()
        client.close()

    model_time = sum(r.model_seconds for r in result.steps)
    ui.info(f"\n{result.status.upper()}: {result.summary}")
    ui.info(f"{len(result.steps)} steps in {result.elapsed:.1f}s ({model_time:.1f}s waiting for the model).")
    if args.dry_run and isinstance(backend, RecordingBackend):
        ui.info(f"Dry run: {len(backend.events)} input events were recorded, none were sent.")
    return EXIT_OK if result.ok else EXIT_FAIL


def cmd_check(args) -> int:
    s = _settings(args)
    print(f"SidGlide {__version__}")
    worked = False
    for ep in s.endpoints:
        key = "key set" if ep.has_key else "no key"
        print(f"- {ep.name}: {ep.base_url}  model={ep.model}  ({key})")
        client = ChatClient([ep], timeout=min(s.request_timeout, 30), max_retries=1)
        try:
            t0 = time.monotonic()
            res = client.chat([{"role": "system", "content": "/no_think"},
                               {"role": "user", "content": "Reply with the single word: ready"}], max_tokens=40,
                              reasoning=False)
            print(f"  reply in {time.monotonic() - t0:.2f}s: {res.text.strip()[:60]!r}")
            worked = True
        except LLMError as exc:
            print(f"  FAILED: {exc}")
        finally:
            client.close()
    return EXIT_OK if worked else EXIT_FAIL


def cmd_models(args) -> int:
    s = _settings(args)
    client = _client(s)
    try:
        ids = client.list_models(s.endpoints[0])
    except (LLMError, Exception) as exc:
        print(f"Could not list models: {exc}", file=sys.stderr)
        return EXIT_FAIL
    finally:
        client.close()
    if not args.all:
        ids = [m for m in ids if any(w in m.lower() for w in ("nemotron", "vl", "vision", "gemini"))]
    print("\n".join(ids) if ids else "No matching models. Try --all.")
    return EXIT_OK


def cmd_shot(args) -> int:
    import base64

    from sidglide.inputs import make_dpi_aware
    from sidglide.screen import PILScreenSource, draw_grid, encode_jpeg

    spd = SPEEDS[args.speed or "default"]
    make_dpi_aware()
    img = PILScreenSource().grab()
    if args.grid:
        img = draw_grid(img)
    b64, size = encode_jpeg(img, spd.max_image_side, 170_000, spd.jpeg_quality)
    with open(args.path, "wb") as fh:
        fh.write(base64.b64decode(b64))
    print(f"Saved {args.path}: {size[0]}x{size[1]}, {len(b64)} bytes as base64")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return EXIT_OK
    handler = {"run": cmd_run, "check": cmd_check, "models": cmd_models, "shot": cmd_shot}[args.command]
    try:
        return handler(args)
    except ConfigError as exc:
        print(f"Setup problem: {exc}", file=sys.stderr)
        return EXIT_CONFIG


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
