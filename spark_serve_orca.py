"""Hand the model selected in spark-serve to Orca (com.stablyai.orca).

Orca runs Hermes as one of its agents, and Hermes reads ~/.hermes/config.yaml.
So Orca never gets a separate model choice from here: `spark-serve orca` optionally
runs a spark-serve `use` command first (the exact argv of "Use in Hermes (Mac)"),
then reads model.default / model.provider / providers.<provider>.base_url back
from ~/.hermes/config.yaml, records them in ~/.orca/spark-serve-model.json, and
with --launch opens a Hermes chat in Orca on the home-folder workspace.

Only the local Mac Hermes config is handed over; --hermes-target spark is
refused because Orca on this Mac does not read the head Spark's Hermes.
api_key lines in the Hermes config are never read or copied.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERMES_CONFIG = Path.home() / ".hermes" / "config.yaml"
RECORD = Path.home() / ".orca" / "spark-serve-model.json"
ORCA_FALLBACKS = ("/opt/homebrew/bin/orca", "/Applications/Orca.app/Contents/Resources/bin/orca")
LAUNCH_SECONDS = 90


def _emit(json_mode: bool, event: str, detail: str, **extra) -> None:
    if json_mode:
        print(json.dumps({"event": event, "detail": detail, **extra}), flush=True)
    else:
        print(f"{event}: {detail}", flush=True)


def hermes_selection(path: Path = HERMES_CONFIG) -> dict:
    """model.default, model.provider and that provider's base_url, read line by line (no api_key)."""
    model: dict = {}
    providers: dict = {}
    section = None
    current = None
    for raw in path.read_text().splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        line = raw.strip()
        if indent == 0:
            section = line[:-1] if line.endswith(":") else None
            current = None
            continue
        key, _, value = line.partition(":")
        value = value.strip().strip(chr(39) + chr(34))
        if section == "model" and indent == 2 and key in ("default", "provider", "base_url"):
            model[key] = value
        elif section == "providers":
            if indent == 2 and not value:
                current = key
                providers.setdefault(current, {})
            elif indent == 4 and current and key in ("base_url", "name", "default_model"):
                providers[current][key] = value
    provider = model.get("provider") or ""
    base_url = model.get("base_url") or providers.get(provider, {}).get("base_url") or ""
    if not model.get("default"):
        raise RuntimeError(f"{path}: no model.default")
    return {
        "model": model["default"],
        "provider": provider,
        "provider_name": providers.get(provider, {}).get("name") or provider,
        "base_url": base_url,
    }


def orca_cli() -> str | None:
    found = shutil.which("orca")
    if found:
        return found
    return next((p for p in ORCA_FALLBACKS if os.access(p, os.X_OK)), None)


def run_use(use_args: list[str], json_mode: bool) -> int:
    if not use_args:
        return 0
    if "use" not in use_args:
        _emit(json_mode, "error", "spark-serve orca only wraps a spark-serve use command")
        return 2
    if "--hermes-target" in use_args:
        i = use_args.index("--hermes-target")
        target = use_args[i + 1] if i + 1 < len(use_args) else ""
        if target != "local":
            _emit(json_mode, "error", "Orca reads Hermes on this Mac; use --hermes-target local")
            return 2
    script = Path(__file__).resolve().with_name("spark-serve")
    return subprocess.run([str(script), *use_args]).returncode


def launch(json_mode: bool) -> int:
    cli = orca_cli()
    if not cli:
        _emit(json_mode, "error", "Orca CLI not found (install Orca's CLI at /opt/homebrew/bin/orca)")
        return 1
    argv = [cli, "agent", "launch", "--agent", "hermes", "--worktree", f"path:{Path.home()}", "--focus", "--json"]
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=LAUNCH_SECONDS)
    except subprocess.TimeoutExpired:
        _emit(json_mode, "error", f"Orca did not answer within {LAUNCH_SECONDS}s")
        return 1
    try:
        reply = json.loads(out.stdout or "{}")
    except json.JSONDecodeError:
        reply = {}
    if out.returncode != 0 or reply.get("ok") is False:
        err = (reply.get("error") or {}).get("message") or (out.stderr or out.stdout).strip()[-300:]
        _emit(json_mode, "error", f"Orca launch failed: {err}")
        return 1
    kind = (((reply.get("result") or {}).get("outcome") or {}).get("kind")) or "tab"
    _emit(json_mode, "hermes", f"Orca: opened a Hermes {kind} on this model")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="spark-serve orca", description=__doc__.splitlines()[0])
    add_arguments(p)
    return run(p.parse_args(argv))


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--launch", action="store_true", help="open a Hermes chat in Orca on the selected model")
    p.add_argument("--json", action="store_true", help="emit JSON-line events")
    p.add_argument("use_args", nargs=argparse.REMAINDER,
                   help="-- then a spark-serve use command to run first (Use in Hermes (Mac) argv)")


def add_parser(sub) -> None:
    add_arguments(sub.add_parser("orca", help="hand the model selected for Hermes on this Mac to Orca"))


def run(args) -> int:
    use_args = list(args.use_args or [])
    if use_args[:1] == ["--"]:
        use_args = use_args[1:]
    code = run_use(use_args, args.json)
    if code != 0:
        return code
    try:
        sel = hermes_selection()
    except (OSError, RuntimeError) as exc:
        _emit(args.json, "error", f"could not read the Hermes selection: {exc}")
        return 1
    record = {**sel, "agent": "hermes", "hermes_config": str(HERMES_CONFIG), "source": "spark-serve",
              "selected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    tmp = RECORD.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2) + chr(10))
    tmp.replace(RECORD)
    _emit(args.json, "hermes", f"Orca: Hermes agent uses {sel['model']} ({sel['provider_name']}, {sel['base_url'] or 'no base_url'})",
          orca_record=str(RECORD))
    return launch(args.json) if args.launch else 0


if __name__ == "__main__":
    sys.exit(main())
