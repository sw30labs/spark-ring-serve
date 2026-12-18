"""Standalone Sparks outside the head/worker pair, e.g. sparkthree (2026-12-11).

A [standalone_nodes.<name>] table names one more Spark that serves its own
single-node engine. Cards pin to it with home_node = "<name>" and a wrapper in
STANDALONE_WRAPPERS ("basalt": a standalone 'basalt serve' started by a script
on that Spark).

Isolation is the point of this module:
- it never imports or calls the head/worker Controller, never reads or writes
  its state file and never touches containers;
- pair commands (up/stop --node head|worker|both, reboot, shutdown) never reach
  a standalone node, and standalone up/stop only ever SSH to that one node;
- stop signals only processes owned by the SSH user whose argv carries the
  card's exact model path and --port, plus their descendants.

SSH always runs with BatchMode=yes against a pinned host key. Options that
bypass host-key checking are refused.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
from urllib.parse import urlsplit, urlunsplit

from spark_serve_controller import ControllerError

STANDALONE_WRAPPERS = ("basalt",)
PAIR_NODES = ("head", "worker", "both")
_BYPASS = re.compile(r"(?i)(stricthostkeychecking\s*=?\s*(no|off|accept-new))|(userknownhostsfile\s*=?\s*/dev/null)")
HTTP_SECONDS = 3.0
PROBE_SECONDS = 12
START_SECONDS = 60
STOP_SECONDS = 90
READY_SECONDS = 300

# Runs on the standalone Spark. Exact-argv matching (an element equal to the
# model path, then --port N) so this probe never matches itself or a shell.
REMOTE = r'''
import json, os, signal, subprocess, sys, time
spec = json.loads(sys.argv[1])
uid, me = os.getuid(), os.getpid()

def argv_of(pid):
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            return [p.decode("utf-8", "replace") for p in f.read().split(b"\0") if p]
    except OSError:
        return []

def mine(pid):
    try:
        return os.stat("/proc/%d" % pid).st_uid == uid
    except OSError:
        return False

def stat_of(pid):
    try:
        with open("/proc/%d/stat" % pid) as f:
            return f.read().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return []

def pids():
    return [int(d) for d in os.listdir("/proc") if d.isdigit() and int(d) != me]

def is_server(pid):
    args = argv_of(pid)
    if spec["match"] not in args or "--port" not in args:
        return False
    i = args.index("--port")
    return args[i + 1:i + 2] == [str(spec["port"])]

def servers():
    return sorted(p for p in pids() if mine(p) and is_server(p))

def tree(roots):
    parent = {}
    for p in pids():
        st = stat_of(p)
        if len(st) > 1 and st[1].isdigit():
            parent[p] = int(st[1])
    found, todo = set(roots), list(roots)
    while todo:
        cur = todo.pop()
        for child, pp in parent.items():
            if pp == cur and child not in found and mine(child):
                found.add(child)
                todo.append(child)
    return sorted(found)

def alive(pid):
    st = stat_of(pid)
    return bool(st) and st[0] != "Z"

def ours(pid):
    return alive(pid) and mine(pid) and spec["root"] in " ".join(argv_of(pid))

def listening():
    try:
        out = subprocess.run(["ss", "-ltnH", "sport = :%d" % spec["port"]],
                             capture_output=True, text=True, timeout=5).stdout
        return bool(out.strip())
    except (OSError, subprocess.SubprocessError):
        return None

def pid_file():
    try:
        with open(spec["pid_file"]) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None

def report(code=0, **extra):
    found = servers()
    print(json.dumps(dict({"servers": found, "tree": tree(found) if found else [],
                           "pid_file": pid_file(), "listening": listening()}, **extra)))
    sys.exit(code)

action = spec["action"]
if action == "probe":
    report()
elif action == "stop":
    roots = servers()
    victims = tree(roots)
    for p in roots:
        try:
            os.kill(p, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + float(spec.get("grace", 30))
    while time.monotonic() < deadline and any(alive(p) for p in victims):
        time.sleep(0.5)
    killed = []
    for p in victims:
        if ours(p):
            try:
                os.kill(p, signal.SIGKILL)
                killed.append(p)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and (any(alive(p) for p in victims) or listening()):
        time.sleep(0.5)
    recorded = pid_file()
    if recorded is not None and not alive(recorded):
        try:
            os.unlink(spec["pid_file"])
        except OSError:
            pass
    report(stopped=victims, killed=killed)
elif action == "start":
    if servers():
        report(already_running=True)
    if listening():
        report(3, error="port %d is in use by another process; nothing was started" % spec["port"])
    start = spec["start"]
    if not (os.path.isfile(start) and os.access(start, os.X_OK)):
        report(4, error="start script %s is missing or not executable; nothing was started" % start)
    os.makedirs(os.path.dirname(spec["log"]), exist_ok=True)
    log = open(spec["log"], "ab")
    log.write(("\n=== spark-serve start %s ===\n" % time.strftime("%Y-%m-%d %H:%M:%S %Z")).encode())
    log.flush()
    proc = subprocess.Popen([start], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            cwd=os.path.dirname(start), start_new_session=True, close_fds=True)
    with open(spec["pid_file"], "w") as f:
        f.write("%d\n" % proc.pid)
    time.sleep(3)
    if proc.poll() is not None:
        report(5, error="%s exited with %s right after start; see %s" % (start, proc.returncode, spec["log"]))
    report(started=proc.pid)
else:
    report(2, error="unknown action")
'''


def nodes(cfg: dict) -> dict:
    table = (cfg or {}).get("standalone_nodes") or {}
    return {str(k): v for k, v in table.items() if isinstance(v, dict) and str(k) not in PAIR_NODES}


def names(cfg: dict) -> list[str]:
    return list(nodes(cfg))


def is_standalone(cfg: dict, node) -> bool:
    return isinstance(node, str) and node in nodes(cfg)


def is_standalone_model(cfg: dict, model: dict | None) -> bool:
    return bool(model) and is_standalone(cfg, model.get("home_node"))


def node_table(cfg: dict, name: str) -> dict:
    table = nodes(cfg).get(name)
    if table is None:
        raise ControllerError(f"unknown standalone node {name!r}")
    for key in ("host", "ssh", "url"):
        if not str(table.get(key) or "").strip():
            raise ControllerError(f"standalone_nodes.{name}.{key} is required")
    return table


def host(cfg: dict, name: str) -> str:
    return str(node_table(cfg, name)["host"])


def url(cfg: dict, name: str) -> str:
    raw = str(node_table(cfg, name)["url"])
    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError as exc:
        raise ControllerError(f"standalone_nodes.{name}.url is invalid") from exc
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or not port
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path not in ("", "/")):
        raise ControllerError(f"standalone_nodes.{name}.url must be an HTTP(S) origin with a port and no credentials")
    return urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))


def port(cfg: dict, name: str) -> int:
    return int(urlsplit(url(cfg, name)).port)


def ssh_argv(cfg: dict, name: str, extra_opts: list[str] | None = None) -> list[str]:
    """ssh prefix ending in the node's target; BatchMode on, host-key bypass refused."""
    table = node_table(cfg, name)
    opts = [str(o) for o in (table.get("ssh_opts") or (cfg.get("cluster") or {}).get("ssh_opts") or [])]
    opts += [str(o) for o in (extra_opts or [])]
    if _BYPASS.search(" ".join(opts)):
        raise ControllerError(f"{name}: SSH options must not bypass host-key checking")
    if not any(o.replace(" ", "").lower() == "batchmode=yes" for o in opts):
        opts = ["-o", "BatchMode=yes", *opts]
    if not any("connecttimeout" in o.lower() for o in opts):
        opts += ["-o", "ConnectTimeout=8"]
    key = str(table.get("identity_file") or "").strip()
    if key:
        opts += ["-o", "IdentitiesOnly=yes", "-i", os.path.expanduser(key)]
    return ["ssh", *opts, str(table["ssh"])]


def models_on(cfg: dict, name: str) -> dict:
    return {mid: m for mid, m in ((cfg or {}).get("models") or {}).items()
            if isinstance(m, dict) and m.get("home_node") == name}


def engine_spec(cfg: dict, mid: str, model: dict) -> dict:
    name = model.get("home_node")
    wrapper = model.get("wrapper") or "vllm"
    if not is_standalone(cfg, name):
        raise ControllerError(f"{mid}: home_node {name!r} is not a standalone node")
    if wrapper not in STANDALONE_WRAPPERS:
        raise ControllerError(f"{mid}: wrapper {wrapper!r} is not a standalone engine ({', '.join(STANDALONE_WRAPPERS)})")
    table = model.get(wrapper)
    if not isinstance(table, dict):
        raise ControllerError(f"{mid}: [models.{mid}.{wrapper}] with start, log and pid_file is required")
    spec = {"start": table.get("start"), "log": table.get("log"), "pid_file": table.get("pid_file"),
            "match": table.get("match") or model.get("serve_path")}
    for key, value in spec.items():
        path = PurePosixPath(str(value or ""))
        if not value or not path.is_absolute() or ".." in path.parts:
            raise ControllerError(f"{mid}: {wrapper}.{key} must be an absolute path on {name}")
    root = str(table.get("root") or PurePosixPath(spec["start"]).parent.parent)
    if not PurePosixPath(root).is_absolute() or root.rstrip("/") in ("", "/home", "/home/spider"):
        raise ControllerError(f"{mid}: {wrapper}.root must be the engine's own install directory")
    spec.update(root=root.rstrip("/") + "/", port=port(cfg, name), grace=int(table.get("stop_grace") or 30))
    return spec


def ready_timeout(model: dict) -> int:
    table = model.get(model.get("wrapper") or "") or {}
    value = int(table.get("ready_timeout") or READY_SECONDS)
    if not 10 <= value <= 3600:
        raise ControllerError("ready_timeout must be between 10 and 3600 seconds")
    return value


def remote(cfg: dict, mid: str, model: dict, action: str, timeout: float,
           run=subprocess.run) -> dict:
    """Run one REMOTE action on the card's node over SSH; returns its JSON report."""
    name = model["home_node"]
    spec = dict(engine_spec(cfg, mid, model), action=action)
    command = shlex.join(["python3", "-c", REMOTE, json.dumps(spec, separators=(",", ":"))])
    try:
        proc = run(ssh_argv(cfg, name) + [command], capture_output=True, text=True,
                   timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        raise ControllerError(f"{host(cfg, name)}: SSH {action} timed out after {int(timeout)} s")
    except OSError as exc:
        raise ControllerError(f"{host(cfg, name)}: SSH unavailable: {exc}")
    lines = [line for line in (proc.stdout or "").splitlines() if line.strip().startswith("{")]
    try:
        report = json.loads(lines[-1])
        if not isinstance(report, dict):
            raise ValueError
    except (IndexError, ValueError):
        detail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()
        raise ControllerError(f"{host(cfg, name)}: {action} failed: {detail[-1] if detail else 'no output'}")
    report["returncode"] = proc.returncode
    return report


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(target: str, timeout: float = HTTP_SECONDS):
    """(HTTP status or None, parsed JSON or None, error or None); never raises."""
    try:
        request = urllib.request.Request(target, headers={"Accept": "application/json"})
        with _OPENER.open(request, timeout=timeout) as response:
            body = response.read(1 << 20)
            return response.status, json.loads(body or b"null"), None
    except urllib.error.HTTPError as exc:
        return exc.code, None, f"HTTP {exc.code}"
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return None, None, str(getattr(exc, "reason", None) or exc)


def _served(v1) -> tuple[list[str], dict]:
    data = (v1 or {}).get("data") if isinstance(v1, dict) else None
    items = [item for item in (data or []) if isinstance(item, dict) and item.get("id")]
    return [str(item["id"]) for item in items], (items[0] if items else {})


def _loaded(health) -> bool:
    if not isinstance(health, dict):
        return False
    if "loaded" in health:
        return health.get("loaded") is True
    return str(health.get("status", "")).lower() in ("ok", "ready", "healthy")


def probe_http(cfg: dict, name: str, http=http_json) -> dict:
    base = url(cfg, name)
    with ThreadPoolExecutor(max_workers=2) as pool:
        health_future = pool.submit(http, base + "/health")
        v1_future = pool.submit(http, base + "/v1/models")
        (health_code, health, health_error), (v1_code, v1, v1_error) = health_future.result(), v1_future.result()
    ids, first = _served(v1)
    ctx = first.get("context_length") or (first.get("meta") or {}).get("n_ctx")
    return {"health_code": health_code, "health": health if isinstance(health, dict) else None,
            "health_error": health_error, "v1_code": v1_code, "ids": ids,
            "ctx": int(ctx) if isinstance(ctx, (int, float)) else None,
            "loaded": _loaded(health), "error": v1_error or health_error}


def _card_for(cfg: dict, name: str, served: str | None):
    cards = {mid: m for mid, m in models_on(cfg, name).items()
             if (m.get("wrapper") or "vllm") in STANDALONE_WRAPPERS}
    match = [(mid, m) for mid, m in cards.items() if served and m.get("served_name") == served]
    if len(match) == 1:
        return match[0]
    return next(iter(cards.items())) if len(cards) == 1 else (None, None)


def node_status(cfg: dict, name: str, run=subprocess.run, http=http_json) -> dict:
    """One status row shaped like the pair's 'nodes' entries, plus standalone facts."""
    table = node_table(cfg, name)
    base = url(cfg, name)
    error = None
    proc = None
    mid, model = _card_for(cfg, name, None)
    with ThreadPoolExecutor(max_workers=2) as pool:
        http_future = pool.submit(probe_http, cfg, name, http)
        proc_future = pool.submit(remote, cfg, mid, model, "probe", PROBE_SECONDS, run) if model else None
        facts = http_future.result()
        if proc_future is not None:
            try:
                proc = proc_future.result()
            except ControllerError as exc:
                error = str(exc)
    served = facts["ids"][0] if facts["ids"] else None
    if served:
        mid, model = _card_for(cfg, name, served)
    servers = list((proc or {}).get("servers") or [])
    process_up = bool(servers) if proc is not None else None
    expected = (model or {}).get("served_name")
    ready = bool(model and served == expected and facts["loaded"])
    foreign = served if served and served != expected else None
    ours = bool(process_up) if process_up is not None else ready
    if ready:
        phase = "ready"
    elif ours:
        phase = "starting"
    elif foreign or (proc or {}).get("listening"):
        phase = "unmanaged"
    else:
        phase = "idle"
    if ours and not ready and facts["error"] and error is None and facts["health"] is None:
        error = f"{base}: {facts['error']}"
    if foreign and error is None:
        error = f"{base} serves {foreign}, not a card spark-serve knows for {table['host']}"
    if ready and process_up is False and error is None:
        error = f"{expected} answers on {base} but no matching {model.get('wrapper')} process was found over SSH"
    health = facts["health"] or {}
    return {
        "node": name, "host": str(table["host"]), "url": base, "ready": ready,
        "served": served, "model": mid if (ours or ready or served == expected) and mid else None,
        "backend": (model or {}).get("wrapper"), "runtime": (model or {}).get("wrapper"),
        "allocation_id": (f"standalone:{name}:{servers[0]}" if servers else None),
        "container_ids": [], "phase": phase, "error": error, "containers": [],
        "ours_running": ours, "port_busy": bool(served or (proc or {}).get("listening")),
        "foreign_served": foreign, "allocation_hosts": [str(table["host"])],
        "generation": None, "v1_models_raw": "", "can_use": ready,
        "standalone": True, "hostname": table.get("hostname"), "ctx": facts["ctx"],
        "pids": servers, "loaded": facts["loaded"],
        "health": {k: health.get(k) for k in ("status", "loaded", "loading", "model", "max_context", "service") if k in health},
    }


def error_status(cfg: dict, name: str, message: str) -> dict:
    table = nodes(cfg).get(name) or {}
    hostname = str(table.get("host") or name)
    return {"node": name, "host": hostname, "url": str(table.get("url") or ""), "ready": False,
            "served": None, "model": None, "backend": None, "runtime": None, "allocation_id": None,
            "container_ids": [], "phase": "failed", "error": message, "containers": [],
            "ours_running": False, "port_busy": False, "foreign_served": None,
            "allocation_hosts": [hostname], "generation": None, "v1_models_raw": "", "can_use": False,
            "standalone": True, "hostname": table.get("hostname"), "ctx": None, "pids": [], "loaded": False,
            "health": {}}


def all_status(cfg: dict, run=subprocess.run, http=http_json) -> list[dict]:
    """Every standalone node's row; a failure becomes that node's error, never the pair's."""
    rows = []
    for name in names(cfg):
        try:
            rows.append(node_status(cfg, name, run=run, http=http))
        except Exception as exc:  # noqa: BLE001 - one node's fault must not hide status
            rows.append(error_status(cfg, name, str(exc)))
    return rows


def _describe(cfg: dict, mid: str, model: dict, action: str) -> str:
    name = model["home_node"]
    spec = engine_spec(cfg, mid, model)
    argv = ssh_argv(cfg, name)
    cluster = cfg.get("cluster") or {}
    lines = [f"# {action} {mid} on standalone node {name} ({host(cfg, name)}) only;",
             f"# head ({cluster.get('head')}) and worker ({cluster.get('worker')}) are not contacted.",
             "ssh: " + shlex.join(argv)]
    if action == "up":
        lines += [f"remote: refuse if {spec['match']} --port {spec['port']} already runs or the port is taken,",
                  f"        then setsid {spec['start']} >> {spec['log']} (pid -> {spec['pid_file']})",
                  f"ready:  GET {url(cfg, name)}/health loaded=true and /v1/models lists "
                  f"{model.get('served_name')} (timeout {ready_timeout(model)} s)"]
    else:
        lines += [f"remote: SIGTERM processes owned by the SSH user whose argv has {spec['match']} and "
                  f"--port {spec['port']}, plus their children;",
                  f"        SIGKILL survivors under {spec['root']} after {spec['grace']} s; nothing else is signalled"]
    return "\n".join(lines)


def check_target(cfg: dict, mid: str, model: dict, node: str | None) -> str:
    name = model.get("home_node")
    if not is_standalone(cfg, name):
        raise ControllerError(f"{mid}: home_node {name!r} is not a standalone node")
    if node not in (None, name):
        raise ControllerError(f"{mid} runs on {host(cfg, name)} only (home_node = \"{name}\"); "
                              f"use --node {name}. Nothing was started or stopped.")
    engine_spec(cfg, mid, model)
    return name


def up(cfg: dict, mid: str, model: dict, node: str | None, event, *, wait: bool = True,
       print_cmd: bool = False, out=print, run=subprocess.run, http=http_json,
       sleep=time.sleep, clock=time.monotonic) -> None:
    name = check_target(cfg, mid, model, node)
    if print_cmd:
        out(_describe(cfg, mid, model, "up"))
        return
    where, base = host(cfg, name), url(cfg, name)
    timeout = ready_timeout(model)
    event("start", model=mid, label=model.get("label") or mid, image=f"{model.get('wrapper')} on {where}",
          served=model.get("served_name"), ctx=model.get("max_model_len"), url=base, node=name, host=where)
    report = remote(cfg, mid, model, "start", START_SECONDS, run)
    if report.get("error"):
        raise ControllerError(f"{where}: {report['error']}")
    if not wait:
        event("launched", node=name, host=where)
        return
    event("waiting", ready_path="/health", node=name, host=where)
    started = clock()
    next_check = started + 15
    while True:
        facts = probe_http(cfg, name, http)
        if facts["loaded"] and model.get("served_name") in facts["ids"]:
            event("ready", served=model.get("served_name"), url=base, node=name, host=where)
            return
        now = clock()
        if now - started > timeout:
            raise ControllerError(f"{where}: {model.get('served_name')} not ready on {base} after {timeout} s; "
                                  f"the process was left running, see {engine_spec(cfg, mid, model)['log']}")
        if now >= next_check:
            next_check = now + 15
            if not remote(cfg, mid, model, "probe", PROBE_SECONDS, run).get("servers"):
                raise ControllerError(f"{where}: {model.get('wrapper')} exited while loading; "
                                      f"see {engine_spec(cfg, mid, model)['log']}")
        loading = (facts["health"] or {}).get("percent")
        event("poll", elapsed=int(now - started), node=name, host=where,
              detail=f"loading {mid} on {where}" + (f" {loading}%" if loading is not None else ""))
        sleep(3)


def stop(cfg: dict, name: str, event, *, print_cmd: bool = False, out=print, run=subprocess.run) -> list[int]:
    if not is_standalone(cfg, name):
        raise ControllerError(f"unknown standalone node {name!r}")
    where = host(cfg, name)
    cards = [(mid, m) for mid, m in models_on(cfg, name).items()
             if (m.get("wrapper") or "vllm") in STANDALONE_WRAPPERS and m.get("launch", True) is not False]
    if not cards:
        raise ControllerError(f"{where}: no launchable standalone card is pinned here; nothing was stopped")
    if print_cmd:
        out("\n".join(_describe(cfg, mid, m, "stop") for mid, m in cards))
        return []
    stopped = []
    for mid, model in cards:
        report = remote(cfg, mid, model, "stop", STOP_SECONDS, run)
        if report.get("error"):
            raise ControllerError(f"{where}: {report['error']}")
        if report.get("servers"):
            raise ControllerError(f"{where}: {mid} still running (pids {report['servers']}) after stop")
        pids = list(report.get("stopped") or [])
        stopped += pids
        event("stop", host=where, node=name, model=mid,
              output=(f"stopped pids {pids}" + (f", killed {report['killed']}" if report.get("killed") else ""))
              if pids else "not running")
    return stopped
