"""MiaAI-Lab 4-Spark switchless-ring recipes, run by their own launchers (2026-12-13).

A card with wrapper = "mia-ring" names one of Mia's TensorFold ring recipes, pinned
to a commit and checked out on rank 0 (cluster.ring.order[0]). spark-serve does not
rebuild those launchers: it runs the recipe's own start/stop script on rank 0 with
WORKER, WORKER2 and WORKER3 set to the ring in cable order, so the recipe's ring
discovery, per-rank NCCL graph files (NCCL_GRAPH_FILE), NCCL_ALGO=Ring,
NCCL_IB_MERGE_NICS=0, NCCL_RUNTIME_CONNECT=1 + NCCL_CUMEM_ENABLE=1 and RoCE relay
(ROCE_RING / TF_TP_ROCE_RELAY) are exactly what Mia measured. The card's
[models.<id>.mia_ring.env] carries only the recipe's own toggles.

Guards, all before anything is started:
- the checkout on rank 0 must sit at the pinned commit with no local edits;
- every path in weights (rank 0) and worker_weights (ranks 1-3) must exist, so a
  start never turns into an unplanned multi-hundred-GiB download;
- no GPU compute process may be running on any of the four Sparks (a pair model,
  Basalt on sparkthree, another ring recipe): stop it first, nothing is stopped here.

This module never touches the head/worker Controller state, Hermes, Netplan or
Docker daemon settings.
"""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import spark_serve_ring as ring
from spark_serve_controller import ControllerError

WRAPPER = "mia-ring"
STATE_DIR = "$HOME/.cache/spark-serve/mia-ring"
RESERVED_ENV = ("WORKER", "WORKER2", "WORKER3", "MASTER_ADDR", "PORT", "TP", "HF_TOKEN", "DRY_RUN")
_ENV_KEY = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_SCRIPT = re.compile(r"^\./[A-Za-z0-9_.-]+\.sh$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_REPO = re.compile(r"^https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_ID = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_UNSAFE = "\n'\"$" + chr(96)
HTTP_SECONDS = 2.5
POLL_SECONDS = 15
READY_SECONDS = 3600
STOP_SECONDS = 900
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def is_mia_ring(model: dict | None) -> bool:
    return (model or {}).get("wrapper") == WRAPPER


def cards(cfg: dict) -> dict:
    return {mid: m for mid, m in (cfg.get("models") or {}).items() if is_mia_ring(m)}


def _abs_path(value, what: str) -> str:
    text = str(value or "")
    if not text.startswith("/") or ".." in text.split("/") or any(c in text for c in _UNSAFE):
        raise ControllerError(f"{what} must be an absolute path without quotes, '$' or '..' (got {text!r})")
    return text


def spec(cfg: dict, mid: str, model: dict) -> dict:
    """Validated launch plan for one card; raises ControllerError naming the bad field."""
    if not _ID.match(mid):
        raise ControllerError(f"{mid}: mia-ring card ids are lower-case [a-z0-9._-]")
    table = model.get("mia_ring")
    if not isinstance(table, dict):
        raise ControllerError(f"{mid}: wrapper = \"mia-ring\" needs a [models.{mid}.mia_ring] table")
    if int(model.get("nnodes") or 0) != ring.RING_SIZE:
        raise ControllerError(f"{mid}: mia-ring recipes run on all {ring.RING_SIZE} ring Sparks; set nnodes = 4")
    if int(model.get("tensor_parallel") or ring.RING_SIZE) != ring.RING_SIZE:
        raise ControllerError(f"{mid}: tensor_parallel must be 4 on the ring")
    rspec = ring.ring(cfg)
    if rspec is None:
        raise ControllerError(f"{mid}: mia-ring recipes need [cluster.ring] in models.toml")
    order = rspec["order"]
    missing = [h for h in order if not rspec["lan"].get(h)]
    if missing:
        raise ControllerError(f"{mid}: cluster.ring.lan has no address for {', '.join(missing)}")
    user = str((cfg["cluster"].get("ring") or {}).get("ssh_user") or "")
    if not re.fullmatch(r"[a-z_][a-z0-9_-]*", user):
        raise ControllerError("cluster.ring.ssh_user must name the workload user rank 0 uses to reach ranks 1-3")
    repo = str(table.get("repo") or "")
    if not _REPO.match(repo):
        raise ControllerError(f"{mid}: mia_ring.repo must be an https://github.com/<org>/<repo> URL")
    commit = str(table.get("commit") or "")
    if not _COMMIT.match(commit):
        raise ControllerError(f"{mid}: mia_ring.commit must be a full 40-character commit")
    checkout = _abs_path(table.get("checkout"), f"{mid}: mia_ring.checkout")
    scripts = {}
    for key in ("start", "stop"):
        value = str(table.get(key) or "")
        if not _SCRIPT.match(value):
            raise ControllerError(f"{mid}: mia_ring.{key} must be a ./script.sh in the checkout")
        scripts[key] = value
    port = model.get("port")
    if isinstance(port, bool) or not isinstance(port, int) or not 1024 < port < 65536:
        raise ControllerError(f"{mid}: mia-ring cards need their own integer port")
    env_raw = table.get("env") or {}
    if not isinstance(env_raw, dict):
        raise ControllerError(f"{mid}: mia_ring.env must be a table")
    env = {}
    for key, value in env_raw.items():
        if not _ENV_KEY.match(str(key)) or str(key) in RESERVED_ENV:
            raise ControllerError(f"{mid}: mia_ring.env.{key} is reserved or not an environment name")
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise ControllerError(f"{mid}: mia_ring.env.{key} must be a string or number")
        env[str(key)] = str(value)
    if any(k.startswith("NCCL_") for k in env):
        # The recipe writes each rank's NCCL graph file and ring settings itself.
        raise ControllerError(f"{mid}: NCCL_* belongs to the recipe's ring launcher, not mia_ring.env")
    containers = [str(c) for c in (table.get("containers") or [])]
    # Native recipes (no Docker, e.g. Mia's 1214 dsgb10 engine) name their rank-0 process names instead.
    processes = [str(c) for c in (table.get("processes") or [])]
    if (not containers and not processes) or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", c) for c in containers + processes):
        raise ControllerError(f"{mid}: mia_ring.containers must list the recipe's container names "
                              "(or mia_ring.processes its native process names)")
    weights = [_abs_path(p, f"{mid}: mia_ring.weights") for p in (table.get("weights") or [])]
    worker_weights = [_abs_path(p, f"{mid}: mia_ring.worker_weights") for p in (table.get("worker_weights") or [])]
    if not weights:
        raise ControllerError(f"{mid}: mia_ring.weights must list the files rank 0 needs before a start")
    rank0 = order[0]
    workers = [f"{user}@{rspec['lan'][h]}" for h in order[1:]]
    pairs = [("WORKER", workers[0]), ("WORKER2", workers[1]), ("WORKER3", workers[2]),
             ("MASTER_ADDR", rspec["lan"][rank0]), ("PORT", str(port)), *env.items()]
    return {
        "id": mid, "repo": repo, "commit": commit, "checkout": checkout, **scripts,
        "hosts": list(order), "rank0": rank0, "workers": workers, "env": pairs, "port": port,
        "url": f"http://{rspec['lan'][rank0]}:{port}", "served": str(model.get("served_name") or ""),
        "ready_path": str(model.get("ready_path") or "/health"),
        "ready_timeout": int(model.get("ready_timeout") or READY_SECONDS),
        "containers": containers, "processes": processes, "weights": weights, "worker_weights": worker_weights,
        "download_hint": str(table.get("download_hint") or ""),
    }


def env_words(sp: dict) -> str:
    return " ".join(f"{k}={shlex.quote(v)}" for k, v in sp["env"])


def _checkout_guard(sp: dict) -> str:
    c = shlex.quote(sp["checkout"])
    return (f"cd {c} 2>/dev/null || {{ echo 'E_MIA_CHECKOUT: no checkout at {sp['checkout']}; run spark-serve pull {sp['id']}'; exit 3; }}\n"
            "head=$(git rev-parse HEAD 2>/dev/null)\n"
            f"[ \"$head\" = {sp['commit']} ] || {{ echo \"E_MIA_COMMIT: checkout is at $head, card pins {sp['commit']}; run spark-serve pull {sp['id']}\"; exit 3; }}\n"
            "[ -z \"$(git status --porcelain --untracked-files=no)\" ] || { echo 'E_MIA_DIRTY: the checkout has local edits; spark-serve will not run a modified recipe'; exit 3; }\n")


def weights_check(paths: list[str], where: str) -> str:
    lines = [f"for p in {' '.join(shlex.quote(p) for p in paths)}; do",
             f"  [ -e \"$p\" ] || {{ echo \"E_MIA_WEIGHTS: {where} has no $p\"; missing=1; }}", "done"]
    return "missing=0\n" + "\n".join(lines) + "\n"


def start_script(sp: dict) -> str:
    """Bash for rank 0: guards, then the recipe's start detached, its exit code kept beside its log."""
    state = f"{STATE_DIR}/{sp['id']}"
    inner = f"env {env_words(sp)} {sp['start']}; echo $? > {state}.rc"
    return (
        "set -u\n" + _checkout_guard(sp) + weights_check(sp["weights"], sp["rank0"])
        + "[ \"$missing\" = 0 ] || exit 4\n"
        + f"mkdir -p {STATE_DIR}\n"
        + f"if [ -f {state}.pid ] && kill -0 \"$(cat {state}.pid)\" 2>/dev/null; then echo 'E_MIA_RUNNING: a start of {sp['id']} is still running'; exit 5; fi\n"
        + f"log={state}-$(date +%Y%m%d-%H%M%S).log\n"
        + f"rm -f {state}.rc; ln -sfn \"$log\" {state}.log\n"
        + f"nohup setsid bash -c {shlex.quote(inner)} > \"$log\" 2>&1 < /dev/null &\n"
        + f"echo $! > {state}.pid\n"
        + f"echo \"launched pid $(cat {state}.pid) log $log\"\n"
    )


def stop_script(sp: dict) -> str:
    return "set -u\n" + _checkout_guard(sp) + f"env {env_words(sp)} {sp['stop']}\n"


def pull_script(sp: dict) -> str:
    c = shlex.quote(sp["checkout"])
    return (
        "set -eu\n"
        f"if [ ! -d {c}/.git ]; then mkdir -p \"$(dirname {c})\"; git clone -q {shlex.quote(sp['repo'])} {c}; fi\n"
        f"cd {c}\n"
        "[ -z \"$(git status --porcelain --untracked-files=no)\" ] || { echo 'E_MIA_DIRTY: local edits in the checkout; not moving it'; exit 3; }\n"
        f"git cat-file -e {sp['commit']}^{{commit}} 2>/dev/null || git fetch -q origin\n"
        f"git -c advice.detachedHead=false checkout -q {sp['commit']}\n"
        "echo \"checkout $(pwd) at $(git rev-parse HEAD)\"\n"
    )


def status_script(sp: dict) -> str:
    state = f"{STATE_DIR}/{sp['id']}"
    return (f"pid=$(cat {state}.pid 2>/dev/null); rc=$(cat {state}.rc 2>/dev/null)\n"
            "alive=0; [ -n \"$pid\" ] && kill -0 \"$pid\" 2>/dev/null && alive=1\n"
            "echo \"alive=$alive rc=$rc\"\n"
            f"tail -n 25 {state}.log 2>/dev/null\n")


GPU_SCRIPT = "nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | sed '/^$/d'\n"


def ssh_argv(cfg: dict, host: str) -> list[str]:
    opts = [str(o) for o in (cfg["cluster"].get("ssh_opts") or ["-o", "BatchMode=yes"])]
    return ["ssh", *opts, host, "bash", "-s"]


def default_ssh(cfg: dict):
    def run(host: str, script: str, timeout: float) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(ssh_argv(cfg, host), input=script, text=True, capture_output=True,
                                  timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess([], 124, "", f"{host}: ssh timed out")
    return run


def http_json(target: str, timeout: float = HTTP_SECONDS):
    try:
        with _OPENER.open(target, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read() or b"null")
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except (OSError, ValueError):
        return 0, None


def served_models(url: str, http=http_json) -> list[str]:
    code, body = http(url + "/v1/models")
    if code != 200 or not isinstance(body, dict):
        return []
    return [str(item.get("id")) for item in body.get("data") or [] if isinstance(item, dict)]


def print_plan(cfg: dict, sp: dict, out=print) -> None:
    out(f"# mia-ring {sp['id']}: {sp['repo']} @ {sp['commit'][:12]} on rank 0 {sp['rank0']} "
        f"(ring {' -> '.join(sp['hosts'])}); the recipe writes each rank's NCCL graph file and ring settings.")
    out(f"# guards: pinned clean checkout, weights present, no GPU compute process on {', '.join(sp['hosts'])}")
    out(f"# serves {sp['served']} on {sp['url']} (ready {sp['ready_path']})")
    out(shlex.join(ssh_argv(cfg, sp["rank0"])) + " <<'SPARK_SERVE'")
    out(start_script(sp).rstrip("\n"))
    out("SPARK_SERVE")


def gpu_busy(cfg: dict, hosts: list[str], ssh) -> dict:
    with ThreadPoolExecutor(max_workers=len(hosts)) as pool:
        procs = dict(zip(hosts, pool.map(lambda h: ssh(h, GPU_SCRIPT, 30), hosts)))
    busy = {}
    for host, proc in procs.items():
        if proc.returncode != 0:
            raise ControllerError(f"{host}: GPU check failed: {(proc.stderr or proc.stdout or '').strip()[-300:]}")
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if lines:
            busy[host] = lines
    return busy


def up(cfg: dict, mid: str, model: dict, event, *, wait: bool = True, print_cmd: bool = False,
       out=print, ssh=None, http=http_json, sleep=time.sleep, clock=time.monotonic) -> dict:
    sp = spec(cfg, mid, model)
    if print_cmd:
        print_plan(cfg, sp, out)
        return sp
    ssh = ssh or default_ssh(cfg)
    if sp["served"] and sp["served"] in served_models(sp["url"], http):
        event("ready", model=mid, served=sp["served"], url=sp["url"], host=sp["rank0"], already=True)
        return sp
    busy = gpu_busy(cfg, sp["hosts"], ssh)
    if busy:
        detail = "; ".join(f"{h}: {', '.join(v)}" for h, v in busy.items())
        raise ControllerError(f"{mid}: GPU compute processes are running ({detail}); stop them first "
                              "(spark-serve stop --node ring / --node <standalone>); nothing was started or stopped")
    if sp["worker_weights"]:
        for host in sp["hosts"][1:]:
            proc = ssh(host, weights_check(sp["worker_weights"], host) + "exit $missing\n", 30)
            if proc.returncode != 0:
                raise ControllerError(f"{mid}: {(proc.stdout or proc.stderr or '').strip()[-600:]}; "
                                      + (sp["download_hint"] or "stage the weights first") + "; nothing was started")
    event("start", model=mid, label=model.get("label") or mid, image=f"{WRAPPER} {sp['commit'][:12]}",
          served=sp["served"], ctx=model.get("max_model_len"), url=sp["url"], host=sp["rank0"])
    proc = ssh(sp["rank0"], start_script(sp), 120)
    text = (proc.stdout or proc.stderr or "").strip()
    if proc.returncode != 0:
        hint = f"; {sp['download_hint']}" if proc.returncode == 4 and sp["download_hint"] else ""
        raise ControllerError(f"{mid}: {text[-800:] or f'exit {proc.returncode}'}{hint}; nothing was started")
    event("launched", model=mid, host=sp["rank0"], output=text)
    if not wait:
        return sp
    event("waiting", model=mid, host=sp["rank0"], ready_path=sp["ready_path"])
    start = clock()
    while clock() - start < sp["ready_timeout"]:
        if sp["served"] in served_models(sp["url"], http):
            code, _ = http(sp["url"] + sp["ready_path"])
            if code == 200:
                event("ready", model=mid, served=sp["served"], url=sp["url"], host=sp["rank0"])
                return sp
        st = ssh(sp["rank0"], status_script(sp), 30)
        head = (st.stdout or "").splitlines()
        first = head[0] if head else ""
        if first.startswith("alive=0") and first.split("rc=", 1)[-1].strip() not in ("", "0"):
            raise ControllerError(f"{mid}: the recipe's start failed ({first}):\n" + "\n".join(head[1:])[-1500:])
        event("poll", model=mid, host=sp["rank0"], detail=first or "starting", elapsed=int(clock() - start))
        sleep(POLL_SECONDS)
    raise ControllerError(f"{mid}: not ready after {sp['ready_timeout']} s; the ranks were left running for "
                          "inspection: spark-serve stop --node ring")


def live(cfg: dict, http=http_json) -> list[dict]:
    """Every mia-ring card whose served name answers on its port (one probe a URL)."""
    plans = []
    for mid, model in cards(cfg).items():
        try:
            plans.append(spec(cfg, mid, model))
        except ControllerError:
            continue
    urls = sorted({sp["url"] for sp in plans})
    if not urls:
        return []
    with ThreadPoolExecutor(max_workers=min(8, len(urls))) as pool:
        served = dict(zip(urls, pool.map(lambda u: served_models(u, http), urls)))
    return [{"model": sp["id"], "served": sp["served"], "url": sp["url"], "host": sp["rank0"], "ready": True}
            for sp in plans if sp["served"] and sp["served"] in served.get(sp["url"], [])]


def status_rows(cfg: dict, http=http_json) -> list[dict]:
    try:
        return live(cfg, http)
    except Exception as exc:  # noqa: BLE001 - status must never fail because of a ring probe
        return [{"error": str(exc)}]


def running_containers(cfg: dict, ssh, host: str) -> set[str]:
    proc = ssh(host, "docker ps --format '{{.Names}}'\n", 30)
    return {ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()}


def running_processes(ssh, host: str, names: list[str]) -> set[str]:
    script = "".join(f"pgrep -x {shlex.quote(n)} >/dev/null && echo {shlex.quote(n)}\n" for n in names)
    proc = ssh(host, script + "true\n", 30)
    return {ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()}


def stop(cfg: dict, mid: str, model: dict, event, *, print_cmd: bool = False, out=print, ssh=None) -> None:
    sp = spec(cfg, mid, model)
    if print_cmd:
        out(f"# mia-ring stop {mid}: the recipe's {sp['stop']} on rank 0 {sp['rank0']} stops its ranks on "
            f"{', '.join(sp['hosts'])} ({'containers ' + ', '.join(sp['containers']) if sp['containers'] else 'processes ' + ', '.join(sp['processes'])} only)")
        out(shlex.join(ssh_argv(cfg, sp["rank0"])) + " <<'SPARK_SERVE'")
        out(stop_script(sp).rstrip("\n"))
        out("SPARK_SERVE")
        return
    ssh = ssh or default_ssh(cfg)
    proc = ssh(sp["rank0"], stop_script(sp), STOP_SECONDS)
    text = (proc.stdout or proc.stderr or "").strip()
    if proc.returncode != 0:
        raise ControllerError(f"{mid}: stop failed: {text[-800:] or f'exit {proc.returncode}'}")
    event("stop", host=sp["rank0"], model=mid, output=text.splitlines()[-1] if text else "stopped")


def stop_running(cfg: dict, event, *, ssh=None, http=http_json) -> list[str]:
    """Stop whichever mia-ring recipe holds the ring (by served name, else by container name)."""
    ssh = ssh or default_ssh(cfg)
    found = [row["model"] for row in live(cfg, http)]
    if not found:
        plans = {}
        for mid, model in cards(cfg).items():
            try:
                plans[mid] = spec(cfg, mid, model)
            except ControllerError:
                continue
        if plans:
            rank0 = next(iter(plans.values()))["rank0"]
            names = running_containers(cfg, ssh, rank0)
            if any(sp["processes"] for sp in plans.values()):
                names |= running_processes(ssh, rank0, sorted({p for sp in plans.values() for p in sp["processes"]}))
            for mid, sp in plans.items():
                if names & set(sp["containers"] + sp["processes"]):
                    found.append(mid)
                    break  # one recipe's stop script covers containers it shares with another
    for mid in found:
        stop(cfg, mid, cfg["models"][mid], event, ssh=ssh)
    return found


def pull(cfg: dict, mid: str, model: dict, out=print, ssh=None) -> None:
    sp = spec(cfg, mid, model)
    ssh = ssh or default_ssh(cfg)
    proc = ssh(sp["rank0"], pull_script(sp), 600)
    text = (proc.stdout or proc.stderr or "").strip()
    if proc.returncode != 0:
        raise ControllerError(f"{mid}: pull failed on {sp['rank0']}: {text[-800:]}")
    out(f"{sp['rank0']}: {text.splitlines()[-1] if text else 'ok'}")
    out(f"weights are not downloaded by spark-serve pull; {sp['download_hint'] or 'stage them per the card notes'}")
