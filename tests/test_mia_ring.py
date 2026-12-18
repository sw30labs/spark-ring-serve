"""MiaAI-Lab 4-Spark switchless-ring recipes (wrapper = "mia-ring", 2026-12-13).

spark-serve runs each recipe's own launcher on rank 0 with the ring in cable order;
the recipe writes its per-rank NCCL graph files and ring NCCL settings itself.
"""
import copy
import importlib.machinery
import importlib.util
import json
import subprocess
import tomllib
from pathlib import Path

import pytest

import spark_serve_mia_ring as mia
from spark_serve_controller import ControllerError

ROOT = Path(__file__).resolve().parents[1]
loader = importlib.machinery.SourceFileLoader("mia_ring_cli_test", str(ROOT / "spark-serve"))
spec_ = importlib.util.spec_from_loader(loader.name, loader)
cli = importlib.util.module_from_spec(spec_)
loader.exec_module(cli)

ORDER = ["sparkone", "sparkfour", "sparkthree", "sparktwo"]
LAN = {"sparkone": "192.168.86.57", "sparkfour": "192.168.86.104",
       "sparkthree": "192.168.86.43", "sparktwo": "192.168.86.53"}
SHIPPED = {"glm53-flash-ring": (8020, "GLM-5.3-Flash", "./start-tp4-switchless.sh", "./stop-tp4.sh"),
           "dsv41-1017-ring": (8030, "DeepSeek-V4.1-Flash-1017", "./start-switchless.sh", "./stop.sh"),
           "dsv41-1214-ring": (8060, "DeepSeek-V4.1-Flash-1214", "./start-switchless.sh", "./stop.sh"),
           "ergo-ring": (8040, "Ergo-1.1T", "./start-switchless.sh", "./stop.sh"),
           "glm53-full-ring": (8050, "GLM-5.3-EXL3-K4", "./start-switchless.sh", "./stop.sh")}
COMMIT = "6c55c20da31a02d6d381a268fa42f8a9ebe0c5d2"


def shipped():
    with (ROOT / "models.toml").open("rb") as f:
        return tomllib.load(f)


def card(**over):
    table = {"repo": "https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104", "commit": COMMIT,
             "checkout": "/home/spider/REPOS/mia-ring/GLM", "start": "./start-tp4-switchless.sh",
             "stop": "./stop-tp4.sh", "containers": ["glm53-spark"],
             "weights": ["/home/spider/.cache/aevonix-glm53/model/config.json"],
             "worker_weights": ["/home/spider/.cache/aevonix-glm53/model/config.json"],
             "env": {"MODEL_SOURCE": "local", "WORKER_WEIGHTS": "check"}}
    table.update(over.pop("table", {}))
    model = {"wrapper": "mia-ring", "nnodes": 4, "tensor_parallel": 4, "port": 8020, "served_name": "GLM-5.3-Flash",
             "label": "GLM ring", "max_model_len": 1048576, "ready_path": "/health", "ready_timeout": 60,
             "mia_ring": table}
    model.update(over)
    return model


def catalog(**over):
    return {
        "cluster": {"head": "sparkone", "worker": "sparktwo", "nnodes": 2, "port": 8000,
                    "lan_url": "http://sparkone.local:8000", "ssh_opts": ["-o", "BatchMode=yes"],
                    "stop_names": [], "ring": {"order": list(ORDER), "master_addr": "192.168.86.57",
                                               "lan": dict(LAN), "nccl": {"NCCL_CUMEM_ENABLE": "1"},
                                               "ssh_user": "spider"}},
        "models": {"glm": card(**over), "pair": {"served_name": "pair", "image": "img:1"}},
    }


def proc(code=0, out="", err=""):
    return subprocess.CompletedProcess([], code, out, err)


class FakeSSH:
    def __init__(self, responses=None):
        self.calls = []
        self.responses = responses or {}

    def __call__(self, host, script, timeout):
        self.calls.append((host, script))
        for key, value in self.responses.items():
            if key in script:
                return value(host) if callable(value) else value
        return proc()


def events():
    seen = []
    return seen, (lambda name, **fields: seen.append((name, fields)))


# --- the shipped catalog ------------------------------------------------------------------------------------------

def test_shipped_catalog_has_the_four_ring_cards_on_distinct_ports():
    cfg = shipped()
    found = mia.cards(cfg)
    assert set(found) == set(SHIPPED)
    ports = set()
    for mid, (port, served, start, stop) in SHIPPED.items():
        sp = mia.spec(cfg, mid, found[mid])
        assert sp["hosts"] == ORDER and sp["rank0"] == "sparkone"
        assert sp["workers"] == [f"spider@{LAN[h]}" for h in ORDER[1:]]
        env = dict(sp["env"])
        assert (env["WORKER"], env["WORKER2"], env["WORKER3"]) == tuple(sp["workers"])
        assert env["MASTER_ADDR"] == "192.168.86.57" and env["PORT"] == str(port)
        assert not any(k.startswith("NCCL_") for k in env)
        assert (sp["port"], sp["served"], sp["start"], sp["stop"]) == (port, served, start, stop)
        assert sp["url"] == f"http://192.168.86.57:{port}"
        assert sp["checkout"].startswith("/home/spider/REPOS/mia-ring/") and len(sp["commit"]) == 40
        ports.add(port)
    assert len(ports) == len(SHIPPED) and not ports & {8000, 8080, 8108, 8109, 8731, 8888}


def test_shipped_cards_never_trigger_unplanned_downloads():
    cfg = shipped()
    env = {mid: dict(mia.spec(cfg, mid, m)["env"]) for mid, m in mia.cards(cfg).items()}
    assert env["glm53-flash-ring"]["MODEL_SOURCE"] == "local" and env["glm53-flash-ring"]["WORKER_WEIGHTS"] == "check"
    assert env["glm53-full-ring"]["MODEL_SOURCE"] == "local" and env["glm53-full-ring"]["MODEL_FORMAT"] == "k4"
    assert env["glm53-full-ring"]["ROCE_RING"] == "1"
    assert env["ergo-ring"]["AUTO_DOWNLOAD"] == "0"
    for mid, m in mia.cards(cfg).items():
        assert m["mia_ring"]["weights"], mid
        assert m["mia_ring"].get("download_hint"), mid


@pytest.mark.parametrize("mid", sorted(SHIPPED))
def test_cli_print_cmd_for_each_shipped_card(capsys, mid):
    cli.cmd_up(shipped(), mid, no_hermes=True, no_wait=True, json_mode=False, print_cmd=True)
    out = capsys.readouterr().out
    port, served, start, _ = SHIPPED[mid]
    assert "sparkone -> sparkfour -> sparkthree -> sparktwo" in out
    assert "ssh -o BatchMode=yes -o ConnectTimeout=8 sparkone bash -s" in out
    assert "WORKER=spider@192.168.86.104 WORKER2=spider@192.168.86.43 WORKER3=spider@192.168.86.53" in out
    assert f"PORT={port}" in out and start in out and f"serves {served}" in out
    assert "StrictHostKeyChecking" not in out and "NCCL_" not in out.split("SPARK_SERVE")[1]


def test_cli_start_alias_and_stop_model_parse():
    parser = cli.build_parser(("sparkthree",), ("sparkfour",))
    args = parser.parse_args(["start", "glm53-flash-ring", "--print-cmd"])
    assert args.cmd == "start" and args.model == "glm53-flash-ring"
    assert parser.parse_args(["stop", "--node", "ring", "--model", "ergo-ring"]).model == "ergo-ring"


def test_cli_list_json_marks_mia_ring_backend(capsys, monkeypatch):
    monkeypatch.setattr(cli, "catalog_freshness", lambda *a, **k: {})
    cli.cmd_list_json(shipped())
    rows = {row["id"]: row for row in json.loads(capsys.readouterr().out)}
    for mid, (port, *_rest) in SHIPPED.items():
        assert rows[mid]["backend"] == "mia-ring" and rows[mid]["topology"] == "distributed"
        assert rows[mid]["endpoint"] == f"http://192.168.86.57:{port}" and rows[mid]["launch"] is True


# --- validation ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("over, message", [
    ({"nnodes": 2}, "nnodes = 4"),
    ({"tensor_parallel": 2}, "tensor_parallel"),
    ({"port": "8020"}, "integer port"),
    ({"table": {"commit": "6c55c20"}}, "40-character"),
    ({"table": {"repo": "git@github.com:x/y"}}, "https://github.com"),
    ({"table": {"start": "start.sh; rm -rf /"}}, "./script.sh"),
    ({"table": {"checkout": "relative/path"}}, "absolute path"),
    ({"table": {"checkout": "/home/spider/$(id)"}}, "absolute path"),
    ({"table": {"env": {"NCCL_IB_MERGE_NICS": "1"}}}, "NCCL_"),
    ({"table": {"env": {"WORKER": "x"}}}, "reserved"),
    ({"table": {"env": {"HF_TOKEN": "x"}}}, "reserved"),
    ({"table": {"env": {"ROCE_RING": True}}}, "string or number"),
    ({"table": {"containers": []}}, "containers"),
    ({"table": {"weights": []}}, "weights"),
])
def test_spec_refuses_bad_cards(over, message):
    cfg = catalog(**over)
    with pytest.raises(ControllerError, match=message):
        mia.spec(cfg, "glm", cfg["models"]["glm"])


def test_spec_needs_ring_and_ssh_user():
    cfg = catalog()
    del cfg["cluster"]["ring"]["ssh_user"]
    with pytest.raises(ControllerError, match="ssh_user"):
        mia.spec(cfg, "glm", cfg["models"]["glm"])
    cfg = catalog()
    del cfg["cluster"]["ring"]
    with pytest.raises(ControllerError, match=r"\[cluster.ring\]"):
        mia.spec(cfg, "glm", cfg["models"]["glm"])


def test_start_script_guards_then_detaches_the_recipe():
    cfg = catalog()
    sp = mia.spec(cfg, "glm", cfg["models"]["glm"])
    script = mia.start_script(sp)
    order = [script.index(s) for s in ("cd /home/spider/REPOS/mia-ring/GLM", "git rev-parse HEAD",
                                       "git status --porcelain", "E_MIA_WEIGHTS", "nohup setsid")]
    assert order == sorted(order)
    assert COMMIT in script and "exit 4" in script and "E_MIA_RUNNING" in script
    assert "WORKER=spider@192.168.86.104 WORKER2=spider@192.168.86.43 WORKER3=spider@192.168.86.53" in script
    assert "MASTER_ADDR=192.168.86.57 PORT=8020 MODEL_SOURCE=local WORKER_WEIGHTS=check ./start-tp4-switchless.sh" in script
    assert ".rc" in script and ".pid" in script
    assert "./stop-tp4.sh" in mia.stop_script(sp) and COMMIT in mia.stop_script(sp)
    pull = mia.pull_script(sp)
    assert "git clone -q https://github.com/MiaAI-Lab/GLM-5.3-Flash-DGX-Sparks-1104" in pull
    assert f"checkout -q {COMMIT}" in pull and "E_MIA_DIRTY" in pull


# --- up / stop with fakes -----------------------------------------------------------------------------------------

def http_for(served=(), health=200):
    def http(url, timeout=2.5):
        if url.endswith("/v1/models"):
            return (200, {"data": [{"id": s} for s in served]}) if served else (0, None)
        return (health, {})
    return http


def test_up_refuses_when_any_ring_gpu_is_busy():
    cfg = catalog()
    ssh = FakeSSH({"nvidia-smi": lambda host: proc(out="4242, basalt\n" if host == "sparkthree" else "")})
    seen, event = events()
    with pytest.raises(ControllerError, match="sparkthree: 4242, basalt"):
        mia.up(cfg, "glm", cfg["models"]["glm"], event, ssh=ssh, http=http_for())
    assert not any("nohup" in s for _, s in ssh.calls) and not seen


def test_up_refuses_missing_worker_weights_before_launch():
    cfg = catalog()
    ssh = FakeSSH({"E_MIA_WEIGHTS": lambda host: proc(1, out=f"E_MIA_WEIGHTS: {host} has no x")
                   if host == "sparkfour" else proc()})
    with pytest.raises(ControllerError, match="sparkfour has no"):
        mia.up(cfg, "glm", cfg["models"]["glm"], events()[1], ssh=ssh, http=http_for())
    assert not any("nohup" in s for _, s in ssh.calls)


def test_up_launches_on_rank0_and_waits_for_served_name():
    cfg = catalog()
    ssh = FakeSSH({"nohup": proc(out="launched pid 7 log x")})
    state = {"n": 0}

    def http(url, timeout=2.5):
        state["n"] += 1
        if state["n"] <= 1:
            return (0, None)  # already-serving probe: nothing yet
        if state["n"] <= 3:
            return (0, None)
        return http_for(served=["GLM-5.3-Flash"])(url)

    seen, event = events()
    mia.up(cfg, "glm", cfg["models"]["glm"], event, ssh=ssh, http=http, sleep=lambda s: None)
    names = [n for n, _ in seen]
    assert names[0] == "start" and "launched" in names and names[-1] == "ready"
    launch = [h for h, s in ssh.calls if "nohup" in s]
    assert launch == ["sparkone"]
    gpu_hosts = sorted(h for h, s in ssh.calls if "nvidia-smi" in s)
    assert gpu_hosts == sorted(ORDER)


def test_up_reports_recipe_failure_with_log_tail():
    cfg = catalog()
    ssh = FakeSSH({"nohup": proc(out="launched"), "alive=$alive": proc(out="alive=0 rc=1\n[E_FABRIC] not one ring")})
    with pytest.raises(ControllerError, match="E_FABRIC"):
        mia.up(cfg, "glm", cfg["models"]["glm"], events()[1], ssh=ssh, http=http_for(), sleep=lambda s: None)


def test_up_is_a_noop_when_already_serving():
    cfg = catalog()
    ssh = FakeSSH()
    seen, event = events()
    mia.up(cfg, "glm", cfg["models"]["glm"], event, ssh=ssh, http=http_for(served=["GLM-5.3-Flash"]))
    assert ssh.calls == [] and seen[0][0] == "ready" and seen[0][1]["already"] is True


def test_stop_running_by_served_name_then_by_container():
    cfg = catalog()
    ssh = FakeSSH({"./stop-tp4.sh": proc(out="stopped 4 ranks")})
    seen, event = events()
    assert mia.stop_running(cfg, event, ssh=ssh, http=http_for(served=["GLM-5.3-Flash"])) == ["glm"]
    assert [h for h, s in ssh.calls if "./stop-tp4.sh" in s] == ["sparkone"]
    ssh = FakeSSH({"docker ps": proc(out="sparkDash\nglm53-spark\n"), "./stop-tp4.sh": proc(out="ok")})
    assert mia.stop_running(cfg, events()[1], ssh=ssh, http=http_for()) == ["glm"]
    ssh = FakeSSH({"docker ps": proc(out="sparkDash\n")})
    assert mia.stop_running(cfg, events()[1], ssh=ssh, http=http_for()) == []


def test_cli_refuses_pair_placement_and_nnodes_for_ring_cards(capsys):
    cfg = shipped()
    for kwargs in ({"node": "head"}, {"nnodes": 2}):
        with pytest.raises(SystemExit):
            cli.cmd_up(cfg, "glm53-flash-ring", no_hermes=True, no_wait=True, json_mode=False, print_cmd=True,
                       **kwargs)


def test_cli_accepts_gui_both_placement_for_ring_cards(capsys):
    # The GUI starts every distributed card with --node both.
    cli.cmd_up(shipped(), "glm53-flash-ring", no_hermes=True, no_wait=True, json_mode=True, print_cmd=True,
               node="both")
    assert "./start-tp4-switchless.sh" in capsys.readouterr().out


def test_pair_stop_also_ends_a_running_ring_recipe(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli.mia_ring, "stop_running", lambda cfg, event: calls.append("mia") or [])
    monkeypatch.setattr(cli, "batch_guard", lambda cfg: None)

    class Ctl:
        def __init__(self, *a, **k):
            pass

        def switch(self, *a, **k):
            calls.append("controller")
    monkeypatch.setattr(cli, "Controller", Ctl)
    cli.cmd_stop(shipped(), node="both")
    assert calls == ["mia", "controller"]


def test_cli_stop_model_refuses_non_ring_cards():
    with pytest.raises(SystemExit):
        cli.cmd_stop(shipped(), node="ring", model="glm53-tensorfold", print_cmd=True)


def test_status_rows_never_raise():
    cfg = catalog()
    assert mia.status_rows(cfg, http=http_for()) == []
    rows = mia.status_rows(cfg, http=http_for(served=["GLM-5.3-Flash"]))
    assert rows == [{"model": "glm", "served": "GLM-5.3-Flash", "url": "http://192.168.86.57:8020",
                     "host": "sparkone", "ready": True}]
    broken = copy.deepcopy(cfg)
    broken["models"]["glm"]["mia_ring"]["commit"] = "bad"
    assert mia.status_rows(broken, http=http_for(served=["GLM-5.3-Flash"])) == []


def test_native_recipe_names_processes_instead_of_containers():
    cfg = catalog()
    sp = mia.spec(cfg, "native", card(table={"containers": [], "processes": ["dsgb10_rank", "dsfront"]}))
    assert sp["containers"] == [] and sp["processes"] == ["dsgb10_rank", "dsfront"]
    with pytest.raises(ControllerError, match="processes"):
        mia.spec(cfg, "native", card(table={"containers": [], "processes": []}))
    with pytest.raises(ControllerError, match="container names"):
        mia.spec(cfg, "native", card(table={"containers": [], "processes": ["rm -rf"]}))
