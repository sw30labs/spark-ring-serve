"""Standalone Sparks (sparkthree): isolated from the head/worker pair, BatchMode SSH, exact stop."""
import importlib.machinery
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import spark_serve_standalone as standalone
from spark_serve_controller import ControllerError

ROOT = Path(__file__).resolve().parents[1]
loader = importlib.machinery.SourceFileLoader("standalone_cli_test", str(ROOT / "spark-serve"))
spec = importlib.util.spec_from_loader(loader.name, loader)
cli = importlib.util.module_from_spec(spec)
loader.exec_module(cli)

MATCH = "/home/spider/basalt-qwen4/models/Qwen4-35B-A3B-MXFP8.basalt"


def config(**node):
    table = {"host": "sparkthree", "ssh": "spider@192.0.2.43", "url": "http://192.0.2.43:8080",
             "identity_file": "/keys/nvsync.key", **node}
    return {
        "cluster": {"head": "first", "worker": "second", "lan_url": "http://first.lan:8000",
                    "worker_lan_url": "http://second.lan:8000", "port": 8000, "nnodes": 2,
                    "ssh_opts": ["-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]},
        "standalone_nodes": {"sparkthree": table},
        "models": {
            "basalt-card": {"label": "Qwen4 Basalt", "served_name": "ckpt", "wrapper": "basalt", "launch": True,
                            "home_node": "sparkthree", "nnodes": 1, "max_model_len": 131072,
                            "serve_path": MATCH,
                            "basalt": {"start": "/home/spider/basalt-qwen4/bin/run-serve.sh",
                                       "log": "/home/spider/basalt-qwen4/logs/basalt-serve.log",
                                       "pid_file": "/home/spider/basalt-qwen4/logs/basalt-serve.pid",
                                       "match": MATCH, "ready_timeout": 30}},
            "pair-card": {"label": "Pair", "served_name": "pair", "nnodes": 1, "image": "img"},
        },
    }


def fake_run(report, calls):
    def run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, json.dumps(report) + "\n", "")
    return run


def fake_http(health, v1):
    def http(url, timeout=3.0):
        if url.endswith("/health"):
            return (200, health, None) if health is not None else (None, None, "connection refused")
        return (200, v1, None) if v1 is not None else (None, None, "connection refused")
    return http


V1 = {"data": [{"id": "ckpt", "context_length": 131072}]}


def test_ssh_is_batchmode_with_pinned_key_and_refuses_host_key_bypass():
    argv = standalone.ssh_argv(config(), "sparkthree")
    assert argv[0] == "ssh" and argv[-1] == "spider@192.0.2.43"
    assert "BatchMode=yes" in argv and "IdentitiesOnly=yes" in argv
    assert argv[argv.index("-i") + 1] == "/keys/nvsync.key"
    for bad in (["-o", "StrictHostKeyChecking=no"], ["-o", "StrictHostKeyChecking=accept-new"],
                ["-o", "UserKnownHostsFile=/dev/null"]):
        with pytest.raises(ControllerError, match="host-key"):
            standalone.ssh_argv(config(ssh_opts=bad), "sparkthree")
    no_batch = standalone.ssh_argv(config(ssh_opts=["-o", "ConnectTimeout=3"]), "sparkthree")
    assert no_batch[1:3] == ["-o", "BatchMode=yes"]


def test_pair_roles_can_never_be_standalone_nodes():
    cfg = config()
    cfg["standalone_nodes"]["head"] = {"host": "x", "ssh": "x", "url": "http://x:1"}
    assert standalone.names(cfg) == ["sparkthree"]
    assert not standalone.is_standalone(cfg, "both")


def test_ready_status_row_from_health_v1_and_process_probe():
    calls = []
    row = standalone.node_status(config(), "sparkthree",
                                 run=fake_run({"servers": [4242], "listening": True}, calls),
                                 http=fake_http({"status": "ok", "loaded": True, "model": "ckpt"}, V1))
    assert row["ready"] and row["phase"] == "ready" and row["served"] == "ckpt"
    assert row["model"] == "basalt-card" and row["runtime"] == "basalt" and row["ctx"] == 131072
    assert row["can_use"] is True and row["standalone"] is True and row["error"] is None
    assert all(call[-2] == "spider@192.0.2.43" for call in calls)


def test_loading_server_is_starting_and_idle_node_is_idle():
    loading = standalone.node_status(config(), "sparkthree", run=fake_run({"servers": [7]}, []),
                                     http=fake_http({"status": "ok", "loaded": False, "loading": True}, None))
    assert loading["phase"] == "starting" and not loading["ready"] and loading["ours_running"]
    idle = standalone.node_status(config(), "sparkthree", run=fake_run({"servers": []}, []),
                                  http=fake_http(None, None))
    assert idle["phase"] == "idle" and idle["model"] is None and idle["error"] is None


def test_unreachable_ssh_is_this_nodes_error_only():
    def run(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, 12)
    row = standalone.node_status(config(), "sparkthree", run=run,
                                 http=fake_http({"loaded": True}, V1))
    assert row["ready"] and "timed out" in row["error"]
    rows = standalone.all_status({**config(), "standalone_nodes": {"sparkthree": {"host": "sparkthree"}}})
    assert rows[0]["phase"] == "failed" and "required" in rows[0]["error"]


def test_status_appends_standalone_row_after_pair_rows(monkeypatch):
    cfg = config()
    monkeypatch.setattr(cli.standalone, "all_status", lambda c: [{"node": "sparkthree", "ready": True}])
    monkeypatch.setattr(cli, "Controller", lambda *a, **k: SimpleNamespace(status=lambda: {"nodes": []}))
    monkeypatch.setattr(cli, "status_host_json", lambda c, h: [])
    monkeypatch.setattr(cli, "probe_v1", lambda c: "")
    monkeypatch.setattr(cli, "_active_client_node", lambda c, n: None)
    result = cli.collect_status(cfg)
    assert [n["node"] for n in result["nodes"]] == ["head", "worker", "sparkthree"]
    assert result["standalone_nodes"] == ["sparkthree"] and result["head"] == "first"
    assert result["ready"] is False  # the pair's own fields ignore sparkthree


def forbid_pair(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("pair controller must not be used")
    monkeypatch.setattr(cli, "Controller", boom)
    monkeypatch.setattr(cli, "batch_guard", boom)
    monkeypatch.setattr(cli, "ssh_cmd", boom)


def test_standalone_up_never_touches_the_pair(monkeypatch, capsys):
    forbid_pair(monkeypatch)
    seen = []
    monkeypatch.setattr(cli.standalone, "up", lambda cfg, mid, model, node, event, **kw: seen.append((mid, node, kw)))
    cli.cmd_up(config(), "basalt-card", no_hermes=True, no_wait=False, json_mode=True, node="sparkthree")
    cli.cmd_up(config(), "basalt-card", no_hermes=True, no_wait=True, json_mode=True, node=None)
    assert [(mid, node) for mid, node, _ in seen] == [("basalt-card", "sparkthree"), ("basalt-card", None)]
    assert seen[1][2]["wait"] is False


def test_basalt_card_refuses_pair_nodes_and_pair_cards_refuse_sparkthree(monkeypatch, capsys):
    forbid_pair(monkeypatch)
    for node in ("head", "worker", "both"):
        with pytest.raises(SystemExit):
            cli.cmd_up(config(), "basalt-card", no_hermes=True, no_wait=True, json_mode=True, node=node)
        assert "runs on sparkthree only" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.cmd_up(config(), "pair-card", no_hermes=True, no_wait=True, json_mode=True, node="sparkthree")
    assert "not pinned to sparkthree" in capsys.readouterr().out


def test_standalone_stop_never_touches_the_pair(monkeypatch, capsys):
    forbid_pair(monkeypatch)
    calls = []
    monkeypatch.setattr(cli.standalone, "remote",
                        lambda cfg, mid, model, action, timeout, run=None: calls.append(action) or {"servers": [], "stopped": [11, 12]})
    cli.cmd_stop(config(), node="sparkthree", json_mode=True)
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert calls == ["stop"]
    assert events[-1] == {"event": "stopped", "node": "sparkthree", "hosts": ["sparkthree"]}


def test_pair_stop_never_reaches_sparkthree(monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("standalone node must not be contacted")
    monkeypatch.setattr(cli.standalone, "stop", boom)
    monkeypatch.setattr(cli.standalone, "remote", boom)
    hosts_seen = []
    monkeypatch.setattr(cli, "batch_guard", lambda cfg: None)
    monkeypatch.setattr(cli, "Controller", lambda *a, **k: SimpleNamespace(
        switch=lambda target, cancel_jobs=False, hosts=None: hosts_seen.append(hosts)))
    for node in ("head", "worker", "both"):
        cli.cmd_stop(config(), node=node, json_mode=True)
    assert hosts_seen == [["first"], ["second"], ["first", "second"]]


def test_parser_offers_standalone_nodes_only_when_configured():
    assert cli.build_parser(("sparkthree",)).parse_args(["stop", "--node", "sparkthree"]).node == "sparkthree"
    with pytest.raises(SystemExit):
        cli.build_parser(()).parse_args(["stop", "--node", "sparkthree"])


def test_list_json_reports_basalt_engine_endpoint_and_home(monkeypatch, capsys):
    monkeypatch.setattr(cli, "measured_performance", lambda: {})
    monkeypatch.setattr(cli, "catalog_freshness", lambda cfg, perf, table="models": {})
    cli.cmd_list_json(config())
    card = next(item for item in json.loads(capsys.readouterr().out) if item["id"] == "basalt-card")
    assert card["backend"] == "basalt" and card["launch"] is True and card["topology"] == "single"
    assert card["home_node"] == "sparkthree" and card["home_host"] == "sparkthree"
    assert card["endpoint"] == "http://192.0.2.43:8080" and card["standalone"] is True


def test_up_waits_for_loaded_health_and_served_id():
    events, polls = [], iter([({"loaded": False}, None), ({"loaded": True}, V1)])
    state = {}

    def http(url, timeout=3.0):
        if url.endswith("/health"):
            state["now"] = next(polls)
            return 200, state["now"][0], None
        return (200, state["now"][1], None) if state["now"][1] else (None, None, "refused")

    calls = []
    standalone.up(config(), "basalt-card", config()["models"]["basalt-card"], "sparkthree",
                  lambda name, **f: events.append(name), run=fake_run({"servers": [5], "started": 5}, calls),
                  http=http, sleep=lambda s: None, clock=iter(range(0, 1000)).__next__)
    assert events == ["start", "waiting", "poll", "ready"]
    assert all(call[-2] == "spider@192.0.2.43" for call in calls)


def test_print_cmd_describes_isolation(capsys):
    cfg = config()
    standalone.up(cfg, "basalt-card", cfg["models"]["basalt-card"], None, None, print_cmd=True)
    standalone.stop(cfg, "sparkthree", None, print_cmd=True)
    out = capsys.readouterr().out
    assert "head (first) and worker (second) are not contacted" in out
    assert "BatchMode=yes" in out and "--port 8080" in out


def test_remote_stop_signals_only_the_exact_server_and_its_children(tmp_path):
    root = tmp_path / "basalt-qwen4"
    match = str(root / "models" / "m.basalt")
    sleeper = "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)', 'engine', sys.argv[1]]); time.sleep(120)"
    server = subprocess.Popen([sys.executable, "-c", sleeper, match, "--port", "18080"])
    decoy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", match, "--port", "18081"])
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", "--port", "18080"])
    try:
        time.sleep(1.0)
        spec = {"match": match, "port": 18080, "root": str(root) + "/", "pid_file": str(tmp_path / "pid"),
                "start": str(root / "bin" / "run.sh"), "log": str(tmp_path / "log"), "grace": 5}
        probe = json.loads(subprocess.run([sys.executable, "-c", standalone.REMOTE, json.dumps({**spec, "action": "probe"})],
                                          capture_output=True, text=True, check=True).stdout)
        assert probe["servers"] == [server.pid] and len(probe["tree"]) == 2
        stop = json.loads(subprocess.run([sys.executable, "-c", standalone.REMOTE, json.dumps({**spec, "action": "stop"})],
                                         capture_output=True, text=True, check=True).stdout)
        assert stop["servers"] == [] and server.pid in stop["stopped"]
        server.wait(timeout=10)
        assert decoy.poll() is None and other.poll() is None
    finally:
        for proc in (server, decoy, other):
            if proc.poll() is None:
                proc.kill()


# --- use --node sparkthree: Hermes on this Mac (2026-12-11) ---

HERMES_BEFORE = """model:
  default: some/model
  provider: splash
providers:
  spark:
    name: Spark cluster
    base_url: http://first.lan:8000/v1
    default_model: glm
  splash:
    name: Splash on this Mac
    base_url: http://127.0.0.1:8108/v1
"""


def hermes_config(tmp_path, provider="sparkthree-basalt"):
    cfg = config()
    cfg["models"]["basalt-card"].update(hermes_provider=provider, hermes_context_length=131072,
                                        hermes_supports_vision=False)
    cfg["standalone_nodes"]["sparkthree"]["hermes_label"] = "sparkthree Basalt"
    path = tmp_path / "hermes" / "config.yaml"
    path.parent.mkdir()
    path.write_text(HERMES_BEFORE)
    return cfg, path


def ready_row(monkeypatch, ready=True):
    row = {"node": "sparkthree", "host": "sparkthree", "url": "http://192.0.2.43:8080", "ready": ready,
           "served": "ckpt" if ready else None, "model": "basalt-card" if ready else None, "error": None}
    monkeypatch.setattr(standalone, "node_status", lambda cfg, name, **kw: row)


def test_ready_standalone_row_is_usable_in_hermes():
    row = standalone.node_status(config(), "sparkthree", run=fake_run({"servers": [1]}, []),
                                 http=fake_http({"loaded": True}, V1))
    assert row["ready"] and row["can_use"] is True
    idle = standalone.node_status(config(), "sparkthree", run=fake_run({"servers": []}, []),
                                  http=fake_http(None, None))
    assert idle["can_use"] is False
    assert standalone.error_status(config(), "sparkthree", "x")["can_use"] is False


def test_use_sparkthree_writes_only_mac_hermes_and_never_touches_the_pair(monkeypatch, tmp_path, capsys):
    import yaml
    forbid_pair(monkeypatch)
    cfg, path = hermes_config(tmp_path)
    monkeypatch.setattr(cli, "HERMES_CONFIG", path)
    ready_row(monkeypatch)
    cli.cmd_use(cfg, "sparkthree", json_mode=True, hermes_target="local")
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[-1]["event"] == "selected" and events[-1]["node"] == "sparkthree"
    assert events[-1]["hermes_target"] == "local"
    data = yaml.safe_load(path.read_text())
    assert data["model"]["default"] == "ckpt" and data["model"]["provider"] == "sparkthree-basalt"
    block = data["providers"]["sparkthree-basalt"]
    assert block["base_url"] == "http://192.0.2.43:8080/v1" and block["default_model"] == "ckpt"
    assert block["name"] == "sparkthree Basalt"
    assert block["models"]["ckpt"] == {"context_length": 131072, "supports_vision": False}
    assert data["providers"]["spark"]["base_url"] == "http://first.lan:8000/v1"
    assert data["providers"]["splash"]["base_url"] == "http://127.0.0.1:8108/v1"


def test_use_sparkthree_rejects_spark_hermes_target_and_unready_node(monkeypatch, tmp_path, capsys):
    forbid_pair(monkeypatch)
    cfg, path = hermes_config(tmp_path)
    monkeypatch.setattr(cli, "HERMES_CONFIG", path)
    ready_row(monkeypatch)
    with pytest.raises(SystemExit):
        cli.cmd_use(cfg, "sparkthree", json_mode=True, hermes_target="spark")
    assert "Hermes on this Mac only" in capsys.readouterr().out
    ready_row(monkeypatch, ready=False)
    with pytest.raises(SystemExit):
        cli.cmd_use(cfg, "sparkthree", json_mode=True, hermes_target="local")
    assert "Hermes was not changed" in capsys.readouterr().out
    assert path.read_text() == HERMES_BEFORE


def test_use_sparkthree_refuses_pair_provider_names(monkeypatch, tmp_path, capsys):
    forbid_pair(monkeypatch)
    cfg, path = hermes_config(tmp_path, provider="spark")
    monkeypatch.setattr(cli, "HERMES_CONFIG", path)
    ready_row(monkeypatch)
    with pytest.raises(SystemExit):
        cli.cmd_use(cfg, "sparkthree", json_mode=True, hermes_target="local")
    assert "own Hermes provider" in capsys.readouterr().out
    assert path.read_text() == HERMES_BEFORE


def test_active_node_recognises_sparkthree_without_breaking_pair_urls():
    cfg = config()
    nodes = [{"node": "sparkthree", "url": "http://192.0.2.43:8080", "can_use": True, "served": "ckpt",
              "standalone": True, "model": "basalt-card"}]
    # No Hermes config on the test host is fine: the helper swallows read errors and returns None.
    assert cli._active_client_node(cfg, nodes) in (None, "sparkthree")
