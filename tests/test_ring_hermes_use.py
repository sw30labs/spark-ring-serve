"""use --node head/worker selects a live 4-Spark ring model for Hermes (mocked, no Sparks, no real config)."""
import contextlib
import importlib.machinery
import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
loader = importlib.machinery.SourceFileLoader("ring_hermes_test", str(ROOT / "spark-serve"))
spec = importlib.util.spec_from_loader(loader.name, loader)
cli = importlib.util.module_from_spec(spec)
loader.exec_module(cli)


def config():
    return {
        "cluster": {"head": "sparkone", "worker": "sparktwo", "port": 8000,
                    "lan_url": "http://sparkone.local:8000", "worker_lan_url": "http://spark-two.local:8000",
                    "nnodes": 2},
        "models": {
            "glm53-flash-ring": {"served_name": "GLM-5.3-Flash", "wrapper": "mia-ring", "nnodes": 4, "port": 8020},
            "dsv41-1017-ring": {"served_name": "DeepSeek-V4.1-Flash-1017", "wrapper": "mia-ring", "nnodes": 4, "port": 8030},
            "pair-model": {"served_name": "pair", "nnodes": 1},
        },
    }


def ring_row(mid="glm53-flash-ring", served="GLM-5.3-Flash", port=8020):
    return {"model": mid, "served": served, "url": f"http://192.168.86.57:{port}", "host": "sparkone", "ready": True}


def setup(monkeypatch, *, head_ready=False, mia_ring=None, ids=("GLM-5.3-Flash",)):
    controller = Mock()
    controller.lock.return_value = contextlib.nullcontext()
    monkeypatch.setattr(cli, "Controller", Mock(return_value=controller))
    nodes = [{"node": "head", "host": "sparkone", "can_use": head_ready,
              "model": "pair-model" if head_ready else None, "served": "pair" if head_ready else None,
              "url": "http://sparkone.local:8000"},
             {"node": "worker", "host": "sparktwo", "can_use": False, "model": None, "served": None,
              "url": "http://spark-two.local:8000"}]
    monkeypatch.setattr(cli, "collect_status", lambda cfg: {"nodes": nodes, "mia_ring": mia_ring or []})
    monkeypatch.setattr(cli.mia_ring, "served_models", lambda url, http=None: list(ids))
    patch = Mock(return_value=("patched", True))
    monkeypatch.setattr(cli, "_hermes_patch", patch)
    monkeypatch.setattr(cli, "launch_config", lambda cfg, mid, node: cfg)
    return patch


def events(capsys):
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


@pytest.mark.parametrize("node", ["head", "worker"])
@pytest.mark.parametrize("target", ["local", "spark"])
def test_live_ring_model_is_selected_on_the_head_ring_port(monkeypatch, capsys, node, target):
    patch = setup(monkeypatch, mia_ring=[ring_row()])
    cli.cmd_use(config(), node, json_mode=True, hermes_target=target)
    args, kwargs = patch.call_args
    assert kwargs["base_url"] == "http://sparkone.local:8020/v1"
    assert args[2]["served_name"] == "GLM-5.3-Flash" and args[1] == "glm53-flash-ring"
    assert kwargs["remote_host"] == ("sparkone" if target == "spark" else None)
    assert kwargs["move_ds4"] is False
    selected = next(e for e in events(capsys) if e["event"] == "selected")
    assert selected["ring"] is True and selected["url"] == "http://sparkone.local:8020/v1"


def test_model_id_comes_from_v1_models_when_it_differs(monkeypatch):
    patch = setup(monkeypatch, mia_ring=[ring_row()], ids=("GLM-5.3-Flash-live",))
    cli.cmd_use(config(), "head", json_mode=True)
    assert patch.call_args[0][2]["served_name"] == "GLM-5.3-Flash-live"


def test_verified_8000_model_keeps_the_existing_path(monkeypatch):
    patch = setup(monkeypatch, head_ready=True, mia_ring=[ring_row()])
    cli.cmd_use(config(), "head", json_mode=True)
    assert "base_url" not in patch.call_args.kwargs
    assert patch.call_args[0][1] == "pair-model"


def test_nothing_live_still_refuses(monkeypatch, capsys):
    patch = setup(monkeypatch, mia_ring=[])
    with pytest.raises(SystemExit):
        cli.cmd_use(config(), "head", json_mode=True)
    patch.assert_not_called()
    assert "no verified model endpoint" in capsys.readouterr().out


def test_two_live_ring_models_refuse_rather_than_guess(monkeypatch, capsys):
    patch = setup(monkeypatch, mia_ring=[ring_row(), ring_row("dsv41-1017-ring", "DeepSeek-V4.1-Flash-1017", 8030)])
    with pytest.raises(SystemExit):
        cli.cmd_use(config(), "head", json_mode=True)
    patch.assert_not_called()
    assert "more than one ring model" in capsys.readouterr().out


def test_error_rows_are_not_live(monkeypatch):
    setup(monkeypatch, mia_ring=[{"error": "probe failed"}])
    assert cli.ring_hermes_endpoint(config(), {"mia_ring": [{"error": "probe failed"}]}) is None


def test_print_only_never_writes(monkeypatch, capsys):
    patch = setup(monkeypatch, mia_ring=[ring_row()])
    cli.cmd_use(config(), "head", json_mode=True, print_only=True)
    patch.assert_not_called()
    assert any("nothing written" in e.get("detail", "") for e in events(capsys))
