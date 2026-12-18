"""4-Spark switchless ring: rank order, NCCL overrides, placement, controller and monitor.

Measured 2026-12-13 on sparkone -> sparkfour -> sparkthree -> sparktwo: Tree and
diagonal rank orders fail; NCCL_ALGO=Ring plus NCCL_CUMEM_ENABLE=1 reaches 23.9 GB/s.
"""
import copy
import importlib.machinery
import importlib.util
import json
from pathlib import Path

import pytest

import spark_serve_ring as ring
from spark_serve_controller import ControllerError, atomic_json
from spark_serve_monitor import HostCollector, Monitor, ring_card_nodes
from spark_serve_nodes import launch_config, placement
from test_controller import FakeController, config as controller_config, healthy

ROOT = Path(__file__).resolve().parents[1]
loader = importlib.machinery.SourceFileLoader("ring_cli_test", str(ROOT / "spark-serve"))
spec = importlib.util.spec_from_loader(loader.name, loader)
cli = importlib.util.module_from_spec(spec)
loader.exec_module(cli)

ORDER = ["sparkone", "sparkfour", "sparkthree", "sparktwo"]
LAN = {"sparkone": "192.168.86.57", "sparkfour": "192.168.86.104",
       "sparkthree": "192.168.86.43", "sparktwo": "192.168.86.53"}
VARIANT_B = {
    "NCCL_IB_HCA": "=rocep1s0f0,rocep1s0f1,roceP2p1s0f0,roceP2p1s0f1",
    "NCCL_IB_SUBNET_AWARE_ROUTING": "1", "NCCL_SOCKET_IFNAME": "enP7s7",
    "GLOO_SOCKET_IFNAME": "enP7s7", "TP_SOCKET_IFNAME": "enP7s7",
    "NCCL_IB_GID_INDEX": "3", "NCCL_NET_PLUGIN": "none", "NCCL_CUMEM_ENABLE": "0",
}


def catalog(with_ring=True):
    cfg = {
        "cluster": {"head": "sparkone", "worker": "sparktwo", "lan_url": "http://sparkone.local:8000",
                    "worker_lan_url": "http://spark-two.local:8000", "port": 8000, "nnodes": 2,
                    "tensor_parallel": 2, "master_addr": "192.168.100.10", "master_port": 29501,
                    "hf_cache_host": "/cache", "container": "vllm_cluster", "nccl": dict(VARIANT_B)},
        "models": {
            "pair": {"served_name": "pair", "hf_id": "org/pair", "image": "img:1", "hermes_provider": "spark",
                     "max_model_len": 4096, "vllm": {"args": ["--tensor-parallel-size", "2"]},
                     "env": {"NNODES": "2"}, "host_ip_head": "192.168.100.10", "host_ip_worker": "192.168.100.11"},
            "solo": {"served_name": "solo", "hf_id": "org/solo", "image": "img:1", "nnodes": 1,
                     "tensor_parallel": 1, "hermes_provider": "spark", "max_model_len": 4096},
            "piped": {"served_name": "piped", "hf_id": "org/piped", "image": "img:1", "hermes_provider": "spark",
                      "max_model_len": 4096,
                      "vllm": {"args": ["--tensor-parallel-size", "1", "--pipeline-parallel-size", "2"]}},
        },
        "standalone_nodes": {"sparkthree": {"host": "sparkthree", "ssh": "spider@192.168.86.43",
                                            "url": "http://192.168.86.43:8080"}},
    }
    if with_ring:
        cfg["cluster"]["ring"] = {"order": list(ORDER), "master_addr": "192.168.86.57", "lan": dict(LAN),
                                  "nccl": {"NCCL_CUMEM_ENABLE": "1"}}
    return cfg


# --- [cluster.ring] validation -------------------------------------------------

def test_ring_absent_is_inert():
    cfg = catalog(with_ring=False)
    assert ring.ring(cfg) is None and ring.extra_nodes(cfg) == [] and ring.nccl_overrides(cfg, 2) == []


@pytest.mark.parametrize("mutate, message", [
    (lambda r: r.update(order=ORDER[:3]), "4 distinct"),
    (lambda r: r.update(order=["sparkone", "sparkone", "sparkthree", "sparktwo"]), "4 distinct"),
    (lambda r: r.update(order=["sparkfour", "sparkone", "sparkthree", "sparktwo"]), "start with cluster.head"),
    (lambda r: r.update(order=["sparkone", "sparkfour", "sparktwo", "sparkthree"]), "ring neighbour"),
    (lambda r: r.pop("master_addr"), "master_addr"),
    (lambda r: r.update(lan=["x"]), "lan"),
    (lambda r: r.update(nccl="x"), "nccl"),
])
def test_ring_validation_rejects_bad_tables(mutate, message):
    cfg = catalog()
    mutate(cfg["cluster"]["ring"])
    with pytest.raises(ControllerError, match=message):
        ring.ring(cfg)


def test_valid_ring_and_extra_members():
    cfg = catalog()
    assert ring.ring(cfg)["order"] == ORDER
    extras = ring.extra_nodes(cfg)
    assert [(e["node"], e["host"], e["rank"], e["card"]) for e in extras] == [
        ("sparkfour", "sparkfour", 1, True), ("sparkthree-ring", "sparkthree", 2, False)]
    assert ring.node_names(cfg) == ["sparkfour", "sparkthree-ring"]


# --- rank mapping and NCCL ----------------------------------------------------

def test_rank_mapping_one_two_four_and_three_refused():
    cfg = catalog()
    assert ring.ranked_hosts(cfg, 1) == ["sparkone"]
    assert ring.ranked_hosts(cfg, 2) == ["sparkone", "sparktwo"]
    assert ring.ranked_hosts(cfg, 4) == ORDER
    with pytest.raises(ControllerError, match="nnodes = 3"):
        ring.ranked_hosts(cfg, 3)
    with pytest.raises(ControllerError, match="needs \\[cluster.ring\\]"):
        ring.ranked_hosts(catalog(with_ring=False), 4)


def test_nccl_overrides_force_ring_and_cumem_only_for_four_ranks():
    cfg = catalog()
    assert ring.nccl_overrides(cfg, 2) == []
    cfg["cluster"]["ring"]["nccl"]["NCCL_ALGO"] = "Tree"
    assert ring.nccl_overrides(cfg, 4) == [("NCCL_CUMEM_ENABLE", "1"), ("NCCL_ALGO", "Ring")]


def test_env_pairs_variant_b_for_pair_and_ring_env_for_four():
    cfg = catalog()
    pair = dict(cli.env_pairs(cfg, cfg["models"]["pair"]))
    for key, value in VARIANT_B.items():
        assert pair[key] == value
    assert "NCCL_ALGO" not in pair
    four = ring.apply_nnodes(cfg, "pair", 4)
    pairs = cli.env_pairs(four, four["models"]["pair"])
    env = dict(pairs)
    assert env["NCCL_CUMEM_ENABLE"] == "1" and env["NCCL_ALGO"] == "Ring"
    assert [k for k, _ in pairs].count("NCCL_CUMEM_ENABLE") == 1
    assert pairs[-1] == ("NCCL_ALGO", "Ring")
    assert env["NCCL_IB_HCA"] == VARIANT_B["NCCL_IB_HCA"]


# --- placement and launch config ---------------------------------------------

def test_placement_ring_and_errors():
    cfg = catalog()
    four = ring.apply_nnodes(cfg, "pair", 4)
    assert placement(four, four["models"]["pair"], None) == ("ring", ORDER)
    assert placement(four, four["models"]["pair"], "ring") == ("ring", ORDER)
    with pytest.raises(ControllerError, match="use --node ring"):
        placement(four, four["models"]["pair"], "both")
    with pytest.raises(ControllerError, match="--node ring launches all four"):
        placement(cfg, cfg["models"]["pair"], "ring")
    assert placement(cfg, cfg["models"]["pair"], None) == ("both", ["sparkone", "sparktwo"])
    assert placement(cfg, None, "ring") == ("ring", ORDER)
    three = copy.deepcopy(cfg); three["models"]["pair"]["nnodes"] = 3
    with pytest.raises(ControllerError, match="nnodes = 3"):
        placement(three, three["models"]["pair"], None)


def test_launch_config_ring_records_hosts_lan_and_master():
    cfg = catalog()
    four = ring.apply_nnodes(cfg, "pair", 4)
    scoped = launch_config(four, "pair", "ring")
    assert scoped["_spark_serve_ring"] == {"hosts": ORDER, "lan": [LAN[h] for h in ORDER],
                                           "master_addr": "192.168.86.57"}
    assert scoped["_spark_serve_placement"]["hosts"] == ORDER
    assert scoped["cluster"]["master_addr"] == "192.168.86.57" and scoped["cluster"]["nnodes"] == 4
    assert scoped["models"]["pair"]["master_addr"] == "192.168.86.57"
    pair = launch_config(cfg, "pair", "both")
    assert pair["cluster"]["master_addr"] == "192.168.100.10" and "_spark_serve_ring" not in pair
    assert cfg == catalog()


def test_launch_config_refuses_missing_lan():
    cfg = catalog(); del cfg["cluster"]["ring"]["lan"]["sparkfour"]
    four = ring.apply_nnodes(cfg, "pair", 4)
    with pytest.raises(ControllerError, match="no LAN address for sparkfour"):
        launch_config(four, "pair", "ring")


def test_apply_nnodes_scales_tp_and_env_without_touching_catalog():
    cfg = catalog()
    four = ring.apply_nnodes(cfg, "pair", 4)
    model = four["models"]["pair"]
    assert model["nnodes"] == 4 and model["vllm"]["args"] == ["--tensor-parallel-size", "4"]
    assert model["env"]["NNODES"] == "4"
    assert cfg["models"]["pair"]["env"]["NNODES"] == "2"
    with pytest.raises(ControllerError, match="single-Spark"):
        ring.apply_nnodes(cfg, "solo", 4)
    with pytest.raises(ControllerError, match="pipeline-parallel"):
        ring.apply_nnodes(cfg, "piped", 4)
    with pytest.raises(ControllerError, match="nnodes = 3"):
        ring.apply_nnodes(cfg, "pair", 3)


# --- CLI ------------------------------------------------------------------------

def test_parser_accepts_nnodes_and_ring_and_ring_logs():
    parser = cli.build_parser(("sparkthree",), ("sparkfour",))
    args = parser.parse_args(["up", "pair", "--nnodes", "4", "--print-cmd"])
    assert args.nnodes == 4
    assert parser.parse_args(["up", "pair", "--node", "ring"]).node == "ring"
    assert parser.parse_args(["stop", "--node", "ring"]).node == "ring"
    assert parser.parse_args(["logs", "sparkfour"]).which == "sparkfour"
    with pytest.raises(SystemExit):
        parser.parse_args(["up", "pair", "--nnodes", "3"])


def _print_cmd(capsys, cfg, **kwargs):
    cli.cmd_up(cfg, "pair", no_hermes=True, no_wait=True, json_mode=False, print_cmd=True, **kwargs)
    return capsys.readouterr().out


def test_cli_print_cmd_two_node_is_variant_b(capsys):
    out = _print_cmd(capsys, catalog())
    assert out.count("=====") == 4
    assert "host=sparkone" in out and "host=sparktwo" in out and "sparkfour" not in out
    assert "--nnodes 2" in out and "--master-addr 192.168.100.10" in out
    assert "NCCL_IB_SUBNET_AWARE_ROUTING=1" in out and "NCCL_ALGO" not in out
    assert "VLLM_HOST_IP=192.168.100.10" in out and "VLLM_HOST_IP=192.168.100.11" in out


@pytest.mark.parametrize("kwargs", [{"nnodes": 4}, {"node": "ring"}])
def test_cli_print_cmd_four_node_ring(capsys, kwargs):
    out = _print_cmd(capsys, catalog(), **kwargs)
    headers = [line for line in out.splitlines() if line.startswith("=====")]
    assert [h.split("host=")[1].split()[0] for h in headers] == ORDER
    for rank, host in enumerate(ORDER):
        assert f"--node-rank {rank}" in out
        assert f"VLLM_HOST_IP={LAN[host]}" in out
    assert out.count("--nnodes 4") == 4 and out.count("--master-addr 192.168.86.57") == 4
    assert out.count("NCCL_ALGO=Ring") == 4 and out.count("NCCL_CUMEM_ENABLE=1") == 4
    assert "NCCL_CUMEM_ENABLE=0" not in out and "--tensor-parallel-size 4" in out
    assert out.count("--headless") == 3


def test_cli_ring_refuses_three_and_mismatch(capsys):
    with pytest.raises(SystemExit):
        _print_cmd(capsys, catalog(), node="ring", nnodes=2)


def test_endpoint_config_for_ring_member():
    scoped = cli.endpoint_config(catalog(), "sparkfour")
    assert scoped["cluster"]["head"] == "sparkfour"
    assert scoped["cluster"]["lan_url"] == "http://192.168.86.104:8000"


# --- controller -------------------------------------------------------------------

def ring_controller_config():
    cfg = controller_config()
    cfg["cluster"]["ring"] = {"order": ["head", "ringb", "ringc", "worker"], "master_addr": "192.0.2.10",
                              "lan": {"head": "192.0.2.10", "ringb": "192.0.2.11",
                                      "ringc": "192.0.2.12", "worker": "192.0.2.13"}}
    cfg["models"]["wide"] = {"image": "wide", "served_name": "wide", "hf_id": "wide", "nnodes": 4}
    return cfg


class RingController(FakeController):
    def __init__(self, directory):
        super().__init__(directory, ring_controller_config())
        for host in ("ringb", "ringc"):
            self.containers[host] = []
            self.compute[host] = []
            self.listeners[host] = []


@pytest.fixture
def rc(tmp_path):
    return RingController(tmp_path)


def test_controller_ring_members_are_not_yue(rc):
    assert rc.ring_extra == ["ringb", "ringc"]
    assert [w["host"] for w in rc.profile["workers"]] == ["head", "worker"]
    states = rc.node_states()
    assert set(states) == {"head", "worker", "ringb", "ringc"}
    assert states["ringb"]["mode"] == "none" and states["ringb"]["error"] is None


def test_ring_stop_preserves_rank_order_and_skips_yue_on_members(rc):
    rc.switch("none", hosts=["worker", "ringc", "head", "ringb"])
    audited = {host for name, host, *_ in rc.calls if name == "audit"}
    assert audited == {"head", "worker", "ringb", "ringc"}
    yue_calls = {host for name, host, *_ in rc.calls if name in ("drain", "status", "admit")}
    assert yue_calls <= {"head", "worker"}
    nodes = json.loads((rc.directory / "controller.json").read_text())["nodes"]
    assert all(nodes[h]["mode"] == "none" for h in ("head", "worker", "ringb", "ringc"))
    assert "unrecorded" not in nodes["ringb"]


def _wide_receipt(rc, hosts):
    def start(generation):
        containers = []
        for rank, host in enumerate(hosts):
            cid = (host + generation).encode().hex()[:64].ljust(64, "0")
            rc.containers[host].append({"id": cid, "name": "vllm_cluster", "running": True, "gpu": True,
                                        "labels": {"ai.spark-serve.hosts": json.dumps(hosts),
                                                   "ai.spark-serve.allocation": generation}})
            containers.append({"host": host, "id": cid, "rank": rank})
        return {"containers": containers, "served": "wide"}
    return start


def test_four_node_start_records_ring_allocation_and_blocks_pair_scope(rc):
    order = ["head", "ringb", "ringc", "worker"]
    rc.switch("wide", _wide_receipt(rc, order), hosts=["ringc", "worker", "ringb", "head"])
    nodes = json.loads((rc.directory / "controller.json").read_text())["nodes"]
    assert all(nodes[h]["allocation_hosts"] == order and nodes[h]["model"] == "wide" for h in order)
    with pytest.raises(ControllerError, match="use --node ring"):
        rc.switch("none", hosts=["head", "worker"])
    with pytest.raises(ControllerError, match="use --node ring"):
        rc.switch("none", hosts=["ringb"])
    rc.switch("none", hosts=order)


def test_four_node_model_requires_ring_selection(rc):
    with pytest.raises(ControllerError, match="use --node ring"):
        rc.switch("wide", lambda g: None, hosts=["head", "worker"])


def test_pair_scope_inspects_every_selected_host_for_ring_labels(rc):
    # Lost state: an unrecorded ring rank on worker must block a pair-only change.
    rc.containers["worker"].append({"id": "x" * 64, "name": "vllm_cluster", "running": True, "gpu": True,
                                    "labels": {"ai.spark-serve.hosts": json.dumps(["head", "ringb", "ringc", "worker"])},
                                    "command": ["vllm", "--nnodes", "4", "--headless"]})
    with pytest.raises(ControllerError, match="ring"):
        rc.switch("none", hosts=["head", "worker"])
    assert ("audit", "head") in rc.calls and ("audit", "worker") in rc.calls


def test_saved_state_without_ring_member_does_not_error(rc):
    atomic_json(rc.directory / "controller.json", {"version": 1, "mode": "none", "phase": "stopped", "nodes": {
        h: {"mode": "none", "model": None, "phase": "stopped", "generation": None, "error": None,
            "allocation_hosts": [], "allocation_id": None} for h in ("head", "worker")}})
    rc.state = json.loads((rc.directory / "controller.json").read_text())
    states = rc.node_states()
    assert states["ringc"]["phase"] == "stopped" and states["ringc"]["unrecorded"] is True
    status = rc.status()
    assert status["total_workers"] == 2 and len(status["yue_workers"]) == 2
    assert {n["host"] for n in status["nodes"]} == {"head", "worker", "ringb", "ringc"}


def test_yue_still_requires_exactly_the_pair(rc):
    with pytest.raises(ControllerError, match="requires both nodes"):
        rc.switch("yue", hosts=["head", "ringb", "ringc", "worker"])


# --- monitor ------------------------------------------------------------------------

class FakeHost:
    def __init__(self, cfg, node, interval):
        self.node = node

    def start(self):
        pass

    def stop(self):
        pass


def test_monitor_samples_all_four_sparks_once():
    cfg = catalog()
    monitor = Monitor(cfg, lambda: {}, host_factory=FakeHost)
    assert [h.node for h in monitor.hosts] == ["head", "worker", "sparkfour", "sparkthree"]
    assert ring_card_nodes(cfg) == ["sparkfour"]
    assert ring_card_nodes(catalog(with_ring=False)) == []


def test_ring_member_collector_ssh_target():
    cfg = catalog()
    collector = HostCollector(cfg, "sparkfour", 2.0)
    assert collector.host == "sparkfour"
    assert collector.command[0] == "ssh" and "sparkfour" in collector.command


def test_bad_ring_table_keeps_pair_telemetry():
    cfg = catalog(); cfg["cluster"]["ring"]["order"] = ["x"]
    assert ring_card_nodes(cfg) == []


def test_shipped_mia_ring_cards_run_in_cable_order():
    """The four MiaAI-Lab ring cards (2026-12-13) map ranks exactly as vLLM 4-rank launches do."""
    import tomllib
    import spark_serve_mia_ring as mia
    with (ROOT / "models.toml").open("rb") as f:
        cfg = tomllib.load(f)
    found = mia.cards(cfg)
    assert set(found) == {"glm53-flash-ring", "dsv41-1017-ring", "dsv41-1214-ring", "ergo-ring", "glm53-full-ring"}
    for mid, model in found.items():
        assert ring.model_nnodes(cfg, model) == ring.RING_SIZE
        plan = mia.spec(cfg, mid, model)
        assert plan["hosts"] == ring.ranked_hosts(cfg, ring.RING_SIZE) == ORDER
        assert plan["workers"] == [f"spider@{LAN[h]}" for h in ORDER[1:]]
