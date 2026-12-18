"""4-Spark switchless ring: rank order, NCCL overrides, and ring-member nodes.

NVIDIA's 4-node switchless layout cables port 0 of each Spark to port 1 of the
next, so only ring neighbours share a link. NCCL Tree and any rank order that
is not the cable order would need a diagonal that does not exist (measured
2026-12-13: Tree and diagonal orders fail; Ring at 23.9 GB/s busbw).

Everything here is inert unless models.toml has a [cluster.ring] table, so a
pair-only catalog behaves exactly as before.
"""
from __future__ import annotations

import copy

from spark_serve_controller import ControllerError

RING_SIZE = 4


def ring(cfg: dict) -> dict | None:
    """Validated [cluster.ring], or None when the catalog has no ring."""
    raw = (cfg.get("cluster") or {}).get("ring")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ControllerError("[cluster.ring] must be a table")
    cluster = cfg["cluster"]
    order = raw.get("order")
    if (not isinstance(order, list) or len(order) != RING_SIZE
            or any(not isinstance(h, str) or not h for h in order) or len(set(order)) != RING_SIZE):
        raise ControllerError(f"cluster.ring.order must list {RING_SIZE} distinct SSH hosts in cable order")
    if order[0] != cluster["head"]:
        raise ControllerError("cluster.ring.order must start with cluster.head (rank 0)")
    if cluster["worker"] not in (order[1], order[-1]):
        # The 2-node pair must itself be one ring cable, or nnodes=2 has no link.
        raise ControllerError("cluster.worker must be a ring neighbour of cluster.head")
    master = raw.get("master_addr")
    if not isinstance(master, str) or not master:
        raise ControllerError("cluster.ring.master_addr must be an address every ring member reaches")
    lan = raw.get("lan") or {}
    if not isinstance(lan, dict):
        raise ControllerError("cluster.ring.lan must map SSH hosts to LAN addresses")
    nccl = raw.get("nccl") or {}
    if not isinstance(nccl, dict):
        raise ControllerError("cluster.ring.nccl must be a table")
    return {"order": [str(h) for h in order], "master_addr": master,
            "lan": {str(k): str(v) for k, v in lan.items()}, "nccl": {str(k): str(v) for k, v in nccl.items()}}


def model_nnodes(cfg: dict, model: dict | None) -> int:
    return int((model or {}).get("nnodes") or cfg["cluster"].get("nnodes") or 2)


def ranked_hosts(cfg: dict, nnodes: int) -> list[str]:
    """SSH hosts by rank: 1 -> head, 2 -> head+worker (one cable), 4 -> cable order."""
    cluster = cfg["cluster"]
    if nnodes == 1:
        return [str(cluster["head"])]
    if nnodes == 2:
        return [str(cluster["head"]), str(cluster["worker"])]
    if nnodes == 3:
        raise ControllerError("nnodes = 3 is not supported on the 4-Spark ring: three ranks in cable order "
                              "need a diagonal link that is not cabled; use 2 or 4")
    if nnodes == RING_SIZE:
        spec = ring(cfg)
        if spec is None:
            raise ControllerError("nnodes = 4 needs [cluster.ring] in models.toml")
        return list(spec["order"])
    raise ControllerError("Spark Serve supports recipes using one, two, or four nodes")


def nccl_overrides(cfg: dict, nnodes: int) -> list[tuple[str, str]]:
    """Pairs appended after cluster.nccl and model env (last wins).

    With three or more ranks NCCL_ALGO=Ring is forced: NCCL picks Tree for small
    messages by default, and Tree needs links the ring does not have.
    """
    if nnodes < 3:
        return []
    spec = ring(cfg) or {"nccl": {}}
    pairs = [(k, v) for k, v in spec["nccl"].items() if k != "NCCL_ALGO"]
    return [*pairs, ("NCCL_ALGO", "Ring")]


def extra_nodes(cfg: dict) -> list[dict]:
    """Ring members beyond head/worker, in rank order. 'card' is False when the
    host already has its own standalone card (sparkthree Basalt)."""
    spec = ring(cfg)
    if spec is None:
        return []
    cluster = cfg["cluster"]
    standalone = {str(n): t for n, t in (cfg.get("standalone_nodes") or {}).items() if isinstance(t, dict)}
    # A standalone table names its Spark by alias, host, or user@LAN address.
    standalone_hosts = {str(v).rpartition("@")[2] for t in standalone.values()
                        for v in (t.get("host"), t.get("ssh")) if v}
    result = []
    for rank, host in enumerate(spec["order"]):
        if host in (cluster["head"], cluster["worker"]):
            continue
        shared = (host in standalone or host in standalone_hosts
                  or (spec["lan"].get(host) or "") in standalone_hosts)
        result.append({"node": host + "-ring" if host in standalone else host, "host": host, "rank": rank,
                       "lan": spec["lan"].get(host), "card": not shared})
    return result


def extra_hosts(cfg: dict) -> list[str]:
    return [item["host"] for item in extra_nodes(cfg)]


def extra_node(cfg: dict, node: str) -> dict | None:
    try:
        return next((item for item in extra_nodes(cfg) if item["node"] == node), None)
    except ControllerError:
        return None


def node_names(cfg: dict) -> list[str]:
    try:
        return [item["node"] for item in extra_nodes(cfg)]
    except ControllerError:
        return []


def apply_nnodes(cfg: dict, mid: str, nnodes: int) -> dict:
    """Launch-time --nnodes override on a copy; the catalog file is not changed.

    Every Spark has one GPU, so a pure tensor-parallel card scales TP with the
    rank count. A card that sets pipeline parallelism must declare its own layout.
    """
    if nnodes not in (2, RING_SIZE):
        ranked_hosts(cfg, nnodes)
        raise ControllerError("--nnodes accepts 2 or 4")
    result = copy.deepcopy(cfg)
    model = result["models"][mid]
    current = model_nnodes(cfg, model)
    if current == 1:
        raise ControllerError(f"{mid}: single-Spark recipe; --nnodes does not apply")
    if nnodes == current:
        return result
    block = model.setdefault("vllm", {})
    args = [str(a) for a in (block.get("args") or [])]
    if any(a.startswith("--pipeline-parallel-size") or a == "-pp" for a in args) or model.get("pipeline_parallel"):
        raise ControllerError(f"{mid}: pipeline-parallel recipe; declare nnodes in its card instead of --nnodes")
    for flag in ("--tensor-parallel-size", "-tp"):
        if flag in args:
            i = args.index(flag)
            if int(args[i + 1]) != current:
                raise ControllerError(f"{mid}: tensor_parallel {args[i + 1]} != nnodes {current}; "
                                      "declare the 4-node layout in its card")
            args[i + 1] = str(nnodes)
    block["args"] = args
    if model.get("tensor_parallel") is not None or ("--tensor-parallel-size" not in args and "-tp" not in args):
        model["tensor_parallel"] = nnodes
    env = model.get("env")
    if isinstance(env, dict) and str(env.get("NNODES", "")) == str(current):
        # Some entry scripts read the rank count from the card env as well.
        env["NNODES"] = str(nnodes)
    model["nnodes"] = nnodes
    return result
