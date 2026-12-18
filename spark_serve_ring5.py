"""5-Node Hybrid RoCE v2 Ring catalog and metadata for spark-ring-serve.

Defines the 5-node pool (4 x NVIDIA DGX Spark + Mac Studio M3 Ultra over
MCDMA RoCE v2) and the sourced model cards shown in the 5-Node Ring tab and
spark-ring-serve ring5 --json.

Standing rules honored:
- Every performance or footprint figure is sourced; unmeasured values are
  explicitly marked None / "unmeasured" (never invented).
- Action labels use plain "Start" / "Stop" (never "start on both spark").
- Cards expose "Use in Hermes" and "Use in Orca" handoff metadata.
"""
from __future__ import annotations

import json
import os
from typing import Any

SPARK_RING_URL = os.environ.get("SPARK_RING_URL", "http://192.168.86.36:8790")
RESERVED_PORT = 8792

POOL_SUMMARY: dict[str, Any] = {
    "name": "5-Node Hybrid RoCE v2 Ring",
    "total_memory_gb": 1024,
    "gpu_usable_gb": 976,
    "nodes": [
        {"name": "sparkone", "role": "DGX Spark", "memory_gb": 128, "fabric": "200G ConnectX-7"},
        {"name": "sparktwo", "role": "DGX Spark", "memory_gb": 128, "fabric": "200G CX-7 / 40G -> Studio mcrdma1"},
        {"name": "sparkthree", "role": "DGX Spark", "memory_gb": 128, "fabric": "200G CX-7 / 40G -> Studio mcrdma0"},
        {"name": "sparkfour", "role": "DGX Spark", "memory_gb": 128, "fabric": "200G ConnectX-7"},
        {"name": "mac-studio", "role": "Mac Studio M3 Ultra", "memory_gb": 512, "gpu_usable_gb": 464, "fabric": "2x 40G ConnectX-5 (MCDMA 0.1.18)"},
    ],
    "spark_ring_url": SPARK_RING_URL,
    "reserved_port": RESERVED_PORT,
}

RING5_CARDS: list[dict[str, Any]] = [
    {
        "id": "qwen38-flash-next-mcdma",
        "name": "Qwen3.8-Flash-Next (Disaggregated)",
        "status": "Hardware-Validated",
        "status_tone": "green",
        "architecture": "qwen4_exp · Hybrid GDN + QSA + PLE + MTP",
        "transport": "Spark vLLM MCDMAKVConnector (kv_producer) -> mcdma-rpcd (40G CX-5) -> Studio oMLX",
        "footprint": "Fits Spark prefill + Studio decode (requires jundot/omlx#3869 feat/remote-prefill-hybrid)",
        "context": "262k–1M ctx",
        "tok_s": "35.0–41.1 tok/s decode (oQ8e-mtp) · 2,250–2,451 tok/s prefill · 8.2–12.8 Gb/s RDMA",
        "tok_s_measured": True,
        "tok_per_joule": None,
        "tok_per_joule_label": "unmeasured",
        "launchable": False,
        "start_label": "Start",
        "stop_label": "Stop",
        "start_help": "Launch via mcdma-rpcd + Spark vLLM MCDMAKVConnector + Studio oMLX remote-prefill branch (see spark-ring Workloads tab).",
        "hermes_label": "Use in Hermes",
        "orca_label": "Use in Orca",
        "handoff_ready": False,
        "handoff_help": "Start the disaggregated Studio oMLX endpoint first, then hand it to Hermes or Orca.",
        "source": "~/REPOS/MCDMA/results/disagg-2026-12-17/qwen38-flash-next-80b-disagg.json; docs/disaggregated-qwen38-flash-next.md",
        "notes": "Live 80B verified Dec 17, 2026 (sparkthree NVFP4 -> Studio oQ8e-mtp, 40G RoCE v2): 5/5 PASS (4K–32K ctx, 1.13 GB KV/GDN/QSA in 0.82s at 32K, 1.86–2.17x faster TTFT vs Studio-only). Refuses SWA and fp8 KV caches.",
    },
    {
        "id": "qwen4-35b-a3b-ring",
        "name": "Qwen4-35B-A3B (Hybrid Ring Candidate)",
        "status": "Cleanest Ring Match",
        "status_tone": "blue",
        "architecture": "qwen4_moe · 35B + 20.5B PLE + MTP (~3–3.8B active)",
        "transport": "Single Spark vLLM prefill -> mcdma-rpcd -> Studio oMLX (pending qwen4_moe connector whitelist)",
        "footprint": "60.2 GB FP8 / 113.6 GB BF16 (fits 1 Spark + Mac Studio)",
        "context": "1M ctx",
        "tok_s": None,
        "tok_s_measured": False,
        "tok_per_joule": None,
        "tok_per_joule_label": "unmeasured",
        "launchable": False,
        "start_label": "Start",
        "stop_label": "Stop",
        "start_help": "Awaiting MCDMAKVConnector qwen4_moe support (bf16 KV). Qwen4-Flash is unreleased as of Dec 17, 2026.",
        "hermes_label": "Use in Hermes",
        "orca_label": "Use in Orca",
        "handoff_ready": False,
        "handoff_help": "Use the Mac-Studio tab for standalone Qwen4-35B-A3B until qwen4_moe ring handoff lands.",
        "source": "Qwen/Qwen4-35B-A3B (Dec 4, 2026, Apache-2.0); HF Qwen4 tracker (Dec 17, 2026)",
        "notes": "Same 10x(3 GDN + 1 QSA) + PLE + MTP structure as Qwen3.8-Flash-Next. Qwen4-Flash should drop into the same path on release.",
    },
    {
        "id": "deepseek-v41-flash-1214-ring",
        "name": "DeepSeek-V4.1-Flash-1214",
        "status": "Needs CSA2/SWA Extension",
        "status_tone": "orange",
        "architecture": "deepseek_v41 · 763B total (552B + 196B Engram + 14B MTP) · 8B/16B active",
        "transport": "Studio oMLX standalone today; MCDMA KV handoff blocked by CSA2 + sliding_window: 128",
        "footprint": "204.1 GiB resident (oQ2.5h-ngram-mtp) or oQ4e-ngram-mtp w/ SSD Engram offload",
        "context": "1M ctx",
        "tok_s": None,
        "tok_s_measured": False,
        "tok_per_joule": None,
        "tok_per_joule_label": "unmeasured",
        "launchable": False,
        "start_label": "Start",
        "stop_label": "Stop",
        "start_help": "MCDMAKVConnector refuses sliding-window attention and fp8/fp4 KV (docs/kv-handoff.md:43-44). Run standalone on Studio oMLX or closed 4-Spark ring.",
        "hermes_label": "Use in Hermes",
        "orca_label": "Use in Orca",
        "handoff_ready": False,
        "handoff_help": "Not running on the 5-node ring yet; launch standalone in oMLX or on the closed 4-Spark ring.",
        "source": "deepseek-ai/DeepSeek-V4.1-Flash-1214 (Dec 14, 2026, MIT); Jundot/DeepSeek-V4.1-Flash-1214-oQ2.5h-ngram-mtp",
        "notes": "Fits memory on both sides, but cross-layer encoder->decoder CSA2 + SWA (128) needs custom connector + oMLX work.",
    },
    {
        "id": "amazon-ergo-1t-ring",
        "name": "Amazon Ergo (1.1T / 55B active)",
        "status": "Single-Studio 3-bit / Future Hybrid PP",
        "status_tone": "purple",
        "architecture": "1.1T MoE (256 experts, top-8 + 1 shared) + 3.2B Ergo-dspark",
        "footprint": "626 GB official MXFP4 (no Metal+CUDA TP/EP yet); 3-bit ~440.7 GiB (~451 GiB w/ DSpark) on 512 GB Studio",
        "transport": "Standalone 3-bit mlx-vlm on Studio (requires stopping :8000 oMLX); future CUDA->Mac PP via jundot/omlx#3869",
        "context": "1M ctx",
        "tok_s": None,
        "tok_s_measured": False,
        "tok_s_reference": "M3 Ultra unmeasured (ref: ~16.7 tok/s solo / 23–25 tok/s w/ DSpark on M5 Ultra, BioTeam)",
        "tok_per_joule": None,
        "tok_per_joule_label": "unmeasured",
        "launchable": False,
        "start_label": "Start",
        "stop_label": "Stop",
        "start_help": "626 GB MXFP4 cannot span Metal + CUDA out of the box; 3-bit single-Studio requires stopping live oMLX (:8000).",
        "hermes_label": "Use in Hermes",
        "orca_label": "Use in Orca",
        "handoff_ready": False,
        "handoff_help": "Not launched automatically to protect live oMLX (:8000).",
        "source": "Amazon-FMR/Ergo (Dec 1, 2026); BioTeam mlx-vlm + DSpark; jundot/omlx#3869",
        "notes": "No cross-vendor Metal+CUDA tensor/expert parallelism yet. Pipeline handoff over mcdma-rpcd is the future path for 626 GB MXFP4.",
    },
]


def ring5_payload() -> dict[str, Any]:
    """Return the full 5-node hybrid ring payload for CLI (ring5 --json) and GUI."""
    return {"pool": POOL_SUMMARY, "cards": RING5_CARDS}


def main_ring5(json_mode: bool = False) -> int:
    payload = ring5_payload()
    if json_mode:
        print(json.dumps(payload, indent=2))
        return 0
    pool = payload["pool"]
    print(f"{pool['name']}  ({pool['total_memory_gb']} GB total / {pool['gpu_usable_gb']} GB GPU-usable)")
    print(f"spark-ring dashboard: {pool['spark_ring_url']}")
    print()
    for card in payload["cards"]:
        tps = card["tok_s"] or card.get("tok_s_reference") or "unmeasured"
        tpj = card["tok_per_joule_label"]
        print(f"- {card['name']} [{card['status']}]")
        print(f"  arch:      {card['architecture']}")
        print(f"  footprint: {card['footprint']}")
        print(f"  tok/s:     {tps}   |   tok/J: {tpj}")
        print(f"  source:    {card['source']}")
    return 0
