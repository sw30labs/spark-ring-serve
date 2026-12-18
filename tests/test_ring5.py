"""Tests for the 5-Node Hybrid Ring catalog and CLI subcommand."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import spark_serve_ring5 as ring5

ROOT = Path(__file__).resolve().parent.parent


def test_pool_summary_matches_hardware():
    payload = ring5.ring5_payload()
    pool = payload["pool"]
    assert pool["total_memory_gb"] == 1024
    assert pool["gpu_usable_gb"] == 976
    assert len(pool["nodes"]) == 5
    assert pool["spark_ring_url"].endswith(":8790")
    assert pool["reserved_port"] == 8792


def test_cards_honor_standing_ui_and_honesty_rules():
    cards = ring5.ring5_payload()["cards"]
    ids = [c["id"] for c in cards]
    assert ids == [
        "qwen38-flash-next-mcdma",
        "qwen4-35b-a3b-ring",
        "deepseek-v41-flash-1214-ring",
        "amazon-ergo-1t-ring",
    ]
    for card in cards:
        assert card["start_label"] == "Start"
        assert card["stop_label"] == "Stop"
        assert "both spark" not in card["start_label"].lower()
        assert card["hermes_label"] == "Use in Hermes"
        assert card["orca_label"] == "Use in Orca"
        assert "tok_per_joule_label" in card
        assert card["source"]
        if not card["tok_s_measured"]:
            assert card["tok_s"] is None


def test_cli_ring5_json():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "spark-ring-serve"), "ring5", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["pool"]["total_memory_gb"] == 1024
    assert len(data["cards"]) == 4
