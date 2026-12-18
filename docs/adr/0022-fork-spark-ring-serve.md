# ADR 0022: Fork spark-serve into spark-ring-serve for the 5-Node Hybrid Ring

- **Date:** 2026-12-17
- **Status:** Accepted

## Context

spark-serve controls the 4-Spark DGX ring, AMD Strix Halo pair, Mac-Studio Splash servers, and Mac-mini Splash server. With the Mac Studio M3 Ultra (dual-port ConnectX-5 in a Helios 5S TB5 enclosure running a locally patched MCDMA 0.1.18 kext) now closed into a 5-node RoCE v2 ring alongside the four DGX Sparks (1,024 GB total / 976 GB GPU-usable), we need a workspace for 5-node hybrid ring pages, disaggregated MCDMA cards, and candidate model research without contaminating the working spark-serve checkout.

## Decision

1. Fork ~/REPOS/spark-serve cleanly into ~/REPOS/spark-ring-serve (preserving full git history and starting from the live fix/dgx-4-sparks working state including Orca handoff and tok/J), published at sw30labs/spark-ring-serve.
2. Isolate all runtime identifiers and paths so spark-ring-serve never collides with spark-serve:
   - App bundle: gui/SparkRingServeApp.app (CFBundleIdentifier: local.sparkringserve.app, executable SparkRingServeApp, window title spark-ring-serve).
   - CLI entry point: ./spark-ring-serve (symlink to ./spark-serve, keeping ./spark-serve intact for existing test compatibility).
   - Controller state directory: ~/.local/state/spark-ring-serve (override via SPARK_RING_SERVE_STATE_DIR or SPARK_SERVE_STATE_DIR).
   - Mac-mini log directory: ~/Library/Logs/spark-ring-serve-macmini.
   - Reserved local port (if a web bridge is added later): :8792 (avoiding :8000 oMLX, :8110 Cloudroom, :8788, and :8790 spark-ring).
3. Add a dedicated 5-Node Ring tab (gui/Ring5View.swift) backed by spark_serve_ring5.py and ./spark-ring-serve ring5 --json, linking to spark-ring at http://192.168.86.36:8790 and presenting sourced cards for Qwen3.8-Flash-Next (disaggregated MCDMA), Qwen4-35B-A3B, DeepSeek-V4.1-Flash-1214, and Amazon Ergo while honoring every standing spark-serve UI rule (plain Start/Stop, Use in Hermes + Use in Orca, tok/s + tok/J, no invented metrics).

## Trade-offs

- Keeping two repos means upstream spark-serve fixes are not auto-pulled into spark-ring-serve; preserving git history makes cherry-picking or merging straightforward.
- Leaving ~/REPOS/spark-serve completely untouched guarantees zero regressions on the daily-driver cluster controller.

## Evidence

- spark_serve_ring5.py, gui/Ring5View.swift, tests/test_ring5.py, gui/Makefile, gui/Info.plist.
