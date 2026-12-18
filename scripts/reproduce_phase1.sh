#!/usr/bin/env bash
# End-to-end deterministic reproduction script for LightSim Phase 1 experiments.
# Usage:
#   cd /Users/nhatleminh/thesis/LightSim
#   conda activate lightsim
#   bash scripts/reproduce_phase1.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT"

echo "=== [1/7] Offline unit, audit, mixed-traffic, OSM & SUMO adapter tests ==="
pytest -o addopts="" -q -k "not from_osm_point and not from_osm_compiles"

echo "=== [2/7] Batch 2: Audit comparison (v0.2.0 vs v0.2.1 vs SUMO) ==="
python scripts/run_phase1_audit_comparison.py

echo "=== [3/7] Batch 3: Computer Engineering system profiling ==="
python scripts/run_phase1_ce_profiling.py

echo "=== [4/7] Batch 4: SUMO 1.28.0 5-seed cross-validation ==="
python scripts/run_phase1_sumo_validation.py

echo "=== [5/7] Batch 5: Minimalist 1D PCE mixed-traffic diagnostics ==="
python scripts/run_phase1_mixed_minimal.py

echo "=== [6/7] Batch 6: Offline OSM Graph ETL demo ==="
python scripts/prepare_osm_demo.py

echo "=== [7/7] Batch 7: RESCO Cologne benchmark (cached SUMO) & vector PDF export ==="
python scripts/run_phase1_cologne_benchmark.py
python scripts/generate_phase1_figures.py

echo "=== Phase 1 reproduction completed cleanly ==="
