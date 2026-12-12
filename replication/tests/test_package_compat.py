"""Tests for replication/package_compat.py: zero ablation blocks and figure labels for C7 to C12.

The original package is imported unchanged; nothing under src/ is edited."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import yaml

REPLICATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPLICATION))
import package_compat as pc  # noqa: E402

pc.ensure_importable()

from landauergap import reporting  # noqa: E402

ORIGINAL_LABELS = {"C1": "SGD", "C2": "Momentum 0.5", "C3": "Momentum 0.9", "C4": "Momentum 0.99", "C5": "Adam",
                   "C6": "Reversible"}


def small_cfg(blocks: int = 1) -> dict:
    base = yaml.safe_load((pc.EXPERIMENT_ROOT / "config.small.yaml").read_text(encoding="utf-8"))
    cfg = pc.twelve_configuration_config(base)
    cfg["blocks"] = blocks
    return cfg


def test_twelve_configurations_match_the_preregistered_table():
    ids = [c["id"] for c in pc.TWELVE_CONFIGURATIONS]
    assert ids == [f"C{i}" for i in range(1, 13)]
    base = yaml.safe_load((pc.EXPERIMENT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert pc.TWELVE_CONFIGURATIONS[:6] == base["configurations"], "C1 to C6 must equal the original six"
    by_id = {c["id"]: c for c in pc.TWELVE_CONFIGURATIONS}
    # C7 to C9 are the original ablations A1 to A3 under new IDs and the confirmatory role
    abl = {c["id"]: c for c in base["ablations"]["configurations"]}
    for new, old in (("C7", "A1"), ("C8", "A2"), ("C9", "A3")):
        a = {k: v for k, v in abl[old].items() if k not in ("id", "role")}
        assert {k: v for k, v in by_id[new].items() if k != "id"} == a
    # C10 to C12 keep the effective step lr / (1 - mu) = 0.05 of C2 to C4
    for cid in ("C2", "C3", "C4", "C10", "C11", "C12"):
        assert by_id[cid]["lr"] / (1 - by_id[cid]["mu"]) == pytest.approx(0.05)


def test_twelve_configuration_config_copies_and_sets_zero_ablation_blocks():
    base = yaml.safe_load((pc.EXPERIMENT_ROOT / "config.small.yaml").read_text(encoding="utf-8"))
    before = copy.deepcopy(base)
    cfg = pc.twelve_configuration_config(base)
    assert base == before, "the input configuration is not modified"
    assert cfg["ablations"]["blocks"] == 0 and len(cfg["configurations"]) == 12
    assert {k: v for k, v in cfg.items() if k not in ("configurations", "ablations")} == \
           {k: v for k, v in base.items() if k not in ("configurations", "ablations")}


def test_register_plot_labels_is_idempotent_and_keeps_original_entries():
    pc.register_plot_labels()
    assert pc.register_plot_labels() == []
    for cid, label in ORIGINAL_LABELS.items():
        assert reporting.LABELS[cid] == label
    assert pc.missing_plot_ids([f"C{i}" for i in range(1, 13)]) == []
    assert len(set(reporting.COLORS.values())) == len(reporting.COLORS), "every configuration has its own colour"


def test_register_plot_labels_refuses_a_conflicting_entry():
    pc.register_plot_labels()
    saved = reporting.LABELS["C7"]
    reporting.LABELS["C7"] = "something else"
    try:
        with pytest.raises(ValueError):
            pc.register_plot_labels()
    finally:
        reporting.LABELS["C7"] = saved


def test_figures_accept_twelve_configurations(tmp_path):
    from smoke_package_compat import synthetic_measured

    pc.register_plot_labels()
    t = {}
    for k, c in enumerate(pc.TWELVE_CONFIGURATIONS):
        n = 0.0 if c["id"] == "C6" else 1000.0 * (k + 1)
        t[c["id"]] = {"write_bits_per_update": 1e6, "upper_bound_bits_discarded_batch": 1e5,
                      "erasure_bits_per_update": [n, 0.9 * n, 1.1 * n], "parameters": 1000,
                      "energy_per_update_j": [None, None, None], "landauer_bound_j": n * 2.85e-21,
                      "landauer_gap_ratio": None, "persistent_state_bytes": 4000 + k,
                      "time_per_update_s": [0.001, 0.0009, 0.0011]}
    res = {"table": t, "measured": False, "hypotheses": {}, "unit_bit_j": 2.85e-21}
    assert len(reporting.figures(res, tmp_path / "proxy")) == 3
    assert len(reporting.figures(synthetic_measured(res), tmp_path / "measured")) == 7


def test_session_with_zero_ablation_blocks_runs_and_leaves_only_a_trailing_idle_row(tmp_path):
    from landauergap.backends import ProxyBackend
    from landauergap.measurement import run_session

    cfg = small_cfg(blocks=1)
    manifest = run_session(cfg, tmp_path / "s", ProxyBackend())
    assert sorted(manifest["accounting"]["costs"]) == sorted(c["id"] for c in pc.TWELVE_CONFIGURATIONS)
    found = pc.zero_ablation_findings(tmp_path / "s", cfg)
    assert found["ok"], found["problems"]
    assert found["ablation_rows"] == 1 and found["ablation_work_rows"] == 0
    assert found["ablation_accounting_files"] == 0 and found["analysis_ablations"] == {}
    assert len(list((tmp_path / "s" / "accounting").glob("*_seed*.json"))) == 12
