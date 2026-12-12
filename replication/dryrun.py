"""Dry run of the replication analysis on simulated sessions, plus a check against the original session's data.

Each scenario writes one to three simulated attempt folders (``simulate.py``) under a temporary folder in
``replication/_smoke/``, runs ``analyze_replication.analyze_attempts`` on them with the replication configuration
(twelve configurations, 100 blocks, 10,000 bootstrap resamples), and compares the selected attempt and the five
labels with the expected values fixed below. The original-data check runs the same analysis, read-only, on the
original session folder with the original configuration (C1 to C6, five blocks) and compares it with the original
published numbers. The temporary folder is deleted afterwards. The report has no timings, so a re-run gives the
same bytes.

    python replication/dryrun.py          writes replication/dryrun/dryrun_report.json; exit 1 if any check fails
"""
from __future__ import annotations

import json
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_replication as ar  # noqa: E402
import simulate as sim  # noqa: E402

SUP, REF, INC, NID, INV = ar.SUP, ar.REF, ar.INC, ar.NID, ar.INV
ALL_SUP = {"H2": SUP, "H3": SUP, "H4": SUP, "H5": SUP, "H6": SUP}

# (scenario list for attempts 1..k, expected selected attempt, expected labels)
SCENARIOS: list[tuple[list[sim.Scenario], int | None, dict[str, str], str]] = [
    ([sim.Scenario("null", "no erasure effect", {}, seed=1)], 1, ALL_SUP,
     "No energy term in N: the H2 interval lies inside (-0.2, 0.2)."),
    ([sim.Scenario("strong", "planted partial r about 0.71", {}, effect=1.0, seed=2)], 1, {**ALL_SUP, "H2": REF},
     "Energy term proportional to the residual of N, planted partial r about 0.71."),
    ([sim.Scenario("moderate", "planted partial r about 0.29", {}, effect=0.3, seed=3)], 1, {**ALL_SUP, "H2": INC},
     "Planted partial r about 0.29: neither inside the margin nor at least 0.5."),
    ([sim.Scenario("missing_energy", "one cell without energy", {}, missing_energy_cell=("C1", 17), seed=4)], 1,
     {**ALL_SUP, "H2": NID}, "Both windows of cell C1, block 17 carry no energy value; the window rows exist."),
    ([sim.Scenario("block_gate_fail", "per-block rule fails", {}, foreign_fail_blocks=30, seed=5)], 1,
     {"H2": INV, "H3": SUP, "H4": INV, "H5": INV, "H6": SUP},
     "Median foreign load of 3 cores in 30 of 100 blocks: 70% of blocks pass, below 80%. The session-wide rule passes."),
    ([sim.Scenario("reversal_fails", "C6 reversal inexact in seed 42", {}, reversal_fail_seed=42, seed=6)], 1,
     {**ALL_SUP, "H4": REF}, "C6 full reversal is not exact in seed 42."),
    ([sim.Scenario("proxy", "no measured energy", {}, proxy=True, seed=7)], 1,
     {"H2": INV, "H3": SUP, "H4": INV, "H5": INV, "H6": SUP},
     "Proxy backend, no energy values: the sensor condition fails."),
    ([sim.Scenario("retry_1", "", {}, foreign_fail_blocks=30, seed=8), sim.Scenario("retry_2", "", {}, seed=9)], 2,
     ALL_SUP, "Attempt 1 refused by the per-block rule, attempt 2 valid: attempt 2 is analysed."),
    ([sim.Scenario(f"cap_{k}", "", {}, foreign_fail_blocks=30, seed=10 + k) for k in (1, 2, 3)], 3,
     {"H2": INV, "H3": SUP, "H4": INV, "H5": INV, "H6": SUP},
     "Three attempts, all refused: no valid attempt; the last one is analysed for H3 and H6."),
]

ORIGINAL_EXPECTED = {"r": 0.450, "ci_low": -0.320, "ci_high": 0.645, "labels": ALL_SUP | {"H2": INC},
                     "between_share_ss_N": 0.927, "between_share_ss_E": 0.356, "between_share_cross_product": 0.667,
                     "configuration_means_partial_r": 0.854, "fixed_effects_partial_r": 0.235}


def r4(x: Any) -> Any:
    """Round a float to 4 decimals; booleans, integers and non-finite values pass through."""
    if isinstance(x, bool) or isinstance(x, int):
        return x
    return round(float(x), 4) if isinstance(x, (int, float)) and x == x and abs(x) != float("inf") else x


def run_scenarios(cfg: dict[str, Any], tmp: Path) -> list[dict[str, Any]]:
    out = []
    for attempts, exp_sel, exp_labels, text in SCENARIOS:
        name = attempts[-1].name.rsplit("_", 1)[0] if len(attempts) > 1 else attempts[0].name
        root = tmp / name
        for k, sc in enumerate(attempts, start=1):
            sim.write_session(root / f"attempt-{k}", cfg, sc)
        rep = ar.analyze_attempts(root, cfg, root / "analysis", package_outputs=(name == "null"))
        h2 = rep.get("analysis", {}).get("H2", {})
        obtained = dict(rep["labels"])
        checks = {h: obtained.get(h) == v for h, v in exp_labels.items()}
        sel_ok = rep["selection"]["selected"] == exp_sel
        out.append({"scenario": name, "description": text, "attempts": len(attempts),
                    "expected_selected_attempt": exp_sel, "obtained_selected_attempt": rep["selection"]["selected"],
                    "expected": exp_labels, "obtained": obtained,
                    "h2_r": r4(h2.get("r")) if h2.get("r") is not None else None,
                    "h2_ci": [r4(v) for v in h2["ci"]] if h2.get("ci") else None,
                    "attempt_validity": [{"attempt": a["attempt"], "valid": a["valid"], "reasons": a["reasons"]}
                                         for a in rep["attempts"]],
                    "result": "PASS" if all(checks.values()) and sel_ok else "FAIL"})
        print(f"{name}: {out[-1]['result']} {obtained}", flush=True)
    return out


def original_check() -> dict[str, Any]:
    """Run the analysis read-only on the original session folder with the original configuration."""
    cfg = ar.load_config("config.yaml")
    folder = ar.pc.EXPERIMENT_ROOT / "results" / "cpu-session-1"
    v = ar.check_validity(folder, cfg)
    rep = ar.run_analysis(folder, cfg, v["valid"], None, package_outputs=False)
    d = rep["H2_diagnostics"]
    got = {"r": round(rep["H2"]["r"], 3), "ci_low": round(rep["H2"]["ci"][0], 3), "ci_high": round(rep["H2"]["ci"][1], 3),
           "labels": rep["labels"], **{k: round(d[k], 3) for k in ("between_share_ss_N", "between_share_ss_E",
                                                                    "between_share_cross_product",
                                                                    "configuration_means_partial_r", "fixed_effects_partial_r")}}
    ok = got == ORIGINAL_EXPECTED
    return {"folder": "results/cpu-session-1 (read only)", "configuration": "config.yaml (C1 to C6, 5 blocks)",
            "valid": v["valid"], "block_gate": {k: r4(x) for k, x in v["block_gate"].items()},
            "expected": ORIGINAL_EXPECTED, "obtained": got,
            "package_decision_H2": rep["H2"]["package_decision"],
            "h4_energy_difference_mj_97_5": [r4(1e3 * x) for x in rep["H4"]["energy_difference_j"]],
            "h5_min_log10_gap_low": r4(min(c["log10_gap_low"] for c in rep["H5"]["configurations"].values())),
            "result": "PASS" if ok and v["valid"] else "FAIL"}


def main() -> int:
    cfg = ar.load_config("replication/config.replication.yaml")
    tmp = ar.pc.EXPERIMENT_ROOT / "replication" / "_smoke" / f"dryrun-{uuid.uuid4().hex[:8]}"
    try:
        scenarios = run_scenarios(cfg, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if tmp.parent.exists() and not any(tmp.parent.iterdir()):
            tmp.parent.rmdir()
    orig = original_check()
    print(f"original data: {orig['result']} {orig['obtained']}", flush=True)
    n_pass = sum(s["result"] == "PASS" for s in scenarios)
    report = {"study": "GAI-002 LandauerGap replication", "date": "2026-12-12",
              "configuration": "replication/config.replication.yaml", "bootstrap_resamples": cfg["statistics"]["bootstrap"],
              "simulated_data": True, "scenarios": scenarios, "original_data_check": orig,
              "summary": {"scenarios": len(scenarios), "passed": n_pass,
                          "original_data_check": orig["result"],
                          "all_pass": n_pass == len(scenarios) and orig["result"] == "PASS"}}
    out = ar.pc.EXPERIMENT_ROOT / "replication" / "dryrun" / "dryrun_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ar._clean(report), indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report["summary"]))
    return 0 if report["summary"]["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
