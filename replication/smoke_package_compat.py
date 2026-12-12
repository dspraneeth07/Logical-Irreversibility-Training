"""Smoke run (pre-freeze task T7): the original package with zero ablation blocks and C1 to C12, then the
replication analysis script.

Runs ``landauergap.measurement.run_session`` with the computational proxy backend (no energy is read) on
``replication/config.small.replication.yaml`` (``config.small.yaml`` with the twelve configurations and
``ablations.blocks: 0``) into ``attempt-1``, then ``analysis.analyze`` and ``reporting.write_outputs``, then
``analyze_replication.analyze_attempts`` on the folder. The proxy attempt is invalid by design (no measured energy),
so H2, H4 and H5 must come out INVALID. Also renders the measured-only figures (3 to 6) from a
copy of the analysis table with synthetic energy values, because a proxy run skips them. Everything is written to a
temporary folder under ``replication/_smoke/``, which is deleted at the end. Software check only; no number from
it is interpreted.

Writes ``replication/checks/package_compat_smoke.json`` with structural facts only (no timings or proxy values), so
a re-run gives the same bytes.

    python replication/smoke_package_compat.py         (from the experiment folder)
"""
from __future__ import annotations

import copy
import json
import shutil
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import package_compat as pc  # noqa: E402

pc.ensure_importable()

import yaml  # noqa: E402


def synthetic_measured(res: dict) -> dict:
    """A copy of an analysis result with made-up energy per update, gap ratios and MAPE, for figure code only."""
    r = copy.deepcopy(res)
    r["measured"] = True
    for k, (cid, e) in enumerate(r["table"].items()):
        ej = 0.02 + 0.001 * k
        e["energy_per_update_j"] = [ej, 0.9 * ej, 1.1 * ej]
        n = e["erasure_bits_per_update"][0]
        e["landauer_gap_ratio"] = [ej / (n * r["unit_bit_j"])] * 3 if n > 0 else None
        if e["landauer_gap_ratio"]:
            g = e["landauer_gap_ratio"][0]
            e["landauer_gap_ratio"] = [g, 0.9 * g, 1.1 * g]
    r["hypotheses"]["predictive"] = {"loco_mape_percent": {"bytes": 10.0, "flops": 9.0, "time": 5.0,
                                                           "bytes+flops+time": 4.0, "bytes+flops+time+erasure": 4.1}}
    return r


def main() -> int:
    from landauergap.analysis import analyze
    from landauergap.backends import ProxyBackend
    from landauergap.measurement import run_session
    from landauergap.reporting import figures, write_outputs

    import analyze_replication as ar

    cfg = yaml.safe_load((pc.EXPERIMENT_ROOT / "replication" / "config.small.replication.yaml").read_text(encoding="utf-8"))
    base = yaml.safe_load((pc.EXPERIMENT_ROOT / "config.small.yaml").read_text(encoding="utf-8"))
    ids = [c["id"] for c in cfg["configurations"]]
    root = pc.EXPERIMENT_ROOT / "replication" / "_smoke" / f"compat-{uuid.uuid4().hex[:8]}"
    tmp = root / "attempt-1"
    report: dict = {"check": "original package with ablations.blocks 0 and configurations C1 to C12",
                    "config": "replication/config.small.replication.yaml",
                    "config_equals_small_with_twelve": cfg == pc.twelve_configuration_config(base),
                    "backend": "COMPUTATIONAL_PROXY_ONLY",
                    "configurations": ids, "ablation_blocks": 0}
    started = time.perf_counter()
    try:
        run_session(cfg, tmp, ProxyBackend())
        report["session_ran"] = True
        z = pc.zero_ablation_findings(tmp, cfg)
        res = z.pop("result")
        report["zero_ablation"] = {k: v for k, v in z.items()}

        missing = pc.missing_plot_ids(ids)
        report["figure_ids_missing_before_registration"] = missing
        try:
            figures(res, tmp / "figures_unpatched")
            report["figures_without_registration"] = "ran"
        except KeyError as error:
            report["figures_without_registration"] = f"KeyError {error}"
        report["registered_plot_ids"] = pc.register_plot_labels()
        metrics = write_outputs(res, cfg, "smoke", tmp, tmp / "figures", tmp / "numbers.tex")
        report["proxy_outputs"] = {"status": metrics["status"], "figures": sorted(metrics["figures"]),
                                   "metrics_configurations": sorted(metrics["configurations"], key=lambda c: int(c[1:]))}
        report["measured_figures_synthetic"] = sorted(figures(synthetic_measured(res), tmp / "figures_synthetic"))
        rep = ar.analyze_attempts(root, cfg, root / "analysis")
        report["replication_analysis"] = {"selection": rep["selection"], "labels": rep["labels"],
                                          "attempt_valid": rep["attempts"][0]["valid"],
                                          "sensor_refused": any(r.startswith("sensor not validated") for r in rep["attempts"][0]["reasons"])}
        report["ok"] = (z["ok"] and report["figures_without_registration"].startswith("KeyError")
                        and len(report["measured_figures_synthetic"]) == 7
                        and report["proxy_outputs"]["metrics_configurations"] == ids
                        and report["config_equals_small_with_twelve"]
                        and rep["selection"]["selected"] == 1 and rep["labels"]["H2"] == ar.INV
                        and rep["labels"]["H4"] == ar.INV and rep["labels"]["H5"] == ar.INV)
    finally:
        elapsed = time.perf_counter() - started
        shutil.rmtree(root, ignore_errors=True)
        parent = root.parent
        if parent.exists() and not any(parent.iterdir()):
            parent.rmdir()
    out = pc.EXPERIMENT_ROOT / "replication" / "checks" / "package_compat_smoke.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2, default=str))
    print(f"elapsed {elapsed:.1f} s; temporary folder removed: {not root.exists()}")
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
