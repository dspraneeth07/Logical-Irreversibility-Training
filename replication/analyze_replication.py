"""Replication analysis for GAI-002 LandauerGap (preregistration Sections 6 and 7).

Reads the attempt folders written by ``gate_and_run.py`` (each one a session folder of the original package:
``windows.csv.gz``, ``session.json``, ``accounting/``), decides validity of every attempt from its own records,
selects the attempt to analyse, and maps every hypothesis to one of six labels. The original package is imported
unchanged; its functions compute the partial correlation, the block bootstrap, the VIF and the claim checks.

Random numbers. The H2 statistic over C1 to C12 and the six-configuration statistic r6 are taken from the package's
``analysis.analyze``, whose single NumPy generator (seed ``statistics.seed``) runs in the package's stream order; with
the original configuration this reproduces the original interval exactly. Every interval this script adds (H4, H5,
the diagnostics, quarters, slopes, contrasts) uses ``statistics.bootstrap`` resamples and a fresh generator seeded
with ``statistics.seed``, created for that interval alone.

    python replication/analyze_replication.py --config replication/config.replication.yaml \
        --attempts results/replication [--out results/replication/analysis]

Relative paths are taken from the study folder (the folder that holds ``config.yaml``; in the public repository its
root). The output folder may not be ``results/`` itself or lie inside an original session folder.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths  # noqa: E402
import package_compat as pc  # noqa: E402

pc.ensure_importable()

from landauergap.analysis import MEASURED_TAGS, analyze, cells, load_accounting, load_windows, stability  # noqa: E402
from landauergap.regression import design, residualise, vif  # noqa: E402
from landauergap.statistics import (block_bootstrap, partial_correlation, percentile_interval,  # noqa: E402
                                    within_block_slope)
from landauergap.validation import claim_integrity_checks  # noqa: E402

# Six outcome labels (Section 8).
SUP, REF, INC, NID, INV, EQV = ("SUPPORTED", "REFUTED", "INCONCLUSIVE", "NOT_IDENTIFIABLE", "INVALID", "EQUIVALENT")
PACKAGE_TO_LABEL = {"SUPPORTED": SUP, "REFUTED": REF, "AMBIGUOUS": INC, "NOT_IDENTIFIABLE": NID, "UNTESTED": INV}

# Fixed protocol constants (Sections 6 and 7).
MAX_ATTEMPTS = 3
PER_BLOCK_MAX_CV = 0.10
PER_BLOCK_MAX_FOREIGN_CORES = 2.0
PER_BLOCK_MIN_FRACTION = 0.80
VIF_LIMIT = 100.0
BONFERRONI_LEVEL = 0.975
K_B = 1.380649e-23  # J/K, exact in the SI
MEASURED_BACKEND_LABELS = ("DIRECT_CPU_ENERGY", "EXTERNAL_MEASUREMENT")
SECONDARY_IDS = ("C1", "C2", "C3", "C4", "C5", "C6")
MOMENTUM_FAMILY = ("C2", "C3", "C4")
SAME_COMPUTE_FAMILY = ("C2", "C3", "C4", "C10", "C11", "C12")
CONTRASTS = (("C7", "C1"), ("C8", "C3"), ("C9", "C3"))


# ---------------------------------------------------------------------------------------------------------------
# Loading


@dataclass
class Attempt:
    """One session folder and what was read from it."""
    folder: Path
    session: dict[str, Any] | None
    rows: list[dict[str, Any]] = field(default_factory=list)
    acc: dict[tuple[str, str, int], dict[str, Any]] = field(default_factory=dict)

    @property
    def has_record(self) -> bool:
        return self.session is not None and bool(self.rows)

    @property
    def costs(self) -> dict[str, dict[str, Any]]:
        return (self.session or {}).get("accounting", {}).get("costs", {})


def load_attempt(folder: Path) -> Attempt:
    """Read a session folder. A folder without ``session.json`` or ``windows.csv.gz`` has no record."""
    folder = Path(folder)
    if not (folder / "session.json").exists() or not (folder / "windows.csv.gz").exists():
        return Attempt(folder, None)
    session = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    return Attempt(folder, session, load_windows(folder), load_accounting(folder))


def config_ids(cfg: dict[str, Any]) -> list[str]:
    return [c["id"] for c in cfg["configurations"]]


def restrict(cfg: dict[str, Any], ids: Sequence[str]) -> dict[str, Any]:
    """A copy of the configuration with only the listed configurations, in their original order."""
    out = copy.deepcopy(cfg)
    out["configurations"] = [c for c in cfg["configurations"] if c["id"] in ids]
    return out


def fresh_rng(cfg: dict[str, Any]) -> np.random.Generator:
    """A new generator seeded with ``statistics.seed``, for one interval."""
    return np.random.default_rng(cfg["statistics"]["seed"])


# ---------------------------------------------------------------------------------------------------------------
# Validity (Section 7.1) and attempts (Section 7.2)


def block_gate(rows: list[dict[str, Any]], blocks: int) -> dict[str, Any]:
    """Per-block rule: reference CV over the block's reference windows and median foreign load over its work windows.

    The reference metric is energy per call when every reference window has energy, else wall time per call (as in
    the package). A block passes if its CV is at most 0.10 and its median foreign load at most 2 cores. The rule
    passes if at least 80% of the ``blocks`` confirmatory blocks pass; a block with no rows fails.
    """
    per_block = []
    for b in range(blocks):
        ref = [r for r in rows if r["phase"] == "confirmatory" and r["block"] == b and r["configuration"] == "reference"]
        work = [r for r in rows if r["phase"] == "confirmatory" and r["block"] == b
                and r["configuration"] not in ("idle", "reference")]
        measured = bool(ref) and all(r["energy_total_j"] is not None for r in ref)
        vals = np.array([(r["energy_total_j"] if measured else r["wall_s"]) / r["calls"] for r in ref], dtype=float)
        cv = float(vals.std(ddof=1) / vals.mean()) if vals.size > 1 else float("nan")
        foreign = float(np.median([r["foreign_cores"] for r in work])) if work else float("nan")
        ok = bool(cv <= PER_BLOCK_MAX_CV and foreign <= PER_BLOCK_MAX_FOREIGN_CORES)
        per_block.append({"block": b, "reference_cv": cv, "median_foreign_cores": foreign, "passed": ok})
    n_pass = sum(p["passed"] for p in per_block)
    frac = n_pass / blocks if blocks else 0.0
    return {"blocks": blocks, "passing_blocks": n_pass, "fraction_passing": frac,
            "passed": frac >= PER_BLOCK_MIN_FRACTION, "max_reference_cv": max((p["reference_cv"] for p in per_block), default=float("nan")),
            "max_median_foreign_cores": max((p["median_foreign_cores"] for p in per_block), default=float("nan")),
            "per_block": per_block}


def integrity(att: Attempt, cfg: dict[str, Any]) -> dict[str, Any]:
    """Every configuration-block cell has ``windows_per_cell`` window rows; every configuration-seed pair has an
    accounting file; no confirmatory accounting file carries a seed outside 0 to blocks - 1."""
    blocks, per_cell = cfg["blocks"], cfg["measurement"]["windows_per_cell"]
    count: dict[tuple[str, int], int] = {}
    for r in att.rows:
        if r["phase"] == "confirmatory" and r["configuration"] not in ("idle", "reference"):
            count[(r["configuration"], r["block"])] = count.get((r["configuration"], r["block"]), 0) + 1
    missing_windows = [f"{c}/block {b}" for c in config_ids(cfg) for b in range(blocks) if count.get((c, b), 0) != per_cell]
    missing_acc = [f"{c}/seed {b}" for c in config_ids(cfg) for b in range(blocks) if (c, "confirmatory", b) not in att.acc]
    stray = sorted(f"{c}/seed {s}" for (c, role, s) in att.acc if role == "confirmatory" and not 0 <= s < blocks)
    return {"complete": not missing_windows and not missing_acc and not stray, "missing_windows": missing_windows,
            "missing_accounting": missing_acc, "seeds_outside_range": stray}


def sensor_check(att: Attempt) -> dict[str, Any]:
    """The sensor passed validation: the backend is a measured one and its instrument record says valid."""
    backend = (att.session or {}).get("backend", {})
    instrument = backend.get("instrument") or {}
    ok = backend.get("label") in MEASURED_BACKEND_LABELS and instrument.get("valid") is True
    return {"passed": bool(ok), "label": backend.get("label"), "instrument_valid": instrument.get("valid")}


def check_validity(folder: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """The four validity conditions of Section 7.1, from the attempt's own records."""
    att = load_attempt(folder)
    if not att.has_record:
        return {"valid": False, "has_record": False,
                "reasons": ["no session record (sensor refusal or incomplete run)"]}
    sensor = sensor_check(att)
    session_rule = stability(att.rows, cfg)
    gate = block_gate(att.rows, cfg["blocks"])
    integ = integrity(att, cfg)
    reasons = []
    if not sensor["passed"]:
        reasons.append(f"sensor not validated (backend {sensor['label']})")
    if not session_rule["valid"]:
        reasons += session_rule["reasons"]
    if not gate["passed"]:
        reasons.append(f"per-block rule: {gate['passing_blocks']} of {gate['blocks']} blocks pass "
                       f"({gate['fraction_passing']:.2f} < {PER_BLOCK_MIN_FRACTION})")
    if not integ["complete"]:
        reasons.append(f"incomplete record: {len(integ['missing_windows'])} cells with missing windows, "
                       f"{len(integ['missing_accounting'])} missing accounting files, "
                       f"{len(integ['seeds_outside_range'])} stray seeds")
    gate_summary = {k: v for k, v in gate.items() if k != "per_block"}
    return {"valid": not reasons, "has_record": True, "reasons": reasons, "sensor": sensor,
            "session_rule": session_rule, "block_gate": gate_summary, "integrity": integ}


def next_action(validity_history: Sequence[bool], max_attempts: int = MAX_ATTEMPTS) -> str:
    """Attempt-cap logic. ``stop_valid`` after the first valid attempt; ``stop_cap`` once ``max_attempts`` attempts
    exist; otherwise ``retry`` (the previous attempt, if any, was refused by a validity gate)."""
    if any(validity_history):
        return "stop_valid"
    if len(validity_history) >= max_attempts:
        return "stop_cap"
    return "retry"


def select_attempt(attempts: Sequence[dict[str, Any]], max_attempts: int = MAX_ATTEMPTS) -> dict[str, Any]:
    """The attempt to analyse: the first valid one among attempts 1 to ``max_attempts``; if none is valid, the last
    one with a record (analysed for H3 and H6 only); if none has a record, none.

    Each entry needs ``attempt`` (int), ``valid`` (bool) and ``has_record`` (bool).
    """
    eligible = sorted((a for a in attempts if 1 <= a["attempt"] <= max_attempts), key=lambda a: a["attempt"])
    for a in eligible:
        if a["valid"]:
            return {"selected": a["attempt"], "valid": True, "reason": "first valid attempt"}
    with_record = [a for a in eligible if a.get("has_record")]
    if with_record:
        return {"selected": with_record[-1]["attempt"], "valid": False,
                "reason": "no valid attempt; the last attempt with a record is analysed for H3 and H6"}
    return {"selected": None, "valid": False, "reason": "no attempt has a record"}


# ---------------------------------------------------------------------------------------------------------------
# Labels (Section 6)


def h2_label(valid: bool, measured: bool, complete: bool, vif_n: float, r: float, lo: float, hi: float,
             margin: float = 0.2, refute_r: float = 0.5) -> str:
    """H2 label in the order of precedence of Section 6.2: INV, NID, SUP, REF, INC."""
    if not valid or not measured:
        return INV
    if not complete or not all(math.isfinite(x) for x in (vif_n, r, lo, hi)) or vif_n > VIF_LIMIT:
        return NID
    if -margin < lo and hi < margin:
        return SUP
    if (r >= refute_r and lo > margin) or (r <= -refute_r and hi < -margin):
        return REF
    return INC


def h3_label(ratios: dict[str, float] | None, threshold: float = 100.0) -> str:
    """H3: NID if accounting is missing for any of C1 to C6, else SUP if every ratio >= threshold, else REF."""
    if ratios is None:
        return NID
    return SUP if all(v >= threshold for v in ratios.values()) else REF


def h4_label(valid: bool, paired_blocks: int, required_blocks: int, exact_all: bool, more_state: bool,
             lo: float, hi: float) -> str:
    """H4 at the Bonferroni level, in order: INV, NID, REF, SUP, INC."""
    if not valid:
        return INV
    if paired_blocks < required_blocks or not (math.isfinite(lo) and math.isfinite(hi)):
        return NID
    if not exact_all or hi < 0:
        return REF
    if exact_all and more_state and lo > 0:
        return SUP
    return INC


def h5_label(valid: bool, log_lows: dict[str, float], log_highs: dict[str, float], supported: float = 6.0,
             refuted: float = 3.0) -> str:
    """H5 at the Bonferroni level, in order: INV, NID, REF, SUP, INC. Inputs cover C1 to C6 with N > 0."""
    if not valid:
        return INV
    vals = list(log_lows.values()) + list(log_highs.values())
    if not log_lows or not all(math.isfinite(v) for v in vals):
        return NID
    if any(v < refuted for v in log_highs.values()):
        return REF
    if all(v >= supported for v in log_lows.values()):
        return SUP
    return INC


def h6_label(checks: list[dict[str, Any]]) -> str:
    return SUP if checks and all(c["passed"] for c in checks) else REF


# ---------------------------------------------------------------------------------------------------------------
# Cell arrays and intervals


def cell_arrays(att: Attempt, cfg: dict[str, Any], ids: Sequence[str], measure: str = "M2") -> dict[str, Any]:
    """Arrays over the cells of ``ids``, sorted by (configuration, block) as in the package: E, N, B, F, T, groups,
    blocks. ``complete`` is False if any expected cell is absent or lacks E or N."""
    cc = cells(att.rows, "confirmatory")
    key = {"M2": "M2_information_bits_per_update", "M3": "M3_upper_bound_bits_per_update"}[measure]
    keys = sorted((c, b) for (c, b) in cc if c in ids)
    expected = {(c, b) for c in ids for b in range(cfg["blocks"])}
    E, N, B, F, T, G, BL = [], [], [], [], [], [], []
    missing = sorted(f"{c}/block {b}" for (c, b) in expected - set(keys))
    for c, b in keys:
        cell = cc[(c, b)]
        run = att.acc.get((c, "confirmatory", cell["seed"]))
        if cell["e"] is None or run is None:
            missing.append(f"{c}/block {b}")
            continue
        E.append(cell["e"])
        N.append(run[key]["value"])
        B.append(att.costs[c]["bytes_per_update"])
        F.append(att.costs[c]["flops_per_update"])
        T.append(cell["t"])
        G.append(c)
        BL.append(b)
    f = lambda v: np.array(v, dtype=float)  # noqa: E731
    return {"E": f(E), "N": f(N), "B": f(B), "F": f(F), "T": f(T), "groups": np.array(G), "blocks": np.array(BL),
            "complete": not missing, "missing": missing, "cells": cc}


def partial_r_with_interval(a: dict[str, Any], mask: np.ndarray, cfg: dict[str, Any], level: float = 0.95) -> dict[str, Any]:
    """Partial correlation of E with N given (1, B, F, T) over the masked cells, block bootstrap, fresh generator."""
    E, N, B, F, T, bl = (a[k][mask] for k in ("E", "N", "B", "F", "T", "blocks"))
    if E.size < 6:
        return {"r": float("nan"), "ci": [float("nan"), float("nan")], "vif_erasure": float("nan"), "n_cells": int(E.size)}
    r = partial_correlation(E, N, [B, F, T])
    boots = block_bootstrap(bl, lambda i: partial_correlation(E[i], N[i], [B[i], F[i], T[i]]),
                            cfg["statistics"]["bootstrap"], fresh_rng(cfg))
    lo, hi = percentile_interval(boots, level)
    return {"r": r, "ci": [lo, hi], "vif_erasure": vif(N, [B, F, T]), "n_cells": int(E.size)}


def mean_interval(values: Sequence[float], cfg: dict[str, Any], level: float) -> list[float]:
    """Mean and percentile bootstrap interval over blocks (resampling values), fresh generator."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return [float("nan")] * 3
    idx = fresh_rng(cfg).integers(0, v.size, size=(cfg["statistics"]["bootstrap"], v.size))
    lo, hi = percentile_interval(v[idx].mean(axis=1), level)
    return [float(v.mean()), lo, hi]


# ---------------------------------------------------------------------------------------------------------------
# Hypotheses


def h2_from_package(att: Attempt, cfg: dict[str, Any], ids: Sequence[str], valid: bool) -> dict[str, Any]:
    """H2 over ``ids`` with the package's ``analyze`` (package stream order), mapped to the six labels."""
    sub = restrict(cfg, ids)
    a = cell_arrays(att, sub, ids)
    tags = {r["source_tag"] for r in att.rows if r["configuration"] != "idle"}
    measured = bool(tags) and tags <= MEASURED_TAGS and sensor_check(att)["passed"]
    acc_complete = all((c, "confirmatory", b) in att.acc for c in ids for b in range(cfg["blocks"]))
    out: dict[str, Any] = {"configurations": list(ids), "measured": measured, "complete": a["complete"],
                           "missing_cells": a["missing"][:20], "n_cells": int(a["E"].size)}
    res = None
    if acc_complete:
        res = analyze(att.folder, sub)
        h = res["hypotheses"]["H2"]
        out.update({"r": h.get("value"), "ci": h.get("ci"), "vif_erasure": h.get("vif_erasure"),
                    "package_decision": h.get("decision_if_session_valid", h.get("decision"))})
    r = out.get("r") if out.get("r") is not None else float("nan")
    lo, hi = out.get("ci") or [float("nan"), float("nan")]
    v = out.get("vif_erasure") if out.get("vif_erasure") is not None else float("nan")
    st = cfg["statistics"]
    out["label"] = h2_label(valid, measured, a["complete"], v, r, lo, hi, st["equivalence_margin"], st["refute_r"])
    return {"h2": out, "res": res, "arrays": a}


def h2_diagnostics(a: dict[str, Any], cfg: dict[str, Any], valid: bool, measured: bool, primary_label: str) -> dict[str, Any]:
    """Items (b) to (e) of Section 6.3, over the cells in ``a``."""
    if a["E"].size < 6:
        return {"available": False}
    E, N, B, F, T, G = a["E"], a["N"], a["B"], a["F"], a["T"], a["groups"]
    ids = list(dict.fromkeys(G))
    rE, rN = residualise(E, [B, F, T]), residualise(N, [B, F, T])
    mE = {c: rE[G == c].mean() for c in ids}
    mN = {c: rN[G == c].mean() for c in ids}
    n = {c: int((G == c).sum()) for c in ids}
    share = lambda num, den: float(num / den) if den else float("nan")  # noqa: E731
    shares = {"between_share_ss_E": share(sum(n[c] * mE[c] ** 2 for c in ids), (rE ** 2).sum()),
              "between_share_ss_N": share(sum(n[c] * mN[c] ** 2 for c in ids), (rN ** 2).sum()),
              "between_share_cross_product": share(sum(n[c] * mE[c] * mN[c] for c in ids), (rE * rN).sum())}
    mean = lambda x: np.array([x[G == c].mean() for c in ids])  # noqa: E731
    k = len(ids)
    means_r = partial_correlation(mean(E), mean(N), [mean(B), mean(F), mean(T)]) if k > 4 else float("nan")
    dummies = [(G == c).astype(float) for c in ids[1:]]
    fixed_r = partial_correlation(E, N, dummies + [T])
    st = cfg["statistics"]
    loco = {}
    for c in ids:
        res = partial_r_with_interval(a, G != c, cfg)
        res["label"] = h2_label(valid, measured, True, res["vif_erasure"], res["r"], *res["ci"],
                                st["equivalence_margin"], st["refute_r"])
        loco[c] = res
    fragile = sorted(c for c, v in loco.items() if v["label"] != primary_label)
    return {"available": True, **shares, "configuration_means_partial_r": means_r,
            "configuration_means_residual_df": k - 4, "fixed_effects_partial_r": fixed_r,
            "leave_one_configuration_out": loco, "label_changes_when_dropping": fragile, "fragile": bool(fragile)}


def quarters(a: dict[str, Any], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """H2 statistic within each successive quarter of the blocks, descriptive."""
    q = cfg["blocks"] // 4
    out = []
    for j in range(4):
        lo_b, hi_b = j * q, (cfg["blocks"] if j == 3 else (j + 1) * q)
        res = partial_r_with_interval(a, (a["blocks"] >= lo_b) & (a["blocks"] < hi_b), cfg)
        out.append({"blocks": [lo_b, hi_b - 1], **res})
    return out


def slope_with_bound(a: dict[str, Any], ids: Sequence[str], cfg: dict[str, Any], unit_bit_j: float) -> dict[str, Any]:
    """Within-block slope of E on N over ``ids``, 95% block bootstrap (fresh generator), and its largest bound."""
    m = np.isin(a["groups"], list(ids))
    E, N, bl = a["E"][m], a["N"][m], a["blocks"][m]
    if E.size < 4:
        return {"available": False}
    s = within_block_slope(E, N, bl)
    boots = block_bootstrap(bl, lambda i: within_block_slope(E[i], N[i], bl[i]), cfg["statistics"]["bootstrap"], fresh_rng(cfg))
    lo, hi = percentile_interval(boots)
    bound = max(abs(lo), abs(hi))
    return {"available": True, "configurations": list(ids), "slope_j_per_bit": s, "ci": [lo, hi],
            "bound_j_per_bit": bound, "bound_over_kt_ln2": bound / unit_bit_j}


def paired_contrasts(cc: dict, cfg: dict[str, Any], pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """Paired energy and time differences per block (J and s per update), 95% bootstrap, fresh generator."""
    out = {}
    for a_id, b_id in pairs:
        common = sorted(b for (c, b) in cc if c == a_id and (b_id, b) in cc
                        and cc[(a_id, b)]["e"] is not None and cc[(b_id, b)]["e"] is not None)
        if not common:
            continue
        de = [cc[(a_id, b)]["e"] - cc[(b_id, b)]["e"] for b in common]
        dt = [cc[(a_id, b)]["t"] - cc[(b_id, b)]["t"] for b in common]
        out[f"{a_id}-{b_id}"] = {"blocks": len(common), "energy_difference_j": mean_interval(de, cfg, 0.95),
                                 "time_difference_s": mean_interval(dt, cfg, 0.95)}
    return out


def h3(att: Attempt, cfg: dict[str, Any], ids: Sequence[str]) -> dict[str, Any]:
    """M1 / M2 for each configuration in ``ids`` (C6, with M2 = 0, counts as exceeding)."""
    ratios: dict[str, float] = {}
    for c in ids:
        runs = [att.acc.get((c, "confirmatory", b)) for b in range(cfg["blocks"])]
        if any(r is None for r in runs):
            return {"configurations": list(ids), "ratios": None, "label": NID}
        n = float(np.mean([r["M2_information_bits_per_update"]["value"] for r in runs]))
        m1 = runs[0]["M1_write_bits_per_update"]["value"]
        ratios[c] = m1 / n if n > 0 else float("inf")
    return {"configurations": list(ids), "ratios": ratios,
            "label": h3_label(ratios, cfg["statistics"]["conventions_supported_ratio"])}


def h3_extra(att: Attempt, cfg: dict[str, Any], ids: Sequence[str]) -> dict[str, float]:
    """M1 / M2 for configurations outside H3 (reported without a decision)."""
    out = {}
    for c in ids:
        runs = [att.acc.get((c, "confirmatory", b)) for b in range(cfg["blocks"])]
        runs = [r for r in runs if r]
        if runs:
            n = float(np.mean([r["M2_information_bits_per_update"]["value"] for r in runs]))
            out[c] = runs[0]["M1_write_bits_per_update"]["value"] / n if n > 0 else float("inf")
    return out


def h4_bonferroni(att: Attempt, cfg: dict[str, Any], valid: bool) -> dict[str, Any]:
    """Paired C6 minus C3 energy per update per block; 97.5% (decision) and 95% intervals; reversal and memory."""
    cc = cells(att.rows, "confirmatory")
    common = sorted(b for (c, b) in cc if c == "C6" and ("C3", b) in cc
                    and cc[("C6", b)]["e"] is not None and cc[("C3", b)]["e"] is not None)
    de = [cc[("C6", b)]["e"] - cc[("C3", b)]["e"] for b in common]
    c6 = [att.acc.get(("C6", "confirmatory", b)) for b in range(cfg["blocks"])]
    c3 = [att.acc.get(("C3", "confirmatory", b)) for b in range(cfg["blocks"])]
    exact = all(r is not None and r["full_reversal"]["exact_fraction"] == 1.0 for r in c6)
    have = [r for r in c6 if r] and [r for r in c3 if r]
    extra = (float(np.mean([r["persistent_state_bytes_after_run"] for r in c6 if r]))
             - float(np.mean([r["persistent_state_bytes_after_run"] for r in c3 if r]))) if have else float("nan")
    ci = mean_interval(de, cfg, BONFERRONI_LEVEL)
    ci95 = mean_interval(de, cfg, 0.95)
    c3_mean = float(np.mean([cc[("C3", b)]["e"] for b in common])) if common else float("nan")
    return {"paired_blocks": len(common), "energy_difference_j": ci, "energy_difference_j_95": ci95,
            "difference_percent_of_C3": 100 * ci[0] / c3_mean if common else float("nan"),
            "exact_reversal_all_seeds": exact, "extra_persistent_bytes": extra,
            "label": h4_label(valid, len(common), cfg["blocks"], exact, extra > 0, ci[1], ci[2])}


def h5_bonferroni(att: Attempt, cfg: dict[str, Any], valid: bool, ids: Sequence[str] = SECONDARY_IDS,
                  level: float = BONFERRONI_LEVEL) -> dict[str, Any]:
    """Conservative interval of the gap ratio for each configuration in ``ids`` with N > 0.

    Energy interval: percentile bootstrap of the mean cell energy over blocks at ``level``. Erasure interval: the
    wider of (i) the mean over seeds of each accounting file's own sampling interval and (ii) a percentile
    bootstrap at ``level`` of the mean over seeds. T_bath in [kelvin - uncertainty, kelvin + uncertainty].
    """
    cc = cells(att.rows, "confirmatory")
    t = cfg["temperature"]
    kt = lambda kelvin: K_B * kelvin * math.log(2)  # noqa: E731
    lows, highs, detail = {}, {}, {}
    for c in ids:
        runs = [att.acc.get((c, "confirmatory", b)) for b in range(cfg["blocks"])]
        runs = [r for r in runs if r]
        if not runs:
            continue
        n_vals = [r["M2_information_bits_per_update"]["value"] for r in runs]
        if float(np.mean(n_vals)) <= 0:
            continue
        es = [cc[(c, b)]["e"] for b in range(cfg["blocks"]) if (c, b) in cc and cc[(c, b)]["e"] is not None]
        e = mean_interval(es, cfg, level)
        nb = mean_interval(n_vals, cfg, level)
        n_lo = min(nb[1], float(np.mean([r["M2_information_bits_per_update"]["ci_low"] for r in runs])))
        n_hi = max(nb[2], float(np.mean([r["M2_information_bits_per_update"]["ci_high"] for r in runs])))
        lg = lambda x: math.log10(x) if x > 0 else float("-inf")  # noqa: E731
        g_lo = e[1] / (n_hi * kt(t["kelvin"] + t["uncertainty_k"])) if n_hi > 0 else float("nan")
        g_hi = e[2] / (n_lo * kt(t["kelvin"] - t["uncertainty_k"])) if n_lo > 0 else float("inf")
        lows[c], highs[c] = lg(g_lo), lg(g_hi)
        detail[c] = {"energy_j": e, "erasure_bits": [nb[0], n_lo, n_hi], "log10_gap": lg(e[0] / (nb[0] * kt(t["kelvin"]))),
                     "log10_gap_low": lows[c], "log10_gap_high": highs[c]}
    st = cfg["statistics"]
    return {"level": level, "configurations": detail,
            "label": h5_label(valid, lows, highs, st["landauer_supported_log10"], st["landauer_refuted_log10"])}


# ---------------------------------------------------------------------------------------------------------------
# One attempt, then all attempts


def run_analysis(folder: Path, cfg: dict[str, Any], valid: bool, out: Path | None = None,
                 package_outputs: bool = True) -> dict[str, Any]:
    """Every replication analysis for one session folder. ``valid`` comes from ``check_validity``."""
    att = load_attempt(folder)
    if not att.has_record:
        return {"labels": {"H2": INV, "H3": NID, "H4": INV, "H5": INV, "H6": h6_label(claim_integrity_checks())}}
    ids = config_ids(cfg)
    six = [c for c in SECONDARY_IDS if c in ids]
    unit_bit_j = K_B * cfg["temperature"]["kelvin"] * math.log(2)
    prim = h2_from_package(att, cfg, ids, valid)
    h2 = prim["h2"]
    a = prim["arrays"]
    report: dict[str, Any] = {"folder": str(folder), "valid": valid, "configurations": ids, "H2": h2}
    if ids != six:
        r6 = h2_from_package(att, cfg, six, valid)["h2"]
    else:
        r6 = dict(h2)
    report["H2_six"] = r6
    report["H2_diagnostics"] = h2_diagnostics(a, cfg, valid, h2["measured"], h2["label"])
    report["H2_quarters"] = quarters(a, cfg) if a["E"].size else []
    m3 = cell_arrays(att, cfg, ids, "M3")
    report["H2_with_M3"] = partial_r_with_interval(m3, np.ones(m3["E"].size, bool), cfg) if m3["E"].size else {}
    pkg_h2b = (prim["res"] or {}).get("hypotheses", {}).get("H2b", {})
    report["H2b"] = {k: v for k, v in pkg_h2b.items()}
    report["same_compute_family_slope"] = slope_with_bound(a, [c for c in SAME_COMPUTE_FAMILY if c in ids], cfg, unit_bit_j)
    report["predictive_loco_mape_percent"] = (prim["res"] or {}).get("hypotheses", {}).get("predictive", {}).get("loco_mape_percent")
    report["contrasts"] = paired_contrasts(a["cells"], cfg, [p for p in CONTRASTS if p[0] in ids and p[1] in ids])
    report["H3"] = h3(att, cfg, six)
    report["H3_other_ratios"] = h3_extra(att, cfg, [c for c in ids if c not in six])
    report["H4"] = h4_bonferroni(att, cfg, valid)
    report["H5"] = h5_bonferroni(att, cfg, valid, six)
    report["H5_unadjusted"] = h5_bonferroni(att, cfg, valid, six, 0.95)
    report["H5_other_configurations"] = h5_bonferroni(att, cfg, valid, [c for c in ids if c not in six], 0.95)["configurations"]
    checks = claim_integrity_checks()
    report["H6"] = {"checks": checks, "label": h6_label(checks)}
    report["labels"] = {"H2": h2["label"], "H3": report["H3"]["label"], "H4": report["H4"]["label"],
                        "H5": report["H5"]["label"], "H6": report["H6"]["label"]}
    if package_outputs and out is not None and prim["res"] is not None:
        pc.register_plot_labels()
        from landauergap.reporting import write_outputs

        pkg = Path(out) / "package_outputs"
        pkg.mkdir(parents=True, exist_ok=True)
        write_outputs(prim["res"], cfg, cfg["mode"], pkg, pkg / "figures", pkg / "numbers.tex")
        report["package_outputs"] = str(pkg)
    return report


def discover_attempts(root: Path) -> list[Path]:
    """Attempt folders ``attempt-1`` ... under ``root``, by number."""
    found = [p for p in Path(root).glob("attempt-*") if p.is_dir() and p.name.split("-", 1)[1].isdigit()]
    return sorted(found, key=lambda p: int(p.name.split("-", 1)[1]))


def analyze_attempts(root: Path, cfg: dict[str, Any], out: Path | None = None, package_outputs: bool = True) -> dict[str, Any]:
    """Validity of every attempt, the selected attempt and its analysis. Validity is recomputed from the records."""
    attempts = []
    for p in discover_attempts(root):
        v = check_validity(p, cfg)
        attempts.append({"attempt": int(p.name.split("-", 1)[1]), "folder": p.name, "valid": v["valid"],
                         "has_record": v["has_record"], "reasons": v["reasons"],
                         "block_gate": v.get("block_gate"), "session_rule": v.get("session_rule")})
    sel = select_attempt(attempts)
    report: dict[str, Any] = {"attempts": attempts, "selection": sel}
    if sel["selected"] is None:
        checks = claim_integrity_checks()
        report["labels"] = {"H2": INV, "H3": NID, "H4": INV, "H5": INV, "H6": h6_label(checks)}
    else:
        folder = Path(root) / f"attempt-{sel['selected']}"
        report["analysis"] = run_analysis(folder, cfg, sel["valid"], out, package_outputs)
        report["labels"] = report["analysis"]["labels"]
    if out is not None:
        write_report(report, out)
    return report


def _clean(o: Any) -> Any:
    """JSON-safe copy: NumPy scalars to Python, non-finite floats to strings."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else str(f)
    return o


def write_report(report: dict[str, Any], out: Path) -> None:
    """``replication_report.json`` and a short ``replication_report.md`` label table."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "replication_report.json").write_text(json.dumps(_clean(report), indent=2) + "\n", encoding="utf-8", newline="\n")
    lines = ["| Hypothesis | Label |", "|---|---|"] + [f"| {k} | {v} |" for k, v in report["labels"].items()]
    sel = report.get("selection", {})
    lines += ["", f"Selected attempt: {sel.get('selected')} ({sel.get('reason')})."]
    h2 = report.get("analysis", {}).get("H2", {})
    if h2.get("r") is not None:
        lines.append(f"H2: r = {h2['r']:.3f}, 95% interval [{h2['ci'][0]:.3f}, {h2['ci'][1]:.3f}], {h2['n_cells']} cells.")
    (out / "replication_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def load_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = pc.EXPERIMENT_ROOT / p
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GAI-002 replication analysis")
    ap.add_argument("--config", default="replication/config.replication.yaml")
    ap.add_argument("--attempts", required=True, help="folder holding attempt-1, attempt-2, ...")
    ap.add_argument("--out", default=None, help="output folder (default: <attempts>/analysis)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    resolve = lambda s: Path(s) if Path(s).is_absolute() else pc.EXPERIMENT_ROOT / s  # noqa: E731
    attempts = resolve(args.attempts)
    out = resolve(args.out) if args.out else attempts / "analysis"
    if _paths.writes_original_results(out):
        raise SystemExit(f"refused: {out} is results/ itself or inside an original session folder")
    report = analyze_attempts(attempts, cfg, out)
    print(json.dumps(report["labels"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
