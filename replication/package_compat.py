"""Compatibility layer between the original landauergap package and the replication design.

The replication runs the original package unchanged (its ``src/`` tree and recorded digests stay valid). Two
points of the design were checked against the package code:

1. Zero ablation blocks (``ablations.blocks: 0``). ``measurement.run_session`` calls ``Session.run_blocks`` for
   the ablation phase with ``blocks = 0``: the block loop does not execute, but the method still records one
   trailing idle window (``phase = "ablation"``, ``block = 0``, ``configuration = "idle"``) of
   ``measurement.idle_seconds``. ``run_accounting`` builds no ablation jobs (``range(0)``), so no ablation seeds
   (100, 101, ...) are accounted. ``analysis.ablations`` finds no ablation cells and returns ``{}``; nothing
   else in ``analyze`` or ``reporting`` reads ablation data. The trailing idle row is never used: idle power is
   taken per block and phase, and stability uses the confirmatory phase only. No code change is needed;
   :func:`zero_ablation_findings` checks a session folder for exactly this footprint.

2. Configuration IDs C7 to C12. ``analysis.analyze`` accepts any IDs listed in ``configurations``, but
   ``reporting.figures`` indexes the module-level dictionaries ``LABELS`` (figures 1 to 4) and ``COLORS``
   (figure 2) by configuration ID over every configuration in the table, which hold C1 to C6 only, so ``write_outputs`` raises ``KeyError: 'C7'``.
   :func:`register_plot_labels` adds C7 to C12 to those dictionaries in place, at run time, from this module.
   The package files are not edited.

Run from the experiment folder (the root of the public repository); :func:`ensure_importable` puts the package, the
instrument package ``jouleledger`` and the shared modules on ``sys.path`` the same way the original tests do. The
folders come from ``_paths``, which recognises the public repository and the author's working copy.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import EXPERIMENT_ROOT, INSTRUMENT_SRC, REPO_ROOT  # noqa: E402

# The twelve confirmatory configurations of the replication (preregistration, Section 4 table).
TWELVE_CONFIGURATIONS: list[dict[str, Any]] = [
    {"id": "C1", "optimizer": "sgd", "lr": 0.05, "precision": "float32"},
    {"id": "C2", "optimizer": "momentum", "lr": 0.025, "mu": 0.5, "precision": "float32"},
    {"id": "C3", "optimizer": "momentum", "lr": 0.005, "mu": 0.9, "precision": "float32"},
    {"id": "C4", "optimizer": "momentum", "lr": 0.0005, "mu": 0.99, "precision": "float32"},
    {"id": "C5", "optimizer": "adam", "lr": 0.001, "precision": "float32"},
    {"id": "C6", "optimizer": "reversible_momentum", "lr": 0.005, "mu_num": 9, "mu_den": 10, "precision": "float32"},
    {"id": "C7", "optimizer": "sgd", "lr": 0.05, "precision": "float64"},
    {"id": "C8", "optimizer": "momentum", "lr": 0.005, "mu": 0.9, "precision": "float64"},
    {"id": "C9", "optimizer": "momentum", "lr": 0.005, "mu": 0.9, "precision": "float32", "checkpoint": True},
    {"id": "C10", "optimizer": "momentum", "lr": 0.0125, "mu": 0.75, "precision": "float32"},
    {"id": "C11", "optimizer": "momentum", "lr": 0.0025, "mu": 0.95, "precision": "float32"},
    {"id": "C12", "optimizer": "momentum", "lr": 0.001, "mu": 0.98, "precision": "float32"},
]

# Plot labels and colours for the added configurations. C1 to C6 keep the package's own entries.
REPLICATION_LABELS: dict[str, str] = {
    "C7": "SGD float64",
    "C8": "Momentum 0.9 float64",
    "C9": "Momentum 0.9 recompute",
    "C10": "Momentum 0.75",
    "C11": "Momentum 0.95",
    "C12": "Momentum 0.98",
}
REPLICATION_COLORS: dict[str, str] = {
    "C7": "#1f4fbf",
    "C8": "#8a5a00",
    "C9": "#d4a72c",
    "C10": "#1a7f37",
    "C11": "#cf222e",
    "C12": "#bf3989",
}


def import_paths() -> list[str]:
    """The folders holding ``shared``, ``jouleledger`` and ``landauergap``, without repeats, as strings."""
    out: list[str] = []
    for p in (REPO_ROOT, INSTRUMENT_SRC, EXPERIMENT_ROOT / "src"):
        if str(p) not in out:
            out.append(str(p))
    return out


def ensure_importable() -> None:
    """Put the folders of :func:`import_paths` on ``sys.path``, as the original tests do."""
    for p in import_paths():
        if p not in sys.path:
            sys.path.insert(0, p)


def package_env() -> dict[str, str]:
    """A copy of the environment with PYTHONPATH set so ``python -m landauergap.cli`` runs in a child process."""
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(import_paths() + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    return env


def register_plot_labels() -> list[str]:
    """Add C7 to C12 to ``landauergap.reporting.LABELS`` and ``COLORS`` in place.

    Idempotent. Never overwrites an existing entry; raises ``ValueError`` if an ID is already present with a
    different value. Returns the IDs that were added by this call.
    """
    ensure_importable()
    from landauergap import reporting

    added: list[str] = []
    for table, extra in ((reporting.LABELS, REPLICATION_LABELS), (reporting.COLORS, REPLICATION_COLORS)):
        for cid, value in extra.items():
            if cid in table:
                if table[cid] != value:
                    raise ValueError(f"reporting already defines {cid} as {table[cid]!r}, not {value!r}")
                continue
            table[cid] = value
            if cid not in added:
                added.append(cid)
    return added


def missing_plot_ids(config_ids: list[str]) -> list[str]:
    """Configuration IDs that the package's figure code cannot label or colour as it stands."""
    ensure_importable()
    from landauergap import reporting

    return [c for c in config_ids if c not in reporting.LABELS or c not in reporting.COLORS]


def twelve_configuration_config(base: dict[str, Any]) -> dict[str, Any]:
    """A copy of a package configuration with the twelve replication configurations and zero ablation blocks."""
    cfg = copy.deepcopy(base)
    cfg["configurations"] = copy.deepcopy(TWELVE_CONFIGURATIONS)
    cfg["ablations"]["blocks"] = 0
    return cfg


def zero_ablation_findings(folder: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Check a session folder produced with ``ablations.blocks: 0`` for the expected footprint.

    Returns a dict with ``ok`` (bool), ``problems`` (list of str) and the counts it checked: ablation-phase rows
    (must be exactly one idle row in block 0), ablation-phase work rows (must be zero), accounting files with a
    seed of 100 or more or a non-confirmatory role (must be zero), and ``analyze``'s ``ablations`` result (must be
    empty).
    """
    import json

    ensure_importable()
    from landauergap.analysis import analyze, load_windows

    folder = Path(folder)
    rows = load_windows(folder)
    abl = [r for r in rows if r["phase"] == "ablation"]
    abl_work = [r for r in abl if r["configuration"] not in ("idle", "reference")]
    abl_idle = [r for r in abl if r["configuration"] == "idle"]
    extra_acc = []
    for p in sorted((folder / "accounting").glob("*_seed*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if int(d["seed"]) >= 100 or d.get("role", "confirmatory") != "confirmatory":
            extra_acc.append(p.name)
    res = analyze(folder, cfg)
    problems = []
    if abl_work:
        problems.append(f"{len(abl_work)} ablation work windows recorded")
    if len(abl) != 1 or len(abl_idle) != 1 or abl_idle[0]["block"] != 0:
        problems.append(f"expected one trailing ablation idle row in block 0, found {len(abl)} ablation rows")
    if extra_acc:
        problems.append(f"ablation accounting files present: {extra_acc}")
    if res["ablations"]:
        problems.append(f"analyze returned ablation entries: {sorted(res['ablations'])}")
    expected_ids = [c["id"] for c in cfg["configurations"]]
    if list(res["table"]) != expected_ids:
        problems.append(f"table configurations {list(res['table'])} differ from {expected_ids}")
    return {"ok": not problems, "problems": problems, "ablation_rows": len(abl), "ablation_work_rows": len(abl_work),
            "ablation_accounting_files": len(extra_acc), "analysis_ablations": res["ablations"],
            "table_configurations": list(res["table"]), "result": res}
