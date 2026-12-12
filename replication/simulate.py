"""Simulator of a GAI-002 replication session, for the dry run only.

Writes a session folder in exactly the format the package's ``session`` command writes: ``windows.csv.gz`` (the
package's ``WINDOW_FIELDS``, phases, idle, reference and work windows, the trailing idle windows, including the one
left by zero ablation blocks), ``session.json`` (backend record, configuration, accounting costs) and
``accounting/<id>_<precision>[_ckpt]_seed<seed>.json`` with the fields the analysis reads. Nothing here is measured;
every number is synthetic and every folder it writes is marked ``"simulated": true`` in ``session.json``.

Model of a cell (configuration c, block b), in SI units:
    T_cb = T_c * (1 + 0.01 z_b) * (1 + 0.01 z_cb)                      time per update (s)
    N_cs = N_c * (1 + 0.03 z_cs)                                       M2 bits per update, seed s = b
    E_w  = P * T_cb + effect * sigma * Ñ_cb / sd(Ñ) + eps_w,  eps_w ~ Normal(0, 2 sigma^2)   per window (J)
where Ñ is the residual of N on (1, B, F, T) over all cells (the same projection as the analysis), so the planted
partial correlation is about effect / sqrt(1 + effect^2). B and F are the package's analytic costs for each
configuration (``measurement.cell_costs``). T_c and N_c for C1 to C9 follow the original session's magnitudes; N_c
for C10 to C12 is an assumption made only for the simulation.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

import package_compat as pc

pc.ensure_importable()

from landauergap.measurement import WINDOW_FIELDS, cell_costs  # noqa: E402
from landauergap.regression import residualise  # noqa: E402
from landauergap.state_transition import Configuration  # noqa: E402

TAG, LABEL = "measured_windows_emi_rapl_pkg", "DIRECT_CPU_ENERGY"
NET_POWER_W = 45.0
SIGMA_J = 6e-4
IDLE_W = 11.5
REF_J_PER_CALL = 0.30
UPDATES_PER_RUN = 500
# Time per update (s) and M2 bits per update for each configuration (synthetic).
T_BASE = {"C1": 4.0e-4, "C2": 4.7e-4, "C3": 4.4e-4, "C4": 4.4e-4, "C5": 4.9e-4, "C6": 7.3e-4, "C7": 7.4e-4,
          "C8": 7.4e-4, "C9": 5.7e-4, "C10": 4.5e-4, "C11": 4.4e-4, "C12": 4.4e-4}
N_BASE = {"C1": 1.08e3, "C2": 1.23e5, "C3": 6.32e4, "C4": 1.69e4, "C5": 6.51e4, "C6": 0.0, "C7": 1.26e3,
          "C8": 6.27e4, "C9": 6.31e4, "C10": 9.5e4, "C11": 4.0e4, "C12": 3.0e4}
STATE_BYTES = 680016
START = datetime(2027, 1, 1, tzinfo=timezone.utc)  # synthetic clock


@dataclass(frozen=True)
class Scenario:
    """One simulated attempt and the labels the analysis must return for it."""
    name: str
    description: str
    expected: dict[str, str]
    effect: float = 0.0
    missing_energy_cell: tuple[str, int] | None = None
    foreign_fail_blocks: int = 0
    reversal_fail_seed: int | None = None
    proxy: bool = False
    seed: int = 0


_COSTS: dict[tuple, dict[str, dict[str, Any]]] = {}


def costs_for(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The package's analytic bytes and FLOPs per update for every configuration (cached per model and batch)."""
    key = (tuple(cfg["model"]["sizes"]), cfg["batch"], json.dumps(cfg["configurations"], sort_keys=True))
    if key not in _COSTS:
        _COSTS[key] = {c["id"]: cell_costs(cfg, Configuration.from_dict(c)) for c in cfg["configurations"]}
    return _COSTS[key]


def _acc_name(c: dict[str, Any], seed: int) -> str:
    return f"{c['id']}_{c.get('precision', 'float32')}{'_ckpt' if c.get('checkpoint') else ''}_seed{seed}.json"


def _accounting(c: dict[str, Any], seed: int, n: float, costs: dict[str, Any], reversal_ok: bool) -> dict[str, Any]:
    cid = c["id"]
    reversible = c["optimizer"] == "reversible_momentum"
    width = 8 if c.get("precision") == "float64" else 4
    state = STATE_BYTES * width // 4 + (43_200_000 if reversible else 0)
    m1 = 8.0 * costs["bytes_per_update"]
    exact = 1.0 if (reversible and reversal_ok) else (0.999 if reversible else 0.0)
    return {
        "configuration": cid, "family": Configuration.from_dict(c).family, "seed": seed, "steps": UPDATES_PER_RUN,
        "sampled_steps": 20, "parameters": costs["parameters"],
        "M1_write_bits_per_update": {"value": m1, "unit": "bit", "level": "WRITE_EVENT_COUNT", "ci_low": None, "ci_high": None},
        "M2_information_bits_per_update": {"value": n, "unit": "bit", "level": "INFORMATION_ERASURE_ESTIMATE",
                                           "ci_low": 0.93 * n, "ci_high": 1.07 * n},
        "M3_upper_bound_bits_per_update": {"value": n + 946.4, "unit": "bit", "level": "UPPER_BOUND", "choice_bits": 946.4},
        "one_step_exact_fraction": None if reversible else 0.77, "one_step_max_error_ulp": None,
        "fixed_point_without_history_bits_per_update": 5.0e4 if reversible else None,
        "landauer_bound_per_update": None, "final_validation_accuracy": 0.83, "per_step": [],
        "full_reversal": {"exact_fraction": exact, "diverged": not reversible, "completed": True},
        "persistent_state_bytes_after_run": state, "role": "confirmatory", "simulated": True,
    }


def write_session(folder: Path, cfg: dict[str, Any], sc: Scenario) -> dict[str, Any]:
    """Write one simulated session folder for ``cfg`` and scenario ``sc``. Returns a summary of what was planted."""
    folder = Path(folder)
    (folder / "accounting").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261212 + sc.seed)
    confs = cfg["configurations"]
    ids = [c["id"] for c in confs]
    blocks = cfg["blocks"]
    costs = costs_for(cfg)
    per_cell = cfg["measurement"]["windows_per_cell"]
    n_ref = cfg["measurement"]["reference_windows"]

    # Cell-level time and erasure, then the residual of N used to plant an effect.
    zb = rng.standard_normal(blocks)
    T = {(c, b): T_BASE[c] * (1 + 0.01 * zb[b]) * (1 + 0.01 * rng.standard_normal()) for c in ids for b in range(blocks)}
    N = {(c, b): N_BASE[c] * (1 + 0.03 * rng.standard_normal()) for c in ids for b in range(blocks)}
    keys = sorted(T)
    Ta = np.array([T[k] for k in keys])
    Na = np.array([N[k] for k in keys])
    Ba = np.array([costs[c]["bytes_per_update"] for c, _ in keys], float)
    Fa = np.array([costs[c]["flops_per_update"] for c, _ in keys], float)
    Nr = residualise(Na, [Ba, Fa, Ta])
    planted = dict(zip(keys, sc.effect * SIGMA_J * Nr / Nr.std()))
    fail_blocks = set(rng.choice(blocks, size=sc.foreign_fail_blocks, replace=False).tolist()) if sc.foreign_fail_blocks else set()

    rows: list[dict[str, Any]] = []
    clock = [0]

    def add(**kw: Any) -> None:
        row = {k: "" for k in WINDOW_FIELDS}
        row.update(kw)
        if sc.proxy:
            row["energy_total_j"], row["label"], row["source_tag"] = "", "COMPUTATIONAL_PROXY_ONLY", "NOT_MEASURED"
        else:
            row["label"], row["source_tag"] = LABEL, TAG
        clock[0] += 1
        row["started_utc"] = (START + timedelta(seconds=7 * clock[0])).isoformat(timespec="seconds")
        rows.append(row)

    def idle(block: int, phase: str) -> None:
        wall = 10.0
        add(phase=phase, block=block, configuration="idle", wall_s=wall, cpu_s=0.01, calls=199, updates=0,
            foreign_cores=0.5, energy_total_j=IDLE_W * wall)

    for b in range(blocks):
        idle(b, "confirmatory")
        for k in range(n_ref):
            calls = 800
            add(phase="confirmatory", block=b, configuration="reference", window=k, wall_s=3.0, cpu_s=12.0, calls=calls,
                updates=0, foreign_cores=0.5,
                energy_total_j=calls * REF_J_PER_CALL * (1 + 0.02 * rng.standard_normal()) + IDLE_W * 3.0)
        for pos, i in enumerate(rng.permutation(len(confs))):
            c = ids[i]
            t = T[(c, b)]
            calls = math.ceil(6.0 / (UPDATES_PER_RUN * t))
            updates = calls * UPDATES_PER_RUN
            wall = updates * t
            for w in range(per_cell):
                e = NET_POWER_W * t + planted[(c, b)] + math.sqrt(2) * SIGMA_J * rng.standard_normal()
                energy = "" if sc.missing_energy_cell == (c, b) else e * updates + IDLE_W * wall
                add(phase="confirmatory", block=b, seed=b, order=pos, configuration=c, window=w, wall_s=wall,
                    cpu_s=4 * wall, calls=calls, updates=updates,
                    foreign_cores=3.0 if b in fail_blocks else 0.5, energy_total_j=energy)
    idle(blocks, "confirmatory")
    idle(0, "ablation")  # the trailing idle window that zero ablation blocks leave (package_compat.py)

    buf = io.StringIO(newline="")
    wr = csv.DictWriter(buf, fieldnames=WINDOW_FIELDS, lineterminator="\r\n")
    wr.writeheader()
    for r in rows:
        wr.writerow(r)
    raw = gzip.compress(buf.getvalue().encode("utf-8"), mtime=0)
    (folder / "windows.csv.gz").write_bytes(raw)

    names = []
    for c in confs:
        for b in range(blocks):
            ok = not (c["id"] == "C6" and sc.reversal_fail_seed == b)
            d = _accounting(c, b, N[(c["id"], b)], costs[c["id"]], ok)
            name = _acc_name(c, b)
            (folder / "accounting" / name).write_text(json.dumps(d, indent=2), encoding="utf-8", newline="\n")
            names.append(name)
    backend = ({"label": "COMPUTATIONAL_PROXY_ONLY", "source_tag": "NOT_MEASURED"} if sc.proxy else
               {"label": LABEL, "source_tag": TAG, "instrument": {"source_tag": TAG, "valid": True, "reasons": [],
                                                                   "idle_w": IDLE_W, "load_response_w": 60.0}})
    session = {"simulated": True, "scenario": sc.name, "started_utc": "2027-01-01T00:00:00+00:00", "config": cfg,
               "preregistration_sha256": None, "git": None, "environment": {"simulated": True}, "threads": cfg["threads"],
               "backend": backend, "raw_windows_sha256": hashlib.sha256(raw).hexdigest(),
               "accounting": {"costs": costs, "runs": names}, "finished_utc": "2027-01-01T06:00:00+00:00"}
    (folder / "session.json").write_text(json.dumps(session, indent=2, default=str), encoding="utf-8", newline="\n")
    return {"planted_partial_r_approx": sc.effect / math.sqrt(1 + sc.effect ** 2), "foreign_fail_blocks": sorted(fail_blocks)}
