"""Folders of the replication code, for both layouts in which the replication folder exists.

The replication code never edits the original package. It imports it the way the original tests do: the folder
holding ``landauergap``, the folder holding ``jouleledger`` and the folder holding ``shared`` go on ``sys.path``
(``package_compat.ensure_importable``).

Two layouts are recognised from the files present, never from a folder name:

``public``
    The public repository https://github.com/dspraneeth07/Logical-Irreversibility-Training, the canonical run
    location. The repository root is the experiment root: ``src/landauergap``, ``src/jouleledger`` and ``shared/``
    sit directly below it.
``monorepo``
    The author's working copy, where the experiment folder sits two levels below the repository root, ``shared/``
    is at the repository root and ``jouleledger`` lives in the instrument study's own ``src`` folder. The gate
    wrapper refuses to launch a real attempt from this layout (``hashing.layout_refusal``).

Any other arrangement is ``unknown``; paths then resolve as in the public layout and the gate refuses.
"""
from __future__ import annotations

from pathlib import Path

REPLICATION_ROOT = Path(__file__).resolve().parent
EXPERIMENT_ROOT = REPLICATION_ROOT.parent
PUBLIC_REPOSITORY_URL = "https://github.com/dspraneeth07/Logical-Irreversibility-Training"
INSTRUMENT_STUDY_DIR = "Atlas-AGIL-I-GAI-001-joule-ledger"


def detect_layout(experiment_root: Path) -> str:
    """``public``, ``monorepo`` or ``unknown``, from where ``shared/`` and ``jouleledger`` are found."""
    root = Path(experiment_root)
    if (root / "shared" / "energy_ledger.py").is_file() and (root / "src" / "jouleledger").is_dir():
        return "public"
    repo = root.parents[1] if len(root.parents) > 1 else root
    if ((repo / "shared" / "energy_ledger.py").is_file()
            and (repo / "experiments" / INSTRUMENT_STUDY_DIR / "src" / "jouleledger").is_dir()):
        return "monorepo"
    return "unknown"


def layout_roots(experiment_root: Path, layout: str) -> tuple[Path, Path]:
    """(folder holding ``shared``, ``src`` folder holding ``jouleledger``) for a layout."""
    root = Path(experiment_root)
    if layout == "monorepo":
        repo = root.parents[1]
        return repo, repo / "experiments" / INSTRUMENT_STUDY_DIR / "src"
    return root, root / "src"


LAYOUT = detect_layout(EXPERIMENT_ROOT)
REPO_ROOT, INSTRUMENT_SRC = layout_roots(EXPERIMENT_ROOT, LAYOUT)

# Original session folders that the replication reads but never writes (preregistration, Section 11).
ORIGINAL_RESULT_FOLDERS = ("cpu-session-1", "attempt-0-sensor-refused", "attempt-1-sensor-refused")


def writes_original_results(path: Path, experiment_root: Path = EXPERIMENT_ROOT) -> bool:
    """True if ``path`` is ``results/`` itself or is, or lies inside, one of its original session folders."""
    p = Path(path).resolve()
    results = (Path(experiment_root) / "results").resolve()
    return p == results or any(p == results / name or results / name in p.parents for name in ORIGINAL_RESULT_FOLDERS)
