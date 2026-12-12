"""Locate study outputs while preserving access to archived token caches."""
import hashlib
from pathlib import Path
from tempfile import mkdtemp


RUNS = Path(__file__).resolve().parents[1] / "runs"


def study_dir(name, runs=RUNS):
    legacy = {
        "view_selection": "mini-poc",
        "restoration": "rigcompiler_phase2/t08-t12",
        "early_exit": "phase3_anytime/t17-t21",
    }
    current = runs / name
    archived = runs / legacy[name]
    if not current.exists() and archived.is_dir():
        return archived
    return current


def prefix_input(root, name):
    """Read archived prefix tables, without combining two generations of raw inputs."""
    current = root / name
    if current.exists() or (root / "prefix_records.csv").exists():
        return current
    if (root / "t17_prefix_records.csv").is_file():
        if name in {"prefix_records.csv", "prefix_eval.csv", "candidates.npz",
                    "offline_ground_truth.json", "status.json"}:
            return root / ("t17_" + name)
        if name == "policy_exit_frames.csv":
            return root / ("t20_" + name)
    return current


def reference_inputs(root, protocol):
    """Fingerprint the scoring protocol and the exact files used for the probe."""
    inputs = (root / "provenance.json", prefix_input(root, "candidates.npz"),
              prefix_input(root, "prefix_records.csv"))
    return {"protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest(),
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}}


def verify_reference_inputs(root, protocol, recorded):
    current = reference_inputs(root, protocol)
    if recorded.get("protocol_sha256") != current["protocol_sha256"]:
        raise ValueError("The experiment protocol differs from the one used for these decisions. "
                         "Use the matching revision or repeat the reference run in a fresh directory.")
    if recorded.get("source_sha256") != current["source_sha256"]:
        raise ValueError("The prefix files differ from the ones used for these decisions.")


def new_output(output, runs, prefix):
    """Use a requested fresh directory or allocate one for an interactive run."""
    if output is None:
        runs.mkdir(parents=True, exist_ok=True)
        return Path(mkdtemp(prefix=prefix, dir=runs))
    output.mkdir(parents=True, exist_ok=False)
    return output
