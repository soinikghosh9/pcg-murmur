from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
FEAT = DATA / "feat"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
SCORER = ROOT / "third_party" / "evaluation-2022"

FS = 4000                     # CirCor sampling rate (checked against every .hea in prepare.py)
MURMUR = ["Present", "Unknown", "Absent"]   # order used by the official scorer
LOCS = ["AV", "PV", "TV", "MV", "Phc"]


def raw_dir() -> Path:
    hits = sorted(RAW.glob("**/training_data.csv"))
    if not hits:
        raise FileNotFoundError("CirCor not found under data/raw; run prepare.py after downloading")
    return hits[0].parent
