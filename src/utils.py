from pathlib import Path
import json
import numpy as np
import random
from typing import Any, Dict
from joblib import dump, load

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

for p in [DATA_RAW, DATA_PROCESSED, MODELS_DIR, REPORTS_DIR, FIG_DIR]:
    p.mkdir(parents=True, exist_ok=True)

def save_json(d: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)

def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_artifact(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dump(obj, path)

def load_artifact(path: Path) -> Any:
    return load(path)

_rng = None

def set_seed(seed: int = 42):
    global _rng
    _rng = np.random.default_rng(seed)
    random.seed(seed)
    return _rng