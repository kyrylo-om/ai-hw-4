"""Data loading and the fixed validation split."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SPLIT_PATH = ROOT / "splits" / "val_ids.csv"
RESULTS_DIR = ROOT / "results"
SUBMISSIONS_DIR = ROOT / "submissions"
IMAGES_DIR = ROOT / "images"

COMPETITION = "ukrainian-school-math-slm-hw4-ucu-ai-2026"


def _read(name: str) -> pd.DataFrame:
    path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the data first:\n"
            f"  kaggle competitions download -c {COMPETITION} -p data && unzip data/{COMPETITION}.zip -d data"
        )
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_train() -> pd.DataFrame:
    df = _read("train.csv")
    df["typical_errors"] = df["typical_errors"].map(json.loads)
    df["hints"] = df["hints"].map(json.loads)
    df["steps"] = df["steps"].map(json.loads)
    return df


def load_test() -> pd.DataFrame:
    return _read("test.csv")


def load_sample_submission() -> pd.DataFrame:
    return _read("sample_submission.csv")


def train_val_split(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train_part, val_part) using the fixed ids in splits/val_ids.csv.

    The split is a 25% sample stratified by skill (random_state=42) and must never
    be regenerated: every experiment is compared on exactly these rows.
    """
    val_ids = set(pd.read_csv(SPLIT_PATH, dtype=str)["id"])
    is_val = train["id"].isin(val_ids)
    return train[~is_val].reset_index(drop=True), train[is_val].reset_index(drop=True)


def save_submission(test: pd.DataFrame, preds: pd.Series, name: str) -> Path:
    """Write a Kaggle submission aligned to sample_submission order. `preds` is indexed by id."""
    sample = load_sample_submission()
    sub = pd.DataFrame({"id": sample["id"], "answer": sample["id"].map(preds)})
    sub["answer"] = sub["answer"].fillna("0").replace("", "0")
    assert len(sub) == len(test) == sub["id"].nunique(), "submission must contain every test id once"
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = SUBMISSIONS_DIR / f"{name}.csv"
    sub.to_csv(path, index=False)
    return path
