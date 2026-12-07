"""Running a strategy over a dataframe (with on-disk caching), scoring, and error categories."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from .answers import canonical, extract_answers, numeric_value
from .prompts import MAX_TOKENS, build_messages


def run_strategy(backend, df: pd.DataFrame, strategy: str, out_path: Path, overwrite: bool = False,
                 temperature: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Generate raw outputs for every row of `df` and cache them to `out_path` (JSONL).

    If the file exists (and covers the same ids), it is loaded instead of re-generating,
    so a notebook can be re-run without the GPU. Answers are extracted later, in `score`.
    """
    out_path = Path(out_path)
    if out_path.exists() and not overwrite:
        cached = pd.read_json(out_path, lines=True, dtype={"id": str})
        if set(cached["id"]) == set(df["id"]):
            return cached
    messages = [build_messages(strategy, s) for s in df["statement"]]
    start = time.time()
    outputs = backend.generate(messages, max_tokens=MAX_TOKENS[strategy], temperature=temperature, seed=seed)
    elapsed = time.time() - start
    result = pd.DataFrame({"id": df["id"].values, "output": outputs})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_json(out_path, orient="records", lines=True, force_ascii=False)
    meta = {"strategy": strategy, "rows": len(df), "seconds": round(elapsed, 1), "temperature": temperature, "seed": seed}
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return result


def generation_seconds(out_path: Path) -> float | None:
    meta = Path(out_path).with_suffix(".meta.json")
    return json.loads(meta.read_text(encoding="utf-8"))["seconds"] if meta.exists() else None


def error_category(pred: str | None, gold: str, typical_errors: list[dict], error: str | None) -> str:
    """correct / no_answer / code_error / format / typical:<id> / other_wrong."""
    pred = None if pd.isna(pred) else pred
    error = None if pd.isna(error) else error
    if pred is not None and pred == canonical(gold):
        return "correct"
    if pred is None:
        return "code_error" if error and error not in ("no_answer", "no_code") else "no_answer"
    if numeric_value(pred) == numeric_value(gold):
        return "format"  # right number, wrong form (e.g. 13.8 instead of 69/5)
    for te in typical_errors or []:
        if canonical(te.get("value")) == pred:
            return f"typical:{te.get('id')}"
    return "other_wrong"


def score(generations: pd.DataFrame, reference: pd.DataFrame, strategy: str) -> pd.DataFrame:
    """Join outputs with the reference rows, extract answers and label each row."""
    df = reference.merge(generations, on="id", how="left", validate="one_to_one")
    extracted = extract_answers(df["output"].fillna("").tolist(), strategy)
    df["pred"] = [p for p, _ in extracted]
    df["error"] = [e for _, e in extracted]
    if "answer" in df:
        df["category"] = [
            error_category(p, g, t, e)
            for p, g, t, e in zip(df["pred"], df["answer"], df["typical_errors"], df["error"])
        ]
        df["correct"] = df["category"].eq("correct")
    return df


def per_skill_accuracy(scored: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rows: skills, columns: run names; values: accuracy in %."""
    table = pd.DataFrame({name: d.groupby("skill")["correct"].mean() * 100 for name, d in scored.items()})
    return table.round(1)
