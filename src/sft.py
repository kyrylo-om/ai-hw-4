"""Building the supervised fine-tuning set from teacher (Qwen3) solutions."""
from __future__ import annotations

import re

import pandas as pd

from .answers import extract_code
from .prompts import build_messages

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_PYTHON_BLOCK_END = re.compile(r"```(?:python|py)[ \t]*\n.*?```", re.DOTALL | re.IGNORECASE)
_NUMBER_LITERAL = re.compile(r"""answer\s*=\s*(?:Decimal\(\s*["']-?[\d.]+["']\s*\)|-?[\d.]+)""")


def clean_tool_solution(output: str) -> str | None:
    """Teacher answer reduced to what the student should learn: short plan + one python block.

    Everything after the last python block (imagined program output, repeated explanations)
    is cut off. Returns None if there is no python block.
    """
    text = _THINK.sub("", output or "").strip()
    blocks = list(_PYTHON_BLOCK_END.finditer(text))
    if not blocks:
        return None
    return text[: blocks[-1].end()].strip()


def hardcoded_answer(output: str) -> bool:
    """True if the code computes nothing: its only statement assigns a number to `answer`,
    e.g. `answer = Decimal("9400")`. Then the model did the math in its head, not in Python."""
    code = extract_code(output) or ""
    lines = [line.strip() for line in code.splitlines()
             if line.strip() and not line.strip().startswith(("#", "from ", "import "))]
    return len(lines) == 1 and bool(_NUMBER_LITERAL.fullmatch(lines[0]))


def select_examples(scored_samples: pd.DataFrame, per_problem: int = 2, drop_hardcoded: bool = False) -> pd.DataFrame:
    """Keep correct, cleaned, de-duplicated solutions: at most `per_problem` per problem.

    `scored_samples`: rows of `evaluation.score(...)` for all teacher samples, with a `seed` column.
    `drop_hardcoded`: also drop solutions whose code only writes down the answer (see `hardcoded_answer`).
    """
    ok = scored_samples[scored_samples["correct"]].copy()
    ok["solution"] = ok["output"].map(clean_tool_solution)
    ok = ok.dropna(subset=["solution"])
    if drop_hardcoded:
        ok = ok[~ok["solution"].map(hardcoded_answer)]
    ok["_norm"] = ok["solution"].str.replace(r"\s+", " ", regex=True)
    ok = ok.drop_duplicates(["id", "_norm"]).sort_values(["id", "seed"])
    ok = ok.groupby("id", group_keys=False).head(per_problem)
    return ok.drop(columns="_norm").reset_index(drop=True)


def to_chat(row: pd.Series, strategy: str = "tool_short") -> list[dict]:
    """Training example: the student's inference prompt as the user turn, the teacher solution as the answer."""
    return build_messages(strategy, row["statement"]) + [{"role": "assistant", "content": row["solution"]}]


def model_card(base_model: str, repo: str, cfg, data_lines: list[str], accuracy: dict[str, float], n_val: int) -> str:
    """Hugging Face model card (README.md) for a LoRA adapter trained in notebooks 03/04."""
    data = "\n".join(f"- {line}" for line in data_lines)
    table = "\n".join(f"| {name} | {acc}% |" for name, acc in accuracy.items())
    return f"""---
base_model: {base_model}
library_name: peft
language: [uk]
tags: [lora, math, ukrainian]
---
# {repo.split("/")[-1]}

LoRA adapter for [{base_model}](https://huggingface.co/{base_model}) that solves Ukrainian grade-5 math word
problems by writing a short plan and a Python block that computes `answer` (the code is executed to get the result).
Homework 4 of the UCU Artificial Intelligence 2026 course.

## Training data
{data}
- Input format: `Розв'яжи задачу з математики для 5 класу за допомогою Python.\\n\\nЗадача: <problem>`

## Training setup
LoRA r={cfg.lora_r}, alpha={cfg.lora_alpha}, dropout={cfg.lora_dropout} on all attention and MLP projections of the language
model; {cfg.epochs} epochs, AdamW lr={cfg.lr} with warmup + cosine decay, effective batch {cfg.batch_size * cfg.grad_accum},
bf16, loss on the solution tokens only.

## Validation accuracy ({n_val} held-out problems of `train.csv`)
| model | accuracy |
|---|---|
{table}

All rows: llama.cpp, GGUF Q8_0 base model (fine-tuned rows: + this adapter in f16, applied at runtime), greedy decoding.
"""
