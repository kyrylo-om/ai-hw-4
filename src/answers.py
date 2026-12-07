"""Answer extraction from model output, execution of model-written code, and canonical formatting.

Nothing here computes an answer from the problem statement: these functions only read
the number the model wrote (or the value its code produced) and rewrite it in the
competition's canonical format.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
from fractions import Fraction

# ---------------------------------------------------------------- canonical format

_SPACES = re.compile(r"[\s\u00a0\u202f\u2009']")


def canonical(text: str | None) -> str | None:
    """Rewrite a number as the competition expects: 1220, 17.7, 9/10 (lowest terms).

    Returns None if `text` is not a number.
    """
    if text is None:
        return None
    s = _SPACES.sub("", str(text)).replace("\u2212", "-").replace(",", ".").rstrip(".")
    try:
        if "/" in s:
            num, den = s.split("/", 1)
            value = Fraction(Decimal(num)) / Fraction(Decimal(den))
            if value.denominator == 1:
                return str(value.numerator)
            return f"{value.numerator}/{value.denominator}"
        value = Decimal(s)
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None
    if not value.is_finite():
        return None
    if value == value.to_integral_value():
        return str(int(value))
    return format(value.normalize(), "f")


def numeric_value(text: str | None) -> Fraction | None:
    """Exact value of a canonical answer (used to tell format errors from wrong numbers)."""
    c = canonical(text)
    if c is None:
        return None
    if "/" in c:
        num, den = c.split("/")
        return Fraction(int(num), int(den))
    return Fraction(Decimal(c))


# ---------------------------------------------------------------- text answers

_ANSWER_MARKER = re.compile(r"в[іi]дпов[іi]дь", re.IGNORECASE)
_NUM = r"-?\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?"
_FRACTION = re.compile(rf"({_NUM})\s*/\s*({_NUM})")
_NUMBER = re.compile(_NUM)
_LATEX_FRAC = re.compile(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}")


def _clean(text: str) -> str:
    text = _LATEX_FRAC.sub(r"\1/\2", text)
    text = text.replace("\u2212", "-").replace("÷", "/")
    return re.sub(r"[*$\\()\[\]{}]", " ", text)


def _first_number(snippet: str) -> str | None:
    frac, num = _FRACTION.search(snippet), _NUMBER.search(snippet)
    if frac and (num is None or frac.start() <= num.start()):
        return f"{frac.group(1)}/{frac.group(2)}"
    return num.group(0) if num else None


def _last_number(text: str) -> str | None:
    matches = list(_FRACTION.finditer(text)) + list(_NUMBER.finditer(text))
    if not matches:
        return None
    last = max(matches, key=lambda m: (m.end(), -m.start()))
    return f"{last.group(1)}/{last.group(2)}" if last.re is _FRACTION else last.group(0)


def extract_text_answer(output: str) -> str | None:
    """Number after the last 'Відповідь:' marker; falls back to the last number in the text."""
    text = _clean(output or "")
    markers = list(_ANSWER_MARKER.finditer(text))
    if markers:
        snippet = text[markers[-1].end():][:120]
        first_line = snippet.strip().split("\n", 1)[0]
        if "=" in first_line:  # "Відповідь: 61 - 16 = 45" -> take the result after the last '='
            snippet = first_line.rsplit("=", 1)[1]
        found = _first_number(snippet)
        if found is not None:
            return canonical(found)
    return canonical(_last_number(text))


# ---------------------------------------------------------------- tool use (model-written Python)

_CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)

# Runs in a separate, isolated interpreter. The model's code is read from stdin.
_RUNNER = r"""
import contextlib, io, json, math, sys
from decimal import Decimal
from fractions import Fraction
code = sys.stdin.buffer.read().decode("utf-8")  # bytes: the Windows pipe encoding is not UTF-8
env = {"math": math, "Decimal": Decimal, "Fraction": Fraction, "__name__": "__main__"}
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        exec(compile(code, "<model>", "exec"), env)
except BaseException as e:
    print(json.dumps({"error": f"{type(e).__name__}: {e}"[:300]}))
    sys.exit(0)
ans = env.get("answer")
if isinstance(ans, bool) or ans is None:
    out = {"stdout": buf.getvalue()[-200:]}
elif isinstance(ans, Fraction):
    out = {"value": f"{ans.numerator}/{ans.denominator}"}
elif isinstance(ans, Decimal):
    out = {"value": format(round(ans, 10), "f")}  # same 10-place rounding as floats (Decimal(61.35) noise)
elif isinstance(ans, float):
    out = {"value": repr(round(ans, 10))}
elif isinstance(ans, int):
    out = {"value": str(ans)}
else:
    out = {"value": str(ans)}
print(json.dumps(out))
"""


_PYTHON_BLOCK = re.compile(r"```(?:python|py)[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code(output: str) -> str | None:
    """Last ```python block. Untagged blocks are only a fallback: models often add an
    imagined "output" block (```\\n600.0\\n```) after the code."""
    blocks = _PYTHON_BLOCK.findall(output or "") or _CODE_BLOCK.findall(output or "")
    return blocks[-1] if blocks else None


def run_code(code: str | None, timeout: float = 10.0) -> tuple[str | None, str | None]:
    """Execute model code in a subprocess. Returns (canonical answer, error message)."""
    if not code:
        return None, "no_code"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", "-c", _RUNNER],
            input=code.encode("utf-8"), capture_output=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None, "timeout"
    try:
        result = json.loads(proc.stdout.decode("utf-8", errors="replace").strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return None, f"runner_failed: {proc.stderr.decode('utf-8', errors='replace')[-200:]}"
    if "error" in result:
        return None, result["error"]
    if "value" in result:
        value = canonical(result["value"])
        return value, None if value is not None else f"not_a_number: {result['value'][:50]}"
    # No `answer` variable: accept a number printed on the last line.
    lines = (result.get("stdout") or "").strip().splitlines()
    printed = canonical(lines[-1]) if lines else None
    return printed, None if printed is not None else "no_answer_variable"


def extract_tool_answer(output: str) -> tuple[str | None, str | None]:
    """Run the model's code; if there is no code block, read a written 'Відповідь:' instead."""
    code = extract_code(output)
    if code is None:
        written = extract_text_answer(output)
        return written, None if written is not None else "no_code"
    return run_code(code)


def extract_answers(outputs: list[str], strategy: str, workers: int = 8) -> list[tuple[str | None, str | None]]:
    """(prediction, error) for each output. Tool-use code runs in parallel subprocesses."""
    if strategy.startswith("tool"):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(extract_tool_answer, outputs))
    return [(a, None if a is not None else "no_answer") for a in map(extract_text_answer, outputs)]
