"""Prompt templates for the three prompting strategies: zero-shot, chain-of-thought, tool use."""
from __future__ import annotations

# Output-format instructions shared by all strategies. The decimal-vs-fraction rule
# was checked on train.csv: every non-integer answer is a decimal iff the statement
# contains a decimal number, otherwise it is an irreducible fraction a/b.
FORMAT_RULES = (
    "Вимоги до відповіді: одне число без одиниць вимірювання.\n"
    "- Ціле число пиши без пробілів: 1220.\n"
    "- Десятковий дріб пиши з крапкою і без зайвих нулів у кінці: 17.7.\n"
    "- Звичайний дріб пиши у вигляді a/b і скорочуй повністю: 9/10.\n"
    "- Якщо в умові є десяткові дроби, а відповідь не ціла, запиши її десятковим дробом. "
    "Якщо в умові десяткових дробів немає, а відповідь не ціла, запиши її звичайним дробом a/b."
)

ZERO_SHOT = (
    "Розв'яжи задачу з математики для 5 класу.\n\n"
    "Задача: {statement}\n\n"
    f"{FORMAT_RULES}\n\n"
    "Не пиши пояснень. Дай лише відповідь у форматі:\n"
    "Відповідь: <число>"
)

CHAIN_OF_THOUGHT = (
    "Розв'яжи задачу з математики для 5 класу.\n\n"
    "Задача: {statement}\n\n"
    "Розв'язуй покроково: запиши кожну дію та її результат. "
    "Обчислення з багатоцифровими числами та десятковими дробами виконуй уважно, по розрядах, і перевіряй.\n\n"
    f"{FORMAT_RULES}\n\n"
    "Наприкінці напиши окремим рядком:\n"
    "Відповідь: <число>"
)

TOOL_USE = (
    "Розв'яжи задачу з математики для 5 класу за допомогою Python.\n\n"
    "Задача: {statement}\n\n"
    "Спочатку коротко (1–3 речення) опиши, що треба обчислити. "
    "Потім напиши один блок коду ```python```, який обчислює відповідь і записує її у змінну answer.\n"
    "Правила для коду:\n"
    "- модулі math, fractions.Fraction і decimal.Decimal уже імпортовані;\n"
    "- десяткові дроби записуй як Decimal(\"8.586\"), звичайні дроби — як Fraction(3, 4);\n"
    "- answer має бути числом (int, Decimal або Fraction) без одиниць вимірювання;\n"
    "- не використовуй input().\n\n"
    f"{FORMAT_RULES}"
)

TEMPLATES = {"zero_shot": ZERO_SHOT, "cot": CHAIN_OF_THOUGHT, "tool": TOOL_USE}

# Generation budget per strategy (new tokens).
MAX_TOKENS = {"zero_shot": 64, "cot": 1024, "tool": 512}


def build_messages(strategy: str, statement: str) -> list[dict]:
    """Single user turn: Gemma 3 has no separate system role."""
    return [{"role": "user", "content": TEMPLATES[strategy].format(statement=statement)}]
