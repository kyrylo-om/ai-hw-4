"""Prompt templates for the three prompting strategies: zero-shot, chain-of-thought, tool use."""
from __future__ import annotations

# Output-format instructions shared by all strategies. The decimal-vs-fraction rule
# was checked on train.csv: every non-integer answer is a decimal iff the statement
# contains a decimal number, otherwise it is an irreducible fraction a/b.
# v1 of these rules contained sample numbers (1220, 17.7, 9/10); in zero-shot the models
# copied them as the answer (56 of Gemma's and 94 of MamayLM's 382 validation answers),
# so the rules are now stated without concrete numbers.
FORMAT_RULES = (
    "Вимоги до відповіді: одне число без одиниць вимірювання.\n"
    "- Ціле число пиши без пробілів між цифрами.\n"
    "- Десятковий дріб пиши з крапкою (не комою) і без зайвих нулів у кінці.\n"
    "- Звичайний дріб пиши у вигляді a/b і скорочуй повністю.\n"
    "- Якщо в умові є десяткові дроби, а відповідь не ціла, запиши її десятковим дробом. "
    "Якщо в умові десяткових дробів немає, а відповідь не ціла, запиши її звичайним дробом a/b."
)

# General grade-5 terms and facts the models got wrong on validation with prompt v1
# (integer quotient computed as a decimal, rounding to the wrong place, "x : 11 = 23"
# solved as 23 / 11, percent-of-whole, unit ratios, answering a different quantity).
# Textbook knowledge only: nothing here is specific to a single problem.
GLOSSARY = (
    "Довідка (терміни 5 класу):\n"
    "- Знак «:» означає ділення. У рівнянні x : a = b невідоме ділене: x = b · a. "
    "У рівнянні a : x = b невідомий дільник: x = a : b.\n"
    "- Ділення з остачею a на b: неповна частка — ціла частина від ділення (a // b), остача — a % b.\n"
    "- Округлення до десятків, сотень, тисяч: дивимося на першу цифру праворуч від цього розряду. "
    "Якщо вона 0–4, розряд не змінюється, якщо 5–9 — збільшується на 1; усі цифри праворуч замінюємо нулями. "
    "Результат — близьке до початкового число, а не кількість десятків, сотень чи тисяч.\n"
    "- Скоротити дріб: поділити чисельник і знаменник на їхній НСД. "
    "«На яке найбільше число можна скоротити дріб» — це НСД чисельника і знаменника.\n"
    "- Неправильний дріб a/b як мішане число: ціла частина — a // b, дробова частина — звичайний дріб (a % b)/b.\n"
    "- p% від числа n дорівнює n · p / 100. Якщо p% числа становлять a, то все число дорівнює a · 100 / p.\n"
    "- Одиниці: 1 км = 1000 м; 1 м = 10 дм = 100 см = 1000 мм; 1 дм = 10 см; 1 см = 10 мм; "
    "1 т = 10 ц = 1000 кг; 1 ц = 100 кг; 1 кг = 1000 г; 1 доба = 24 год; 1 год = 60 хв; 1 хв = 60 с.\n"
    "- Відповідай саме на запитання задачі (наприклад, лише знаменник, лише цілу частину або лише остачу)."
)

ZERO_SHOT = (
    "Розв'яжи задачу з математики для 5 класу.\n\n"
    "Задача: {statement}\n\n"
    f"{GLOSSARY}\n\n"
    f"{FORMAT_RULES}\n\n"
    "Не пиши пояснень. Дай лише відповідь у форматі:\n"
    "Відповідь: <число>"
)

CHAIN_OF_THOUGHT = (
    "Розв'яжи задачу з математики для 5 класу.\n\n"
    "Задача: {statement}\n\n"
    f"{GLOSSARY}\n\n"
    "Розв'язуй покроково: запиши кожну дію та її результат. "
    "Обчислення з багатоцифровими числами та десятковими дробами виконуй уважно, по розрядах, і перевіряй.\n\n"
    f"{FORMAT_RULES}\n\n"
    "Наприкінці напиши окремим рядком:\n"
    "Відповідь: <число>"
)

TOOL_USE = (
    "Розв'яжи задачу з математики для 5 класу за допомогою Python.\n\n"
    "Задача: {statement}\n\n"
    f"{GLOSSARY}\n\n"
    "Спочатку коротко (1–3 речення) опиши, що треба обчислити. "
    "Потім напиши один блок коду ```python```, який обчислює відповідь і записує її у змінну answer.\n"
    "Правила для коду:\n"
    "- модулі math, fractions.Fraction і decimal.Decimal уже імпортовані;\n"
    "- десяткові дроби записуй як Decimal(\"8.586\"), звичайні дроби — як Fraction(3, 4);\n"
    "- якщо в умові немає десяткових дробів, ділення роби через Fraction або //, а не через /;\n"
    "- не використовуй round(): він округлює половини до парного числа;\n"
    "- answer має бути числом (int, Decimal або Fraction) без одиниць вимірювання;\n"
    "- не використовуй input().\n\n"
    f"{FORMAT_RULES}"
)

# Short prompt for fine-tuned students: the solution format (plan + python block with `answer`)
# and the domain knowledge are learned from the SFT data, so the long instructions are dropped.
TOOL_SHORT = (
    "Розв'яжи задачу з математики для 5 класу за допомогою Python.\n\n"
    "Задача: {statement}"
)

TEMPLATES = {"zero_shot": ZERO_SHOT, "cot": CHAIN_OF_THOUGHT, "tool": TOOL_USE, "tool_short": TOOL_SHORT}

# Generation budget per strategy (new tokens).
MAX_TOKENS = {"zero_shot": 64, "cot": 1024, "tool": 512, "tool_short": 512}


def build_messages(strategy: str, statement: str) -> list[dict]:
    """Single user turn: Gemma 3 has no separate system role."""
    return [{"role": "user", "content": TEMPLATES[strategy].format(statement=statement)}]
