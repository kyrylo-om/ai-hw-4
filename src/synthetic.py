"""Own generators of synthetic grade-5 problems for the weakest skills (bonus part).

Each generator returns (statement, answer). The wording follows the templates seen in our
train split and the number ranges observed there; the exact answer is computed here with
integer / Fraction / Decimal arithmetic and written in the canonical format. These answers are
only used to verify the teacher's solutions, never shown to the student.
"""
from __future__ import annotations

import random
from decimal import Decimal
from fractions import Fraction
from math import gcd

import pandas as pd

from .answers import canonical


def _dec(rng: random.Random, int_max: int, places: int) -> Decimal:
    """Random decimal with exactly `places` decimals (last digit non-zero)."""
    frac = rng.randrange(10 ** (places - 1), 10 ** places)
    while frac % 10 == 0:
        frac = rng.randrange(10 ** (places - 1), 10 ** places)
    return Decimal(rng.randint(0, int_max)) + Decimal(frac).scaleb(-places)


def _uk(d: Decimal) -> str:
    return format(d, "f").replace(".", ",")


def n_round(rng):
    place, word = rng.choice([(10, "десятків"), (100, "сотень"), (100, "сотень"), (1000, "тисяч")])
    digits = rng.choice([d for d in (3, 4, 4, 5, 5, 6, 6) if 10 ** (d - 1) > place])
    n = rng.randrange(10 ** (digits - 1), 10 ** digits)
    while n % place == 0:
        n = rng.randrange(10 ** (digits - 1), 10 ** digits)
    return f"Округли число {n} до {word}.", (n + place // 2) // place * place


def f_reduce(rng):
    while True:
        b = rng.randint(2, 12)
        a = rng.randint(1, b - 1)
        k = rng.randint(2, 20)
        if gcd(a, b) == 1 and b * k <= 200:
            break
    num, den = a * k, b * k
    kind = rng.randrange(3)
    if kind == 0:
        return f"Скороти дріб {num}/{den} повністю. Який чисельник має скорочений дріб?", a
    if kind == 1:
        return f"Скороти дріб {num}/{den} повністю. Який знаменник має скорочений дріб?", b
    return f"На яке найбільше число можна скоротити дріб {num}/{den}?", k


def f_mixed(rng):
    while True:
        b = rng.randint(2, 12)
        q, r = rng.randint(1, 12), rng.randint(1, b - 1)
        if gcd(r, b) == 1 and q * b + r <= 149:
            break
    a = q * b + r
    if rng.random() < 0.5:
        return f"Виділи цілу частину неправильного дробу {a}/{b}.", q
    return f"Запиши неправильний дріб {a}/{b} мішаним числом. Яка в нього дробова частина?", Fraction(r, b)


def n_divrem(rng):
    b = rng.randint(3, 12)
    a = rng.randint(34, 346)
    while a % b == 0:
        a = rng.randint(34, 346)
    if rng.random() < 0.5:
        return f"Знайди неповну частку від ділення {a} на {b}.", a // b
    return f"Знайди остачу від ділення {a} на {b}.", a % b


def u_mass(rng):
    k = rng.randrange(12)
    if k == 0:
        n = rng.randint(2, 60); return f"Переведи {n} кг у грами.", n * 1000
    if k == 1:
        n = rng.randint(2, 60); return f"Переведи {n * 1000} г у кілограми.", n
    if k == 2:
        n = rng.randint(2, 30); return f"Переведи {n * 1000} кг у тонни.", n
    if k == 3:
        n = rng.randint(10, 60); return f"Переведи {n * 100} кг у центнери.", n
    if k == 4:
        n = rng.randint(2, 60); return f"Переведи {n} т у кілограми.", n * 1000
    if k == 5:
        n = rng.randint(2, 45); return f"Переведи {n} т у центнери.", n * 10
    if k == 6:
        n = rng.randint(2, 60); return f"Переведи {n} ц у кілограми.", n * 100
    if k == 7:
        n = rng.randint(2, 45); return f"Переведи {n * 10} ц у тонни.", n
    if k == 8:
        a, b = rng.randint(2, 20), rng.randint(1, 999); return f"Запиши в грамах: {a} кг {b} г.", a * 1000 + b
    if k == 9:
        a, b = rng.randint(2, 20), rng.randint(1, 999); return f"Запиши в кілограмах: {a} т {b} кг.", a * 1000 + b
    if k == 10:
        a, b = rng.randint(2, 20), rng.randint(1, 99); return f"Запиши в кілограмах: {a} ц {b} кг.", a * 100 + b
    a, b = rng.randint(2, 20), rng.randint(1, 9)
    return f"Запиши в центнерах: {a} т {b} ц.", a * 10 + b


def p_pct(rng):
    p = rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75])
    step = 100 // gcd(p, 100)               # whole numbers that give an integer p% part
    whole = step * rng.randint(max(1, 40 // step), 780 // step)
    part = whole * p // 100
    k = rng.randrange(6)
    if k == 0:
        return f"Знайди {p}% від числа {whole}.", part
    if k == 1:
        return f"Знайди число, якщо його {p}% становлять {part}.", whole
    if k == 2:
        return f"Знижка становить {p}% від ціни, і це {part} грн. Скільки гривень коштував товар без знижки?", whole
    if k == 3:
        return f"Ціна товару {whole} грн. Знижка становить {p}% від ціни. Скільки гривень становить знижка?", part
    if k == 4:
        return f"Довжина маршруту {whole} км. Туристи вже пройшли {p}% маршруту. Скільки кілометрів вони пройшли?", part
    return f"Туристи пройшли {p}% маршруту, і це {part} км. Яка довжина всього маршруту в кілометрах?", whole


def d_mul10(rng):
    k = rng.choice([10, 100, 1000])
    if rng.random() < 0.5:
        x = _dec(rng, 999, rng.randint(1, 3))
        return f"Обчисли: {_uk(x)} × {k}", x * k
    if rng.random() < 0.3:                  # integer dividend -> answer is a fraction a/b
        n = rng.randint(10, 999)
        while n % k == 0:
            n = rng.randint(10, 999)
        return f"Обчисли: {n} : {k}", Fraction(n, k)
    x = _dec(rng, 999, rng.randint(1, 3))
    return f"Обчисли: {_uk(x)} : {k}", x / k


def eq_mul(rng):
    k = rng.randrange(4)
    if k == 0:
        a, x = rng.randint(2, 15), rng.randint(5, 35); return f"Розв'яжи рівняння: x × {a} = {a * x}", x
    if k == 1:
        a, x = rng.randint(2, 15), rng.randint(5, 35); return f"Розв'яжи рівняння: {a} × x = {a * x}", x
    if k == 2:
        a, b = rng.randint(3, 12), rng.randint(5, 30); return f"Розв'яжи рівняння: x : {a} = {b}", a * b
    x, b = rng.randint(2, 30), rng.randint(2, 11)
    return f"Розв'яжи рівняння: {x * b} : x = {b}", x


GENERATORS = {
    "N-ROUND": n_round, "F-REDUCE": f_reduce, "F-MIXED": f_mixed, "N-DIVREM": n_divrem,
    "U-MASS": u_mass, "P-PCT": p_pct, "D-MUL10": d_mul10, "EQ-MUL": eq_mul,
}


def generate_problems(skills: list[str], n_per_skill: int, exclude: set[str], seed: int = 0) -> pd.DataFrame:
    """`n_per_skill` distinct problems per skill; statements in `exclude` (existing problems) are skipped."""
    rng = random.Random(seed)
    rows, seen = [], set(exclude)
    for skill in skills:
        made, attempts = 0, 0
        while made < n_per_skill and attempts < 100 * n_per_skill:
            attempts += 1
            statement, value = GENERATORS[skill](rng)
            if statement in seen:
                continue
            seen.add(statement)
            rows.append({"id": f"syn-{len(rows):04d}", "skill": skill, "statement": statement,
                         "answer": canonical(str(value)), "typical_errors": []})
            made += 1
    return pd.DataFrame(rows)
