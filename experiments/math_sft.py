"""Generate a SymPy-verified bilingual math dataset and train a <=100M SHRF Math model."""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import math
import os
import random
import re
import time
from fractions import Fraction
from pathlib import Path

import sympy as sp
import torch

from shrf import SHRFForCausalLM, SHRFUniversalConfig, UniversalTokenizer, fast_mode
from shrf._stream import defer_aux_free_updates
from shrf.decoder import omega_v2_defaults
from shrf.integration import optimizer_param_groups

X = sp.Symbol("x", real=True)
Y = sp.Symbol("y", real=True)

MATH_VOCAB_TOKENS = [
    "<|im_start|>",
    "<|im_end|>",
    "user\n",
    "assistant\n",
    "system\n",
    "Ответ: ",
    "Answer: ",
    "Вычисли: ",
    "Умножь: ",
    "Вычисли дробь: ",
    "Реши уравнение: ",
    "Реши систему: ",
    "Реши неравенство: ",
    "Найди значение функции: ",
    "Найди производную: ",
    "Вычисли интеграл: ",
    "Вычисли определённый интеграл: ",
    "Compute: ",
    "Multiply: ",
    "Simplify fraction: ",
    "Solve equation: ",
    "Solve inequality: ",
    "Differentiate: ",
    "Integrate: ",
    "Definite integral: ",
    "при x = ",
    "at x = ",
    "нет решений",
    "no solution",
    "все действительные числа",
    "all real numbers",
    "**",
    "sqrt(",
    "sin(",
    "cos(",
    "exp(",
    "log(",
    "dx",
    " + C",
    " <= ",
    " >= ",
    " != ",
    " = ",
    " + ",
    " - ",
    " * ",
    " / ",
    " => ",
    " or ",
    " and ",
    "Дискриминант D = ",
    "Знаменатель ",
    "числитель ",
    "НОД(",
    "сокращаем до ",
    "остаток ",
    "правило: ",
    "корни ",
    "парабола ветвями вверх",
    "Первообразная F(x) = ",
    "Antiderivative F(x) = ",
    "F(b) - F(a) = ",
]


def build_math_tokenizer() -> UniversalTokenizer:
    """Create a byte-fallback tokenizer that strictly keeps digits 0-9 as single tokens."""
    return UniversalTokenizer(
        MATH_VOCAB_TOKENS,
        bos_token="<|startoftext|>",
        eos_token="<|im_end|>",
        pad_token="<|pad|>",
    )


def _fmt_expr(expr: sp.Expr) -> str:
    return sp.sstr(sp.simplify(expr))


def _place_parts(n: int) -> list[int]:
    """Split positive integer into non-zero place-value components (e.g. 162 -> [100, 60, 2])."""
    parts: list[int] = []
    place = 1
    while n > 0:
        d = (n % 10) * place
        if d:
            parts.append(d)
        n //= 10
        place *= 10
    parts.reverse()
    return parts or [0]


def _mul_place_trace(a: int, factor: int) -> tuple[str, int]:
    """Expand a * factor via place-value parts so every sub-product is 1-digit x 1-digit."""
    parts = _place_parts(a)
    if len(parts) == 1:
        return f"{a}*{factor} = {a * factor}", a * factor
    sub = [p * factor for p in parts]
    expr = " + ".join(f"{p}*{factor}" for p in parts)
    vals = " + ".join(str(v) for v in sub)
    return f"({expr}) = {vals} = {a * factor}", a * factor


def _gen_multiplication(rng: random.Random) -> tuple[str, str, str]:
    mode = rng.choice(["mul_small", "mul_med", "divmod"])
    if mode == "mul_small":
        a = rng.randint(2, 99)
        b = rng.randint(2, 99)
        ans = a * b
        b_parts = _place_parts(b)
        if len(b_parts) == 2:
            t1, p1 = _mul_place_trace(a, b_parts[0])
            t2, p2 = _mul_place_trace(a, b_parts[1])
            cot = f"Шаг 1: {t1}\nШаг 2: {t2}\nШаг 3: {p1} + {p2} = {ans}"
        else:
            t1, _ = _mul_place_trace(a, b)
            cot = f"Шаг 1: {t1}"
        prompt = rng.choice([f"Умножь: {a} * {b}", f"Вычисли: {a} * {b}", f"Multiply: {a} * {b}"])
        lo, hi = (a, b) if a <= b else (b, a)
        return f"mul:{lo}*{hi}", prompt, f"{cot}\nОтвет: {ans}"
    if mode == "mul_med":
        a = rng.randint(100, 999)
        b = rng.randint(10, 99)
        ans = a * b
        b_parts = _place_parts(b)
        if len(b_parts) == 2:
            t1, p1 = _mul_place_trace(a, b_parts[0])
            t2, p2 = _mul_place_trace(a, b_parts[1])
            cot = f"Шаг 1: {t1}\nШаг 2: {t2}\nШаг 3: {p1} + {p2} = {ans}"
        else:
            t1, _ = _mul_place_trace(a, b)
            cot = f"Шаг 1: {t1}"
        prompt = rng.choice([f"Вычисли: {a} * {b}", f"Multiply: {a} * {b}"])
        lo, hi = (a, b) if a <= b else (b, a)
        return f"mul:{lo}*{hi}", prompt, f"{cot}\nОтвет: {ans}"
    b = rng.randint(2, 29)
    q = rng.randint(2, 99)
    a = b * q
    q_tens = (q // 10) * 10
    q_ones = q % 10
    if q_tens > 0 and q_ones > 0:
        r_rem = a - b * q_tens
        cot = f"Шаг 1: {b} * {q_tens} = {b * q_tens}, остаток {a} - {b * q_tens} = {r_rem}\nШаг 2: {b} * {q_ones} = {b * q_ones} => {q_tens} + {q_ones} = {q}"
    else:
        cot = f"Шаг 1: {b} * {q} = {a}"
    prompt = rng.choice([f"Вычисли: {a} / {b}", f"Compute: {a} / {b}"])
    return f"div:{a}/{b}", prompt, f"{cot}\nОтвет: {q}"


def _gen_fractions(rng: random.Random) -> tuple[str, str, str]:
    d1 = rng.randint(2, 12)
    d2 = rng.randint(2, 12)
    n1 = rng.choice([-1, 1]) * rng.randint(1, 11)
    n2 = rng.randint(1, 11)
    f1 = Fraction(n1, d1)
    f2 = Fraction(n2, d2)
    op = rng.choice(["+", "-", "*", "/"])
    if op in ("+", "-"):
        res = f1 + f2 if op == "+" else f1 - f2
        lcm = math.lcm(f1.denominator, f2.denominator)
        m1 = lcm // f1.denominator
        m2 = lcm // f2.denominator
        p1 = f1.numerator * m1
        p2 = f2.numerator * m2
        raw_num = p1 + p2 if op == "+" else p1 - p2
        g = math.gcd(abs(raw_num), lcm)
        step1 = f"Шаг 1: Знаменатель {lcm}, числитель {f1.numerator}*{m1} {op} {f2.numerator}*{m2} = {p1} {op} {p2} = {raw_num}"
        if raw_num == 0:
            cot = f"{step1}\nШаг 2: 0/{lcm} = 0"
        elif g > 1:
            cot = f"{step1}\nШаг 2: НОД({abs(raw_num)}, {lcm}) = {g}; сокращаем до {res}"
        else:
            cot = f"{step1}\nШаг 2: {raw_num}/{lcm} = {res}"
    elif op == "*":
        res = f1 * f2
        raw_n = f1.numerator * f2.numerator
        raw_d = f1.denominator * f2.denominator
        g = math.gcd(abs(raw_n), raw_d)
        step1 = f"Шаг 1: ({f1.numerator}*{f2.numerator})/({f1.denominator}*{f2.denominator}) = {raw_n}/{raw_d}"
        cot = f"{step1}\nШаг 2: НОД({abs(raw_n)}, {raw_d}) = {g}; сокращаем до {res}" if g > 1 else f"{step1}\nШаг 2: сокращаем до {res}"
    else:
        res = f1 / f2
        raw_n = f1.numerator * f2.denominator
        raw_d = f1.denominator * f2.numerator
        g = math.gcd(abs(raw_n), abs(raw_d))
        step1 = f"Шаг 1: ({f1}) * ({f2.denominator}/{f2.numerator}) = {raw_n}/{raw_d}"
        cot = f"{step1}\nШаг 2: НОД({abs(raw_n)}, {abs(raw_d)}) = {g}; сокращаем до {res}"
    expr_str = f"({f1}) {op} ({f2})"
    prompt = rng.choice([f"Вычисли дробь: {expr_str}", f"Simplify fraction: {expr_str}"])
    if op in ("+", "*"):
        lo, hi = (f1, f2) if f1 <= f2 else (f2, f1)
        sig = f"frac:{lo}{op}{hi}"
    else:
        sig = f"frac:{f1}{op}{f2}"
    return sig, prompt, f"{cot}\nОтвет: {res}"


def _gen_equations(rng: random.Random) -> tuple[str, str, str]:
    kind = rng.choice(["linear", "quadratic", "system"])
    if kind == "linear":
        x0 = rng.randint(-12, 12)
        a = rng.choice([-7, -5, -4, -3, -2, 2, 3, 4, 5, 6, 7])
        c = rng.choice([-4, -3, -2, -1, 0, 1, 2, 3])
        if a == c:
            a += 1
        b = rng.randint(-15, 15)
        d = (a - c) * x0 + b
        lhs = sp.expand(a * X + b)
        rhs = sp.expand(c * X + d)
        diff_coef = a - c
        rhs_const = d - b
        cot = (
            f"Шаг 1: ({a} - ({c}))*x = {d} - ({b}) => ({diff_coef})*x = {rhs_const}\n"
            f"Шаг 2: x = {rhs_const} / ({diff_coef}) = {x0}"
        )
        eq_s = f"{sp.sstr(lhs)} = {sp.sstr(rhs)}"
        prompt = rng.choice([f"Реши уравнение: {eq_s}", f"Solve equation: {eq_s}"])
        return f"lin_eq:{eq_s}", prompt, f"{cot}\nОтвет: x = {x0}"

    if kind == "quadratic":
        r1 = rng.randint(-8, 8)
        r2 = rng.randint(-8, 8)
        a = rng.choice([1, 1, 1, 2, -1])
        poly = sp.expand(a * (X - r1) * (X - r2))
        ca = int(poly.coeff(X, 2))
        cb = int(poly.coeff(X, 1))
        cc = int(poly.coeff(X, 0))
        b2 = cb * cb
        ac4 = 4 * ca * cc
        disc = b2 - ac4
        sqrt_disc = int(math.isqrt(disc))
        roots = sorted({r1, r2})
        ans_str = ", ".join(str(r) for r in roots)
        denom = 2 * ca
        if sqrt_disc == 0:
            step2 = f"Шаг 2: корень x = {-cb} / ({denom}) = {roots[0]}"
        else:
            x_a = (-cb - sqrt_disc) // denom
            x_b = (-cb + sqrt_disc) // denom
            step2 = (
                f"Шаг 2: x1 = ({-cb} - {sqrt_disc})/({denom}) = {x_a}; "
                f"x2 = ({-cb} + {sqrt_disc})/({denom}) = {x_b} => {ans_str}"
            )
        cot = (
            f"Шаг 1: Дискриминант D = ({cb})^2 - 4*({ca})*({cc}) = {b2} - ({ac4}) = {disc}, sqrt(D) = {sqrt_disc}\n"
            f"{step2}"
        )
        eq_s = f"{sp.sstr(poly)} = 0"
        prompt = rng.choice([f"Реши уравнение: {eq_s}", f"Solve equation: {eq_s}"])
        g_poly = math.gcd(math.gcd(abs(ca), abs(cb)), abs(cc)) or 1
        sign = -1 if ca < 0 else 1
        pca, pcb, pcc = sign * (ca // g_poly), sign * (cb // g_poly), sign * (cc // g_poly)
        return f"quad_eq:{pca},{pcb},{pcc}", prompt, f"{cot}\nОтвет: x = {ans_str}"

    x0 = rng.randint(-6, 6)
    y0 = rng.randint(-6, 6)
    a1, b1 = rng.choice([1, 2, 3, -1, -2]), rng.choice([1, 2, -1, -2])
    a2, b2 = rng.choice([1, 2, -1, -3]), rng.choice([1, 2, 3, -1])
    while a1 * b2 - a2 * b1 == 0:
        b2 += 1
    c1 = a1 * x0 + b1 * y0
    c2 = a2 * x0 + b2 * y0
    p_ad, p_bc = a1 * b2, a2 * b1
    det = p_ad - p_bc
    dx1, dx2 = c1 * b2, c2 * b1
    dx = dx1 - dx2
    dy1, dy2 = a1 * c2, a2 * c1
    dy = dy1 - dy2
    e1 = f"{sp.sstr(a1 * X + b1 * Y)} = {c1}"
    e2 = f"{sp.sstr(a2 * X + b2 * Y)} = {c2}"
    cot = (
        f"Шаг 1: det = ({a1})*({b2}) - ({a2})*({b1}) = {p_ad} - ({p_bc}) = {det}\n"
        f"Шаг 2: dx = ({c1})*({b2}) - ({c2})*({b1}) = {dx1} - ({dx2}) = {dx}; "
        f"dy = ({a1})*({c2}) - ({a2})*({c1}) = {dy1} - ({dy2}) = {dy}\n"
        f"Шаг 3: x = {dx}/{det} = {x0}, y = {dy}/{det} = {y0}"
    )
    prompt = f"Реши систему: {e1}; {e2}"
    s1, s2 = sorted((e1, e2))
    return f"sys:{s1};{s2}", prompt, f"{cot}\nОтвет: x = {x0}, y = {y0}"


def _gen_inequalities(rng: random.Random) -> tuple[str, str, str]:
    kind = rng.choice(["linear", "quadratic"])
    if kind == "linear":
        a = rng.choice([-6, -5, -4, -3, -2, 2, 3, 4, 5, 6])
        x0 = rng.randint(-10, 10)
        b = -a * x0
        op = rng.choice([">", "<", ">=", "<="])
        expr = sp.expand(a * X + b)
        ineq_str = f"{sp.sstr(expr)} {op} 0"
        flipped = op.translate(str.maketrans({">": "<", "<": ">"})) if a < 0 else op
        # Canonical format: "x <op> x0"
        ans = f"x {flipped} {x0}"
        note = "меняем знак неравенства, т.к. делим на отрицательное число" if a < 0 else "делим на положительный коэффициент"
        cot = f"Шаг 1: {a}*x {op} {-b}\nШаг 2: {note}: x {flipped} {-b} / ({a}) => {ans}"
        prompt = rng.choice([f"Реши неравенство: {ineq_str}", f"Solve inequality: {ineq_str}"])
        return f"lin_ineq:{ineq_str}", prompt, f"{cot}\nОтвет: {ans}"

    r1, r2 = sorted((rng.randint(-6, 6), rng.randint(-6, 6)))
    while r1 == r2:
        r2 += rng.choice([-2, 1, 2])
        r1, r2 = sorted((r1, r2))
    poly = sp.expand((X - r1) * (X - r2))
    cb = int(poly.coeff(X, 1))
    cc = int(poly.coeff(X, 0))
    b2 = cb * cb
    ac4 = 4 * cc
    disc = b2 - ac4
    sd = r2 - r1
    op = rng.choice(["<=", "<", ">=", ">"])
    ineq_str = f"{sp.sstr(poly)} {op} 0"
    if op in ("<=", "<"):
        ans = f"{r1} {op} x {op} {r2}"
    else:
        strict_l = "<" if op == "<" or op == ">" else "<="
        strict_r = ">" if op == "<" or op == ">" else ">="
        ans = f"x {strict_l} {r1} or x {strict_r} {r2}"
    cot = (
        f"Шаг 1: Дискриминант D = ({cb})^2 - 4*({cc}) = {b2} - ({ac4}) = {disc}, sqrt(D) = {sd}\n"
        f"Шаг 2: корни ({-cb} - {sd})/2 = {r1} и ({-cb} + {sd})/2 = {r2}, парабола ветвями вверх\n"
        f"Шаг 3: {ans}"
    )
    prompt = rng.choice([f"Реши неравенство: {ineq_str}", f"Solve inequality: {ineq_str}"])
    return f"quad_ineq:{ineq_str}", prompt, f"{cot}\nОтвет: {ans}"


def _gen_functions_and_derivatives(rng: random.Random) -> tuple[str, str, str]:
    kind = rng.choice(["eval_poly", "diff_poly", "diff_trig_exp"])
    if kind == "eval_poly":
        c2 = rng.randint(-4, 4)
        c1 = rng.randint(-6, 6)
        c0 = rng.randint(-9, 9)
        x0 = rng.randint(-5, 5)
        f = sp.expand(c2 * X**2 + c1 * X + c0)
        x2 = x0**2
        t2 = c2 * x2
        t1 = c1 * x0
        t21 = t2 + t1
        val = t21 + c0
        cot = (
            f"Шаг 1: подставляем x = {x0} в {sp.sstr(f)}\n"
            f"Шаг 2: {c2}*({x2}) + ({c1})*({x0}) + ({c0}) = {t2} + ({t1}) + ({c0}) = {t21} + ({c0}) = {val}"
        )
        prompt = f"Найди значение функции: f(x) = {sp.sstr(f)} при x = {x0}"
        return f"eval:{sp.sstr(f)}@{x0}", prompt, f"{cot}\nОтвет: {val}"

    if kind == "diff_poly":
        c3 = rng.randint(-3, 3)
        c2 = rng.randint(-5, 5)
        c1 = rng.randint(-7, 7)
        c0 = rng.randint(-9, 9)
        if c3 == 0 and c2 == 0 and c1 == 0:
            c2 = 2
        f = sp.expand(c3 * X**3 + c2 * X**2 + c1 * X + c0)
        df = sp.diff(f, X)
        cot = f"Шаг 1: дифференцируем по степеням x: ({c3}*3)*x**2 + ({c2}*2)*x + ({c1})\nШаг 2: f'(x) = {sp.sstr(df)}"
        prompt = rng.choice([f"Найди производную: {sp.sstr(f)}", f"Differentiate: {sp.sstr(f)}"])
        return f"diff:{sp.sstr(f)}", prompt, f"{cot}\nОтвет: {sp.sstr(df)}"

    a = rng.choice([1, 2, 3, -1, -2])
    k = rng.choice([1, 2, 3])
    b = rng.randint(-4, 4)
    fn_choice = rng.choice(["sin", "cos", "exp"])
    if fn_choice == "sin":
        f = a * sp.sin(k * X) + b * X
        rule = "правило: (sin(k*x))' = k*cos(k*x)"
    elif fn_choice == "cos":
        f = a * sp.cos(k * X) + b * X
        rule = "правило: (cos(k*x))' = -k*sin(k*x)"
    else:
        f = a * sp.exp(k * X) + b * X
        rule = "правило: (exp(k*x))' = k*exp(k*x)"
    df = sp.simplify(sp.diff(f, X))
    cot = f"Шаг 1: {rule} (a={a}, k={k})\nШаг 2: f'(x) = {sp.sstr(df)}"
    prompt = rng.choice([f"Найди производную: {sp.sstr(f)}", f"Differentiate: {sp.sstr(f)}"])
    return f"diff:{sp.sstr(f)}", prompt, f"{cot}\nОтвет: {sp.sstr(df)}"


def _gen_integrals(rng: random.Random) -> tuple[str, str, str]:
    kind = rng.choice(["indef_poly", "indef_trans", "def_poly"])
    if kind == "indef_poly":
        # Pick integer antiderivative coefficients so coefficients stay clean integers!
        c3 = rng.randint(-3, 3)
        c2 = rng.randint(-5, 5)
        c1 = rng.randint(-7, 7)
        if c3 == 0 and c2 == 0 and c1 == 0:
            c2 = 3
        anti = sp.expand(c3 * X**3 + c2 * X**2 + c1 * X)
        integrand = sp.expand(sp.diff(anti, X))
        verify = sp.simplify(sp.integrate(integrand, X) - anti)
        assert verify == 0
        ans_s = f"{sp.sstr(anti)} + C"
        cot = f"Шаг 1: правило: int c*x^n = c*x^(n+1)/(n+1) => Первообразная F(x) = {sp.sstr(anti)}\nШаг 2: добавляем константу C"
        prompt = rng.choice([f"Вычисли интеграл: {sp.sstr(integrand)} dx", f"Integrate: {sp.sstr(integrand)} dx"])
        return f"int:{sp.sstr(integrand)}", prompt, f"{cot}\nОтвет: {ans_s}"

    if kind == "indef_trans":
        a = rng.choice([1, 2, 3, -1, -2])
        k = rng.choice([1, 2, 3])
        fn_choice = rng.choice(["sin", "cos", "exp"])
        if fn_choice == "sin":
            anti = a * sp.sin(k * X)
            rule = "правило: int cos(k*x) = sin(k*x)/k"
        elif fn_choice == "cos":
            anti = a * sp.cos(k * X)
            rule = "правило: int sin(k*x) = -cos(k*x)/k"
        else:
            anti = a * sp.exp(k * X)
            rule = "правило: int exp(k*x) = exp(k*x)/k"
        integrand = sp.simplify(sp.diff(anti, X))
        ans_s = f"{sp.sstr(anti)} + C"
        cot = f"Шаг 1: {rule} (k={k}) => Первообразная F(x) = {sp.sstr(anti)}\nШаг 2: добавляем C"
        prompt = rng.choice([f"Вычисли интеграл: {sp.sstr(integrand)} dx", f"Integrate: {sp.sstr(integrand)} dx"])
        return f"int:{sp.sstr(integrand)}", prompt, f"{cot}\nОтвет: {ans_s}"

    c3 = rng.randint(-2, 2)
    c2 = rng.randint(-4, 4)
    c1 = rng.randint(-5, 5)
    if c3 == 0 and c2 == 0 and c1 == 0:
        c2 = 2
    anti = sp.expand(c3 * X**3 + c2 * X**2 + c1 * X)
    integrand = sp.expand(sp.diff(anti, X))
    a_lim = rng.randint(-2, 2)
    b_lim = a_lim + rng.randint(1, 3)
    val = int(sp.integrate(integrand, (X, a_lim, b_lim)))
    fa = int(anti.subs(X, a_lim))
    fb = int(anti.subs(X, b_lim))
    cot = f"Шаг 1: Первообразная F(x) = {sp.sstr(anti)}\nШаг 2: F({b_lim}) = {fb}, F({a_lim}) = {fa}, F(b) - F(a) = ({fb}) - ({fa}) = {val}"
    prompt = rng.choice([
        f"Вычисли определённый интеграл: от {a_lim} до {b_lim} ({sp.sstr(integrand)}) dx",
        f"Definite integral: [{a_lim}, {b_lim}] ({sp.sstr(integrand)}) dx",
    ])
    return f"defint:{a_lim}:{b_lim}:{sp.sstr(integrand)}", prompt, f"{cot}\nОтвет: {val}"


_GENERATORS = {
    "multiplication": _gen_multiplication,
    "fractions": _gen_fractions,
    "equations": _gen_equations,
    "inequalities": _gen_inequalities,
    "functions": _gen_functions_and_derivatives,
    "integrals": _gen_integrals,
}


def generate_dataset(
    n_train: int,
    n_eval_per_cat: int,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    seen_sigs: set[str] = set()
    cats = list(_GENERATORS)

    # Generate strictly held-out evaluation split FIRST so zero overlap is guaranteed.
    eval_rows: list[dict] = []
    for cat in cats:
        gen = _GENERATORS[cat]
        count = 0
        attempts = 0
        while count < n_eval_per_cat and attempts < n_eval_per_cat * 40:
            attempts += 1
            sig, prompt, resp = gen(rng)
            key = hashlib.sha256(sig.encode("utf-8")).hexdigest()
            if key in seen_sigs:
                continue
            seen_sigs.add(key)
            eval_rows.append({"category": cat, "sig": sig, "prompt": prompt, "response": resp})
            count += 1

    train_rows: list[dict] = []
    idx = 0
    attempts = 0
    max_attempts = max(n_train * 40, 1000)
    while len(train_rows) < n_train and attempts < max_attempts:
        attempts += 1
        cat = cats[idx % len(cats)]
        idx += 1
        sig, prompt, resp = _GENERATORS[cat](rng)
        key = hashlib.sha256(sig.encode("utf-8")).hexdigest()
        if key in seen_sigs:
            continue
        seen_sigs.add(key)
        train_rows.append({"category": cat, "sig": sig, "prompt": prompt, "response": resp})
    rng.shuffle(train_rows)
    return train_rows, eval_rows


def encode_sft_example(tok: UniversalTokenizer, prompt: str, response: str, max_len: int) -> tuple[list[int], list[int]] | None:
    p_text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    r_text = f"{response}<|im_end|>"
    p_ids = tok.encode(p_text, add_bos=True)
    r_ids = tok.encode(r_text, add_bos=False)
    full = p_ids + r_ids
    if len(full) > max_len:
        return None
    labels = [-100] * len(p_ids) + r_ids
    return full, labels


def _extract_answer(text: str) -> str:
    m = re.search(r"(?:Ответ|Answer):\s*(.+)", text)
    if m:
        return m.group(1).strip().splitlines()[0].strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


_SAFE_EXPR_RE = re.compile(r"^[0-9A-Za-z+\-*/(). \t]+$")
_SAFE_IDENT_RE = re.compile(r"[A-Za-z]+")
_SAFE_VARS = frozenset({"x", "y", "pi", "E"})
_SAFE_FUNCS = frozenset({"sin", "cos", "exp", "log", "sqrt"})
_SAFE_IDENTS = _SAFE_VARS | _SAFE_FUNCS
_SYMPY_LOCALS = {
    "x": X,
    "y": Y,
    "sin": sp.sin,
    "cos": sp.cos,
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "pi": sp.pi,
    "E": sp.E,
}


def _safe_sympify(expr_str: str) -> sp.Expr:
    """Strictly validate an untrusted expression string before invoking SymPy."""
    s = expr_str.strip()
    if not s or len(s) > 128:
        raise ValueError("Expression empty or exceeds 128 characters")
    if not _SAFE_EXPR_RE.fullmatch(s):
        raise ValueError("Expression contains disallowed characters")
    for ident in _SAFE_IDENT_RE.findall(s):
        if ident not in _SAFE_IDENTS:
            raise ValueError(f"Disallowed identifier {ident!r}")
    tree = ast.parse(s, mode="eval").body
    visited = 0
    max_nodes = 64
    max_depth = 16

    def _validate(node: ast.AST, depth: int, in_pow: bool) -> None:
        nonlocal visited
        visited += 1
        if visited > max_nodes or depth > max_depth:
            raise ValueError("Expression exceeds safe AST complexity")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("Only numeric literals are allowed")
            if isinstance(node.value, int) and len(str(abs(node.value))) > 32:
                raise ValueError("Integer literal too large")
            if isinstance(node.value, float) and (not math.isfinite(node.value) or abs(node.value) > 1e12):
                raise ValueError("Float literal out of range")
            return
        if isinstance(node, ast.Name):
            if node.id not in _SAFE_VARS:
                raise ValueError(f"Disallowed symbol {node.id!r}")
            return
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            _validate(node.operand, depth + 1, in_pow)
            return
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            if isinstance(node.op, ast.Pow):
                if in_pow:
                    raise ValueError("Nested exponentiation is disallowed")
                exp_node = node.right
                exp_val: int | None = None
                if isinstance(exp_node, ast.Constant) and type(exp_node.value) is int:
                    exp_val = exp_node.value
                elif (
                    isinstance(exp_node, ast.UnaryOp)
                    and isinstance(exp_node.op, (ast.UAdd, ast.USub))
                    and isinstance(exp_node.operand, ast.Constant)
                    and type(exp_node.operand.value) is int
                ):
                    exp_val = -exp_node.operand.value if isinstance(exp_node.op, ast.USub) else exp_node.operand.value
                if exp_val is None or abs(exp_val) > 12:
                    raise ValueError("Exponent must be a bounded integer with |e| <= 12")
                _validate(node.left, depth + 1, True)
                _validate(node.right, depth + 1, True)
                return
            _validate(node.left, depth + 1, in_pow)
            _validate(node.right, depth + 1, in_pow)
            return
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id in _SAFE_FUNCS
                and len(node.args) == 1
                and not node.keywords
            ):
                _validate(node.args[0], depth + 1, in_pow)
                return
            raise ValueError("Unsupported function call")
        raise ValueError(f"Unsupported syntax node {type(node).__name__}")

    _validate(tree, 0, False)
    return sp.sympify(s, locals=_SYMPY_LOCALS)


def _parse_ineq_clause(clause: str):
    """Parse a single or chained inequality string like '-5 < x <= 3' into a SymPy set."""
    if len(clause) > 160:
        return None
    parts = [p.strip() for p in re.split(r"(<=|>=|<|>)", clause) if p.strip()]
    if len(parts) == 3:
        lhs, op, rhs = _safe_sympify(parts[0]), parts[1], _safe_sympify(parts[2])
        rel_fn = {"<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge}[op]
        return sp.solveset(rel_fn(lhs, rhs), X, sp.S.Reals)
    if len(parts) == 5:
        a, op1, mid, op2, b = _safe_sympify(parts[0]), parts[1], _safe_sympify(parts[2]), parts[3], _safe_sympify(parts[4])
        rel1 = {"<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge}[op1]
        rel2 = {"<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge}[op2]
        return sp.solveset(sp.And(rel1(a, mid), rel2(mid, b)), X, sp.S.Reals)
    return None


def _parse_ineq_set(text: str):
    """Parse union/intersection inequality strings into a canonical SymPy set."""
    if len(text) > 256:
        return None
    if " or " in text:
        clauses = text.split(" or ")
        if len(clauses) > 4:
            return None
        sets = [_parse_ineq_clause(c) for c in clauses]
        if any(s is None for s in sets):
            return None
        res = sets[0]
        for s in sets[1:]:
            res = sp.Union(res, s)
        return res
    return _parse_ineq_clause(text)


def _answers_equivalent(cat: str, pred_raw: str, gold_raw: str) -> bool:
    pred = _extract_answer(pred_raw)
    gold = _extract_answer(gold_raw)
    if pred == gold:
        return True
    try:
        if cat in ("multiplication", "fractions"):
            return sp.simplify(_safe_sympify(pred) - _safe_sympify(gold)) == 0
        if cat == "equations":
            if "y =" in gold:
                m_p = re.match(r"x\s*=\s*(.+?)\s*,\s*y\s*=\s*(.+)$", pred)
                m_g = re.match(r"x\s*=\s*(.+?)\s*,\s*y\s*=\s*(.+)$", gold)
                if not m_p or not m_g:
                    return False
                return (
                    sp.simplify(_safe_sympify(m_p.group(1)) - _safe_sympify(m_g.group(1))) == 0
                    and sp.simplify(_safe_sympify(m_p.group(2)) - _safe_sympify(m_g.group(2))) == 0
                )
            p_vals = sorted(_safe_sympify(v.strip()) for v in pred.replace("x =", "").split(",") if v.strip())
            g_vals = sorted(_safe_sympify(v.strip()) for v in gold.replace("x =", "").split(",") if v.strip())
            return len(p_vals) == len(g_vals) and all(sp.simplify(a - b) == 0 for a, b in zip(p_vals, g_vals, strict=True))
        if cat == "inequalities":
            s_p = _parse_ineq_set(pred)
            s_g = _parse_ineq_set(gold)
            if s_p is not None and s_g is not None:
                return s_p == s_g
            return pred.replace(" ", "") == gold.replace(" ", "")
        if cat in ("functions", "integrals"):
            p_clean = pred.replace("+ C", "").strip()
            g_clean = gold.replace("+ C", "").strip()
            if ("+ C" in gold) != ("+ C" in pred):
                return False
            return sp.simplify(_safe_sympify(p_clean) - _safe_sympify(g_clean)) == 0
    except Exception:
        return False
    return False


@torch.inference_mode()
def evaluate_math(
    model: SHRFForCausalLM,
    tok: UniversalTokenizer,
    eval_rows: list[dict],
    device: str,
    max_new_tokens: int = 160,
) -> dict:
    model.eval()
    by_cat: dict[str, dict[str, int]] = {}
    samples: list[dict] = []
    samples_per_cat: dict[str, int] = {}
    for row in eval_rows:
        cat = row["category"]
        stats = by_cat.setdefault(cat, {"correct": 0, "total": 0})
        p_text = f"<|im_start|>user\n{row['prompt']}<|im_end|>\n<|im_start|>assistant\n"
        p_ids = tok.encode(p_text, add_bos=True)
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        out = model.generate(inp, max_new_tokens=max_new_tokens, temperature=0.0, eos_token_id=tok.eos_token_id, fast=True)
        gen_ids = out[0, len(p_ids) :].tolist()
        pred_text = tok.decode(gen_ids, skip_special_tokens=True)
        ok = _answers_equivalent(cat, pred_text, row["response"])
        stats["total"] += 1
        stats["correct"] += int(ok)
        if samples_per_cat.get(cat, 0) < 4:
            samples_per_cat[cat] = samples_per_cat.get(cat, 0) + 1
            samples.append({
                "category": cat,
                "prompt": row["prompt"],
                "expected": _extract_answer(row["response"]),
                "predicted": _extract_answer(pred_text),
                "correct": ok,
            })

    total_c = sum(v["correct"] for v in by_cat.values())
    total_n = sum(v["total"] for v in by_cat.values())
    return {
        "overall_accuracy": total_c / total_n if total_n else 0.0,
        "correct": total_c,
        "total": total_n,
        "per_category": {
            k: {**v, "accuracy": v["correct"] / v["total"] if v["total"] else 0.0}
            for k, v in by_cat.items()
        },
        "samples": samples,
    }


def _resolve_sft_precision(dtype_arg: str, device_str: str) -> tuple[bool, torch.dtype, bool]:
    """Return ``(use_amp, amp_dtype, use_scaler)`` for the requested ``--dtype`` and device."""
    dev = torch.device(device_str)
    if dtype_arg == "fp32":
        return False, torch.float32, False
    if dtype_arg == "bf16":
        return True, torch.bfloat16, False
    if dtype_arg == "fp16":
        if dev.type == "cuda":
            return True, torch.float16, True
        return False, torch.float32, False
    if dtype_arg != "auto":
        raise ValueError(f"Unsupported --dtype {dtype_arg!r}")
    if dev.type != "cuda":
        return False, torch.float32, False
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    try:
        from shrf._cuda_ops import cuda_fp16_gemm_faster

        fp16_tc = bool(cuda_fp16_gemm_faster(dev))
    except Exception:
        fp16_tc = torch.cuda.get_device_capability(dev)[0] >= 7
    if fp16_tc:
        return True, torch.float16, True
    return False, torch.float32, False


def _resolve_layer_spec(spec: str, layers: int) -> str | list[str]:
    low = spec.lower()
    if low == "hybrid_1_1":
        return ["omega" if i % 2 == 0 else "gqa" for i in range(layers)]
    if low == "hybrid_2_1":
        return ["gqa" if (i + 1) % 3 == 0 or i == layers - 1 else "omega" for i in range(layers)]
    return spec


def _make_length_bucketed_batch_indices(
    encoded: list[tuple[list[int], list[int]]],
    batch_size: int,
    rng: random.Random,
) -> list[list[int]]:
    indices = list(range(len(encoded)))
    rng.shuffle(indices)
    pool_size = batch_size * 16
    batch_indices: list[list[int]] = []
    for start in range(0, len(indices), pool_size):
        pool = indices[start : start + pool_size]
        pool.sort(key=lambda idx: len(encoded[idx][0]))
        for b_start in range(0, len(pool), batch_size):
            chunk = pool[b_start : b_start + batch_size]
            if len(chunk) == batch_size:
                batch_indices.append(list(chunk))
    rng.shuffle(batch_indices)
    return batch_indices


def _make_length_bucketed_batches(
    encoded: list[tuple[list[int], list[int]]],
    batch_size: int,
    rng: random.Random,
) -> list[list[tuple[list[int], list[int]]]]:
    return [
        [encoded[i] for i in chunk]
        for chunk in _make_length_bucketed_batch_indices(encoded, batch_size, rng)
    ]


def _count_valid_shifted_tokens(labels: torch.Tensor, mask: torch.Tensor) -> int:
    """Count supervised next-token transitions where BOTH source and target tokens are valid."""
    if labels.shape[1] <= 1:
        return 0
    return int(((labels[:, 1:] != -100) & mask[:, :-1] & mask[:, 1:]).sum().item())


def _collate_sft_batch(
    batch_items: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: torch.device | str,
    *,
    left_pad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Construct padded SFT batch tensors on CPU once and transfer asynchronously."""
    dev = torch.device(device)
    max_t = max(len(x[0]) for x in batch_items)
    if left_pad:
        ids_rows = [[pad_id] * (max_t - len(x_ids)) + list(x_ids) for x_ids, _ in batch_items]
        lbl_rows = [[-100] * (max_t - len(y_ids)) + list(y_ids) for _, y_ids in batch_items]
        msk_rows = [[False] * (max_t - len(x_ids)) + [True] * len(x_ids) for x_ids, _ in batch_items]
    else:
        ids_rows = [list(x_ids) + [pad_id] * (max_t - len(x_ids)) for x_ids, _ in batch_items]
        lbl_rows = [list(y_ids) + [-100] * (max_t - len(y_ids)) for _, y_ids in batch_items]
        msk_rows = [[True] * len(x_ids) + [False] * (max_t - len(x_ids)) for x_ids, _ in batch_items]
    ids_cpu = torch.tensor(ids_rows, dtype=torch.long)
    labels_cpu = torch.tensor(lbl_rows, dtype=torch.long)
    mask_cpu = torch.tensor(msk_rows, dtype=torch.bool)
    n_valid = _count_valid_shifted_tokens(labels_cpu, mask_cpu)
    if dev.type == "cuda":
        ids_cpu = ids_cpu.pin_memory()
        labels_cpu = labels_cpu.pin_memory()
        mask_cpu = mask_cpu.pin_memory()
    ids = ids_cpu.to(dev, non_blocking=True)
    labels = labels_cpu.to(dev, non_blocking=True)
    mask = mask_cpu.to(dev, non_blocking=True)
    return ids, labels, mask, n_valid


def run_sft(args: argparse.Namespace) -> dict | None:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1 and torch.distributed.is_available()
    device_str = str(args.device)
    init_here = False
    if distributed:
        if os.name == "nt":
            os.environ.setdefault("USE_LIBUV", "0")
        backend = "nccl" if (device_str == "cuda" and torch.cuda.is_available() and os.name != "nt") else "gloo"
        if device_str == "cuda" and torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device_str = f"cuda:{local_rank}"
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend=backend)
            init_here = True
    is_main = rank == 0

    try:
        torch.manual_seed(args.seed + rank)
        tok = build_math_tokenizer()
        if is_main:
            print(f"Math tokenizer vocab_size={tok.vocab_size}", flush=True)

        train_rows, eval_rows = generate_dataset(args.train_examples, args.eval_per_cat, seed=args.seed)
        encoded_train: list[tuple[list[int], list[int]]] = []
        for row in train_rows:
            item = encode_sft_example(tok, row["prompt"], row["response"], args.context)
            if item is not None:
                encoded_train.append(item)
        avg_len = sum(len(x[0]) for x in encoded_train) / max(1, len(encoded_train))
        if is_main:
            print(
                f"Dataset ready: train={len(encoded_train)}/{len(train_rows)} (avg_len={avg_len:.1f}, max_len={args.context}), eval={len(eval_rows)}",
                flush=True,
            )
            args.data_path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(args.data_path, "wt", encoding="utf-8") as gz:
                json.dump({"train_count": len(encoded_train), "eval": eval_rows, "train_sample": train_rows[:50]}, gz)

        layer_spec = _resolve_layer_spec(args.layer_types, args.layers)
        delta_cfg = (
            {
                **omega_v2_defaults(args.width),
                "sem_heads": 4,
                "r_key": 16,
                "d_value": 32,
                "use_output_gate": True,
            }
            if args.delta_preset == "omega_v2"
            else {
                "sem_heads": 4,
                "assoc_heads": 1,
                "assoc_slots": 4,
                "r_key": 16,
                "d_value": 32,
                "use_rope": True,
                "use_output_gate": True,
            }
        )
        cfg = SHRFUniversalConfig(
            vocab_size=tok.vocab_size,
            hidden_size=args.width,
            num_hidden_layers=args.layers,
            intermediate_size=args.mlp_hidden,
            max_position_embeddings=args.context,
            chunk_size=args.context,
            layer_types=layer_spec,
            tie_word_embeddings=True,
            num_attention_heads=max(4, args.width // 64),
            num_key_value_heads=max(2, args.width // 128),
            qk_norm=True,
            head_gate=True,
            local_lags=3,
            local_rank=32,
            delta_config=delta_cfg,
            bos_token_id=tok.bos_token_id,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
        raw_model = SHRFForCausalLM(cfg).to(device_str)
        n_params = sum(p.numel() for p in raw_model.parameters())
        assert n_params <= 100_000_000, f"Exceeded 100M cap: {n_params:,}"
        if is_main:
            print(f"Model SHRF-Math params={n_params:,} ({layer_spec}, w={args.width}, L={args.layers})", flush=True)

        ddp_unused = bool(
            cfg.num_experts > 1
            or getattr(raw_model.model, "vision", None) is not None
            or getattr(raw_model.model, "modality", None) is not None
        )
        model: torch.nn.Module = (
            torch.nn.parallel.DistributedDataParallel(
                raw_model,
                device_ids=[local_rank] if "cuda" in device_str else None,
                find_unused_parameters=ddp_unused,
            )
            if distributed else raw_model
        )
        opt = torch.optim.AdamW(
            optimizer_param_groups(raw_model, 0.05), lr=args.lr, betas=(0.9, 0.95),
        )
        device_type = torch.device(device_str).type
        dtype_arg = str(getattr(args, "dtype", "auto"))
        use_amp, amp_dtype, use_scaler = _resolve_sft_precision(dtype_arg, device_str)
        scaler = torch.amp.GradScaler(device_type, enabled=use_scaler)
        rng = random.Random(args.seed + 1 + rank)
        pad_id = tok.pad_token_id
        accum = max(1, args.grad_accum)
        run_config = {
            "width": int(args.width),
            "layers": int(args.layers),
            "mlp_hidden": int(args.mlp_hidden),
            "context": int(args.context),
            "layer_types": list(raw_model.model.layer_types),
            "delta_preset": str(args.delta_preset),
            "vocab_size": int(tok.vocab_size),
            "seed": int(args.seed),
            "train_examples": int(args.train_examples),
            "batch_size": int(args.batch_size),
            "grad_accum": int(accum),
        }
        ckpt_path = args.output_dir / "training_sft.pt"
        start_step = 1
        curve: list[dict] = []
        prior_seconds = 0.0
        epoch = 0
        batch_indices: list[list[int]] = []
        legacy_batches: list[list[tuple[list[int], list[int]]]] | None = None
        b_idx = 0
        if args.resume and ckpt_path.is_file():
            saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            saved_fmt = saved.get("format")
            if saved_fmt is not None and saved_fmt != "shrf-math-sft-1":
                raise ValueError(f"Unsupported math_sft checkpoint format {saved_fmt!r}")
            saved_cfg = saved.get("run_config")
            if isinstance(saved_cfg, dict):
                mismatches = [
                    f"{k}: saved={saved_cfg.get(k)!r} != current={v!r}"
                    for k, v in run_config.items()
                    if k in saved_cfg and saved_cfg[k] != v
                ]
                if mismatches:
                    raise ValueError("Resume checkpoint config mismatch: " + "; ".join(mismatches))
            if int(saved["step"]) > int(args.steps):
                raise ValueError(
                    f"Resume checkpoint step ({saved['step']}) exceeds requested --steps ({args.steps})"
                )
            raw_model.load_state_dict(saved["model"], strict=True)
            opt.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])
            start_step = int(saved["step"]) + 1
            curve = list(saved.get("curve", []))
            if curve and isinstance(curve[-1], dict) and "seconds" in curve[-1]:
                prior_seconds = float(curve[-1]["seconds"])

            rank_states = saved.get("rank_states")
            saved_ws = int(saved.get("world_size", len(rank_states) if isinstance(rank_states, dict) else 1))
            rstate = (
                rank_states.get(rank, rank_states.get(str(rank)))
                if isinstance(rank_states, dict)
                else None
            )
            if rstate is not None and saved_ws == world_size:
                rng.setstate(rstate["rng"])
                if rstate.get("torch_rng") is not None:
                    torch.set_rng_state(rstate["torch_rng"])
                if device_type == "cuda" and rstate.get("cuda_rng") is not None:
                    torch.cuda.set_rng_state(rstate["cuda_rng"], device_str)
                epoch = int(rstate.get("epoch", 0))
                b_idx = int(rstate.get("b_idx", 0))
                if "batch_indices" in rstate:
                    batch_indices = [list(grp) for grp in rstate["batch_indices"]]
                elif "batches" in rstate:
                    legacy_batches = [[(list(x), list(y)) for x, y in grp] for grp in rstate["batches"]]
            else:
                if is_main:
                    rng.setstate(saved["rng"])
                    if saved.get("torch_rng") is not None:
                        torch.set_rng_state(saved["torch_rng"])
                    if device_type == "cuda" and saved.get("cuda_rng") is not None:
                        torch.cuda.set_rng_state(saved["cuda_rng"], device_str)
                else:
                    fallback_seed = args.seed + 1 + rank + int(saved["step"]) * 1009
                    torch.manual_seed(fallback_seed)
                    rng.seed(fallback_seed)
                saved_epoch = int(saved.get("epoch", 0))
                if is_main and saved_ws == world_size:
                    epoch = saved_epoch
                    b_idx = int(saved.get("b_idx", 0))
                    if "batch_indices" in saved:
                        batch_indices = [list(grp) for grp in saved["batch_indices"]]
                    elif "batches" in saved:
                        legacy_batches = [[(list(x), list(y)) for x, y in grp] for grp in saved["batches"]]
                else:
                    epoch = saved_epoch + 1
                    batch_indices = []
                    b_idx = 0
            if distributed:
                torch.distributed.barrier()

        t0 = time.perf_counter()
        model.train()
        with fast_mode(True):
            for step in range(start_step, args.steps + 1):
                # Cosine LR with bounded 5% warmup (constant peak LR on tiny <=4-step runs
                # so short split-resume checks remain schedule-invariant while reaching peak LR).
                warmup = min(args.steps, max(1, int(0.05 * args.steps)))
                if args.steps <= 4:
                    lr_scale = 1.0
                elif step <= warmup:
                    lr_scale = step / warmup
                else:
                    prog = (step - warmup) / max(1, args.steps - warmup)
                    lr_scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = args.lr * lr_scale

                opt.zero_grad(set_to_none=True)
                micro_payloads = []
                local_valid_toks = 0
                for _micro in range(accum):
                    if legacy_batches is not None:
                        if b_idx >= len(legacy_batches):
                            legacy_batches = None
                    if legacy_batches is not None:
                        batch_items = legacy_batches[b_idx]
                        b_idx += 1
                    else:
                        if b_idx >= len(batch_indices):
                            # Synchronized epoch shuffle across ranks so [rank::world_size] slices
                            # are strictly disjoint on every rank.
                            epoch_rng = random.Random(args.seed + 1 + epoch)
                            all_indices = _make_length_bucketed_batch_indices(encoded_train, args.batch_size, epoch_rng)
                            batch_indices = all_indices[rank::world_size] if distributed else all_indices
                            epoch += 1
                            b_idx = 0
                            if not batch_indices:
                                raise ValueError(
                                    f"Rank {rank}/{world_size} received 0 batches "
                                    f"(encoded_train={len(encoded_train)}, batch_size={args.batch_size})"
                                )
                        batch_items = [encoded_train[i] for i in batch_indices[b_idx]]
                        b_idx += 1
                    ids, labels, mask, n_valid = _collate_sft_batch(batch_items, pad_id, device_str)
                    local_valid_toks += n_valid
                    micro_payloads.append((ids, labels, mask, n_valid))

                if distributed and torch.distributed.is_initialized():
                    wt_t = torch.tensor([float(local_valid_toks)], device=device_str, dtype=torch.float64)
                    torch.distributed.all_reduce(wt_t, op=torch.distributed.ReduceOp.SUM)
                    denom_toks = max(1.0, float(wt_t.item()) / world_size)
                else:
                    denom_toks = max(1.0, float(local_valid_toks))

                step_loss_t = torch.zeros((), device=device_str, dtype=torch.float32)
                with defer_aux_free_updates(True):
                    for _micro, (ids, labels, mask, n_valid) in enumerate(micro_payloads):
                        sync_ctx = (
                            model.no_sync()
                            if (distributed and _micro < accum - 1)
                            else torch.enable_grad()
                        )
                        weight_scale = (n_valid / denom_toks) if local_valid_toks > 0 else (1.0 / accum)
                        with sync_ctx, torch.amp.autocast(device_type, dtype=amp_dtype, enabled=use_amp):
                            out = model(ids, attention_mask=mask, labels=labels, use_cache=False, chunk_loss_tokens=512)
                            loss = out.loss
                            total_loss = loss * weight_scale + out.aux_loss / accum
                        scaler.scale(total_loss).backward()
                        step_loss_t = step_loss_t + loss.detach().float() * weight_scale
                if distributed and torch.distributed.is_initialized():
                    torch.distributed.all_reduce(step_loss_t, op=torch.distributed.ReduceOp.SUM)
                    step_loss_t = step_loss_t / world_size
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                if hasattr(raw_model.model, "step_aux_free_balance"):
                    raw_model.model.step_aux_free_balance()

                if is_main and (step == 1 or step % 100 == 0 or step == args.steps):
                    elapsed = prior_seconds + (time.perf_counter() - t0)
                    row_log = {
                        "step": int(step),
                        "loss": float(step_loss_t.item()),
                        "lr": float(args.lr * lr_scale),
                        "seconds": round(elapsed, 2),
                    }
                    curve.append(row_log)
                    print(row_log, flush=True)
                if args.save_every > 0 and (step % args.save_every == 0 or step == args.steps):
                    local_rank_state = {
                        "rng": rng.getstate(),
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(device_str) if device_type == "cuda" else None,
                        "epoch": int(epoch),
                        "b_idx": int(b_idx),
                        "batch_indices": batch_indices,
                    }
                    if distributed:
                        gathered: list = [None] * world_size
                        torch.distributed.all_gather_object(gathered, local_rank_state)
                        rank_states_out = dict(enumerate(gathered)) if is_main else None
                    else:
                        rank_states_out = {0: local_rank_state}
                    if is_main:
                        args.output_dir.mkdir(parents=True, exist_ok=True)
                        tmp_ckpt = ckpt_path.with_suffix(".pt.tmp")
                        torch.save({
                            "format": "shrf-math-sft-1",
                            "step": int(step),
                            "run_config": run_config,
                            "model": raw_model.state_dict(),
                            "optimizer": opt.state_dict(),
                            "scaler": scaler.state_dict(),
                            "rng": local_rank_state["rng"],
                            "torch_rng": local_rank_state["torch_rng"],
                            "cuda_rng": local_rank_state["cuda_rng"],
                            "epoch": int(epoch),
                            "b_idx": int(b_idx),
                            "batch_indices": batch_indices,
                            "world_size": int(world_size),
                            "rank_states": rank_states_out,
                            "curve": curve,
                        }, tmp_ckpt)
                        os.replace(tmp_ckpt, ckpt_path)
                    if distributed:
                        torch.distributed.barrier()

        full_report = None
        if is_main:
            eval_report = evaluate_math(raw_model, tok, eval_rows, device_str)
            print(
                f"Held-out Eval: {eval_report['correct']}/{eval_report['total']} ({eval_report['overall_accuracy']*100:.1f}%)",
                flush=True,
            )
            for cat, st in eval_report["per_category"].items():
                print(f"  {cat:15s}: {st['correct']:2d}/{st['total']:2d} ({st['accuracy']*100:5.1f}%)", flush=True)

            args.output_dir.mkdir(parents=True, exist_ok=True)
            raw_model.save_pretrained(args.output_dir, use_safetensors=True)
            tok.save_pretrained(args.output_dir)
            full_report = {
                "parameters": n_params,
                "config": {
                    "width": args.width,
                    "layers": args.layers,
                    "mlp_hidden": args.mlp_hidden,
                    "context": args.context,
                    "layer_types": list(raw_model.model.layer_types),
                    "vocab_size": tok.vocab_size,
                    "steps": args.steps,
                    "batch_size": args.batch_size,
                    "grad_accum": accum,
                    "train_examples": len(encoded_train),
                },
                "curve": curve,
                "evaluation": eval_report,
            }
            args.eval_output.parent.mkdir(parents=True, exist_ok=True)
            args.eval_output.write_text(json.dumps(full_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            (args.output_dir / "math_eval_report.json").write_text(
                json.dumps(full_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
            )
        if distributed:
            torch.distributed.barrier()
        return full_report
    finally:
        if init_here and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("models/SHRF-Math"))
    parser.add_argument("--data-path", type=Path, default=Path("results/math_corpus.json.gz"))
    parser.add_argument("--eval-output", type=Path, default=Path("results/shrf_math_eval.json"))
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--mlp-hidden", type=int, default=1408)
    parser.add_argument("--context", type=int, default=224)
    parser.add_argument("--layer-types", default="hybrid_1_1")
    parser.add_argument("--delta-preset", choices=("legacy", "omega_v2"), default="omega_v2")
    parser.add_argument("--train-examples", type=int, default=30000)
    parser.add_argument("--eval-per-cat", type=int, default=25)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    run_sft(args)


if __name__ == "__main__":
    main()
