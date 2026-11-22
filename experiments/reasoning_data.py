"""Tensorov instruction pairs and verified short reasoning examples."""

import json
import random
import re
from dataclasses import dataclass

from .curriculum_data import render_dialogue


@dataclass(frozen=True)
class ReasoningCase:
    domain: str
    prompt: str
    answer: str
    work: str = ""
    source: str = "verified"


def domain_for(prompt, answer, label):
    text = prompt.casefold()
    if (re.search(r"rust|python|sql|typescript|react|code", str(label), re.I)
            or re.search(r"\b(python|rust|javascript|sql|function|код|функцию)\b", text)
            or "```" in answer):
        return "code"
    if re.search(r"\b(xor|proposition|truth table|implication|логик\w*|импликац\w*)\b", text):
        return "logic"
    if "math" in str(label).casefold() or re.search(
        r"\b(equation|fraction|integral|solve for|derivative|реши|уравнение)\b", text,
    ):
        return "math"
    cyrillic = len(re.findall(r"[А-Яа-яЁё]", prompt))
    return "ru" if cyrillic >= 4 else "en"


def unpack_tensorov(row):
    messages = row.get("messages")
    if messages is None and isinstance(row.get("messages_json"), str):
        try:
            messages = json.loads(row["messages_json"])
        except json.JSONDecodeError:
            return None
    if not isinstance(messages, list):
        return None
    for index, message in enumerate(messages[:-1]):
        following = messages[index+1]
        if (not isinstance(message, dict) or not isinstance(following, dict)
                or message.get("role") != "user" or following.get("role") != "assistant"):
            continue
        prompt = render_dialogue(messages[:index+1])
        response = following.get("content")
        if prompt is None or not isinstance(response, str):
            continue
        response = response.strip()
        trace = re.match(r"\s*<think>\s*(.*?)\s*</think>\s*(.*)$", response, re.S)
        work, answer = trace.groups() if trace else ("", response)
        if 6 <= len(prompt) <= 900 and 1 <= len(answer) <= 12000 and len(work) <= 850:
            return ReasoningCase(domain_for(prompt, answer, row.get("domain")), prompt, answer,
                                 work, "tensorov/combined-reasoning-distill-cleaned")
    return None


def tensorov_cases(path, seed, limit=7500, per_domain=2100, scan_batches=220):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Reading Tensorov Parquet requires pyarrow") from exc
    parquet = pq.ParquetFile(path)
    names = parquet.schema_arrow.names
    message_column = "messages" if "messages" in names else "messages_json"
    if message_column not in names:
        raise ValueError("Tensorov Parquet must contain messages or messages_json")
    columns = [key for key in (message_column, "domain") if key in names]
    indices = list(range(parquet.num_row_groups))
    random.Random(seed).shuffle(indices)
    cases, counts = [], {}
    for step, batch in enumerate(parquet.iter_batches(batch_size=512, row_groups=indices, columns=columns)):
        for row in batch.to_pylist():
            case = unpack_tensorov(row)
            if case is None or counts.get(case.domain, 0) >= per_domain:
                continue
            cases.append(case)
            counts[case.domain] = counts.get(case.domain, 0)+1
        if step+1 >= scan_batches or len(cases) >= limit:
            break
    return cases[:limit]


def arithmetic_cases(seed, *, heldout=False):
    """Yield bilingual problems split by operation and operands."""
    split_rng = random.Random(seed)
    for operator in ("+", "-", "*", "/"):
        values = range(1, 11) if operator in ("*", "/") else range(0, 17)
        pairs = [(a, b) for a in values for b in values
                 if operator not in ("+", "*") or a <= b]
        split_rng.shuffle(pairs)
        split = len(pairs) // 8
        selected = pairs[:split] if heldout else pairs[split:]
        for a, b in selected:
            if operator == "+":
                response = a+b
            elif operator == "-":
                response = a-b
            elif operator == "*":
                response = a*b
            else:
                a, response = a*b, a
            expression = f"{a} {operator} {b}"
            for verb in ("Compute", "Вычисли"):
                yield ReasoningCase("math", f"{verb} {expression}.", str(response), source="verified-arithmetic")


def verified_cases(seed, count):
    rng = random.Random(seed)
    for index in range(count):
        ru = index % 2 == 0
        a, b, c = rng.sample(range(3, 40), 3)
        work = index % 3 != 0
        name = rng.choice(("x", "y", "n"))
        if index % 4 < 2:
            prompt = (f"Реши {a}{name} + {b} = {a*c+b}. Ответ — число." if ru
                      else f"Solve {a}{name} + {b} = {a*c+b}. Give a number.")
            trace = (f"Вычтем {b}: {a}{name} = {a*c}. Делим на {a}." if ru
                     else f"Subtract {b}: {a}{name} = {a*c}. Divide by {a}.")
            number = c
        else:
            c = rng.randint(0, a*b)
            prompt = (f"В {a} коробках по {b} карандашей. Отдали {c}. Сколько осталось?" if ru
                      else f"There are {a} boxes with {b} pencils each. {c} were given away. How many remain?")
            trace = (f"Всего {a} × {b} = {a*b}. Вычитаем {c}." if ru
                     else f"Start with {a} × {b} = {a*b}. Subtract {c}.")
            number = a*b-c
        yield ReasoningCase("math", prompt, str(number), trace if work else "")

        p, q = rng.sample(("A", "B", "C", "D", "E", "F", "G", "H"), 2)
        x, y = rng.randrange(2), rng.randrange(2)
        op = rng.choice(("AND", "OR", "XOR"))
        result = {"AND": x & y, "OR": x | y, "XOR": x ^ y}[op]
        order = rng.sample(("Alice", "Dani", "Amina", "Sam", "Robin", "Mila", "Mel", "Kai"), 3)
        if index % 5 == 0:
            first, second, third = order
            prompt = (f"{first} выше {second}, а {second} выше {third}. Кто самый низкий?" if ru
                      else f"{first} is taller than {second}. {second} is taller than {third}. Who is shortest?")
            trace = f"{first} > {second} > {third}."
            answer = third
        else:
            prompt = (f"{p} = {x}, {q} = {y}. Найди {p} {op} {q}. Ответ только 0 или 1." if ru
                      else f"{p} = {x}, {q} = {y}. Compute {p} {op} {q}. Answer only 0 or 1.")
            trace = f"{x} {op} {y} = {result}."
            answer = str(result)
        yield ReasoningCase("logic", prompt, answer, trace if work else "")

        prompt = (f"Напиши функцию Python solve(x), которая возвращает {a}*x - {b}. Только код." if ru
                  else f"Write a Python function solve(x) that returns {a}*x - {b}. Code only.")
        answer = f"def solve(x):\n    return {a} * x - {b}"
        yield ReasoningCase("code", prompt, answer)


def school_cases(seed, *, heldout=False):
    """Split parameter tuples before turning them into bilingual exercises."""
    rng = random.Random(seed)
    families = {
        "arithmetic": [(a, b, c) for a in range(1, 16) for b in range(a, 16) for c in range(1, 7)],
        "algebra": [(a, b, x) for a in range(2, 10) for b in range(1, 10) for x in range(-8, 9)],
        "physics": [(mass, accel) for mass in range(2, 21) for accel in range(2, 11)],
        "word": [(people, each, extra) for people in range(2, 13) for each in range(2, 13)
                 for extra in range(1, 6)],
    }
    for family, operands in families.items():
        rng.shuffle(operands)
        holdout_size = len(operands) // 8
        selected = operands[:holdout_size] if heldout else operands[holdout_size:]
        for index, parts in enumerate(selected):
            a, b = parts[:2]
            if family == "arithmetic":
                c = parts[2]
                problem = (f"Calculate ({a} + {b}) - {c}.", f"Посчитай ({a} + {b}) - {c}.")
                steps = f"{a}+{b}={a+b}; {a+b}-{c}={a+b-c}."
                result = a+b-c
            elif family == "algebra":
                result = parts[2]
                rhs = a*result-b
                problem = (f"Find x: {a}x - {b} = {rhs}.", f"Найди x: {a}x - {b} = {rhs}.")
                steps = f"{a}x={rhs}+{b}={a*result}; x={a*result}/{a}={result}."
            elif family == "physics":
                problem = (f"A {a} kg object accelerates at {b} m/s². Find the force in N.",
                           f"Тело массой {a} кг движется с ускорением {b} м/с². Найди силу в Н.")
                steps = f"F={a}*{b}={a*b}."
                result = a*b
            else:
                c = parts[2]
                problem = (f"{a} friends have {b} cards each and find {c} more cards in total. How many now?",
                           f"У {a} друзей по {b} карточек. Вместе нашли ещё {c}. Сколько теперь всего?")
                steps = f"{a}*{b}={a*b}; {a*b}+{c}={a*b+c}."
                result = a*b+c
            for prompt, suffix in zip(problem, (" Give a number.", " Ответь числом."), strict=True):
                trace = steps if not heldout and index % 4 == 0 else ""
                yield ReasoningCase("math", prompt+suffix, str(result), trace, f"verified-school/{family}")
