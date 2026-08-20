"""Synthetic GSM8K-style word problems with exactly computable answers.

Each problem is a chain of arithmetic steps (add / subtract / multiply)
applied to a starting quantity.  Because every intermediate value and the
final answer are known, we can measure exactly when and how each
inference-time technique succeeds or fails.

Some problems carry a "trap": a step where a systematically biased solver
(see solver.SimulatedSolver(systematic_bias=True)) reliably makes the *same*
mistake in every sample.  Traps model systematic model bias (e.g. a unit
conversion the model always gets wrong), which majority voting cannot fix.
"""

import random
from dataclasses import dataclass
from typing import Tuple

NAMES = ["Maya", "Leo", "Priya", "Omar", "Tessa", "Kenji", "Alma", "Rui"]
ITEMS = ["marbles", "coins", "stickers", "seeds", "trading cards", "beads"]


@dataclass(frozen=True)
class Problem:
    pid: int
    start: int
    ops: Tuple[Tuple[str, int], ...]      # ((op, operand), ...)
    intermediates: Tuple[int, ...]        # correct value after each step
    answer: int
    text: str
    trap_step: int                        # -1 if no trap
    trap_delta: int                       # systematic error added at trap_step

    @property
    def num_steps(self) -> int:
        return len(self.ops)


def apply_op(value: int, op: str, operand: int) -> int:
    if op == "add":
        return value + operand
    if op == "sub":
        return value - operand
    if op == "mul":
        return value * operand
    raise ValueError(f"unknown op {op!r}")


def _phrase(op: str, operand: int, item: str) -> str:
    if op == "add":
        return f"finds {operand} more {item}"
    if op == "sub":
        return f"gives away {operand} {item}"
    return f"ends up with {operand} times as many {item}"


def make_problem(pid: int, rng: random.Random,
                 min_steps: int = 3, max_steps: int = 6,
                 trap_prob: float = 0.35) -> Problem:
    k = rng.randint(min_steps, max_steps)
    start = rng.randint(2, 20)
    name = rng.choice(NAMES)
    item = rng.choice(ITEMS)

    value = start
    ops = []
    intermediates = []
    phrases = []
    for _ in range(k):
        op = rng.choice(["add", "sub", "mul"])
        if op == "mul":
            operand = rng.randint(2, 4)
        elif op == "add":
            operand = rng.randint(2, 30)
        else:
            operand = rng.randint(2, 15)
        value = apply_op(value, op, operand)
        ops.append((op, operand))
        intermediates.append(value)
        phrases.append(_phrase(op, operand, item))

    trap_step, trap_delta = -1, 0
    if rng.random() < trap_prob:
        trap_step = rng.randrange(k)
        trap_delta = rng.choice([-10, -2, 2, 10])

    text = (f"{name} starts with {start} {item}, then "
            + ", then ".join(phrases)
            + f". How many {item} does {name} have now?")

    return Problem(pid=pid, start=start, ops=tuple(ops),
                   intermediates=tuple(intermediates), answer=value,
                   text=text, trap_step=trap_step, trap_delta=trap_delta)


def make_problem_set(n: int, seed: int, **kwargs):
    rng = random.Random(f"problems-{seed}")
    return [make_problem(pid, rng, **kwargs) for pid in range(n)]
