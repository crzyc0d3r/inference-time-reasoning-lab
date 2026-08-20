"""Technique 4: extended thinking budgets (sequential test-time compute).

A "thinking token" budget is spread across the reasoning steps; more
tokens per step means fewer slips (per-step error decays exponentially
towards a floor).  Past the sweet spot accuracy plateaus -- the floor is
set by the model, not the budget.  At extreme budgets it dips slightly:
the solver starts second-guessing finished work and occasionally revises
a correct answer into a wrong one.  Short, easy problems suffer the most
tinkering, mirroring the inverse-scaling behaviour reported for
overthinking on simple tasks.
"""

import math

from problems import apply_op
from solver import slip

TOKENS_PER_BUDGET_UNIT = 64   # 1 sample-equivalent of compute = 64 thinking tokens
ERROR_FLOOR = 0.035
ERROR_SCALE = 0.50
ERROR_DECAY_TOKENS = 6.0
SECOND_GUESS_ONSET = 60.0     # tokens-per-step where overthinking kicks in
SECOND_GUESS_SLOPE = 3e-4
SECOND_GUESS_CAP = 0.12


def extended_thinking(problem, rng, budget_units: int) -> int:
    tokens = TOKENS_PER_BUDGET_UNIT * budget_units
    per_step_tokens = tokens / problem.num_steps
    err = ERROR_FLOOR + ERROR_SCALE * math.exp(-per_step_tokens / ERROR_DECAY_TOKENS)

    value = problem.start
    for op, operand in problem.ops:
        value = apply_op(value, op, operand)
        if rng.random() < err:
            value += slip(rng, operand)

    # Overthinking: with a huge leftover budget the solver revisits its
    # finished solution and sometimes "fixes" something that wasn't broken.
    second_guess = min(
        SECOND_GUESS_CAP,
        max(0.0, per_step_tokens - SECOND_GUESS_ONSET) * SECOND_GUESS_SLOPE,
    )
    if problem.num_steps <= 3:        # easy problems invite the most tinkering
        second_guess = min(1.5 * SECOND_GUESS_CAP, 1.5 * second_guess)
    if rng.random() < second_guess:
        value += slip(rng)
    return value
