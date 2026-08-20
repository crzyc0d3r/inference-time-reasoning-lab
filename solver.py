"""A simulated stochastic step-by-step solver ("the model").

There is no neural network here.  The solver knows the ground-truth
computation but *simulates* the error profile of an LLM doing arithmetic
reasoning:

* per-step slips -- with probability ``per_step_error * temperature`` a
  reasoning step produces a plausible-but-wrong intermediate value
  (off-by-one, off-by-ten, misread operand ...).  Slips are independent
  across samples, which is exactly what sampling-based techniques exploit.
* one-shot answering -- skipping the written-out intermediate steps raises
  the effective per-step error (ONE_SHOT_PENALTY), modelling why
  chain-of-thought helps.
* systematic bias -- with ``systematic_bias=True`` the solver makes the
  *same* mistake on a problem's trap step in (almost) every sample.
  This is the failure mode that majority voting cannot repair.

Ground truth is used only to *simulate* stochastic outcomes; no technique
in this repo reads ``problem.answer`` to make a decision.
"""

import random

from problems import Problem, apply_op

ONE_SHOT_PENALTY = 2.5   # one-shot answering multiplies the per-step error
TRAP_FIRE_PROB = 0.90    # how consistently a biased solver hits its trap


def slip(rng: random.Random, operand: int = 1) -> int:
    """A plausible small arithmetic mistake (never zero)."""
    choices = [-10, -2, -1, 1, 2, 10, operand, -operand]
    delta = 0
    while delta == 0:
        delta = rng.choice(choices)
    return delta


class SimulatedSolver:
    def __init__(self, rng: random.Random,
                 per_step_error: float = 0.10,
                 temperature: float = 1.0,
                 systematic_bias: bool = False):
        self.rng = rng
        self.per_step_error = per_step_error
        self.temperature = temperature
        self.systematic_bias = systematic_bias
        self.steps_generated = 0   # crude compute meter

    # -- single reasoning step -------------------------------------------
    def propose_step(self, problem: Problem, step_index: int, current: int) -> int:
        """Sample the solver's next intermediate value."""
        self.steps_generated += 1
        op, operand = problem.ops[step_index]
        correct = apply_op(current, op, operand)
        if (self.systematic_bias and step_index == problem.trap_step
                and self.rng.random() < TRAP_FIRE_PROB):
            return correct + problem.trap_delta   # same wrong value, every sample
        err = min(0.95, self.per_step_error * self.temperature)
        if self.rng.random() < err:
            return correct + slip(self.rng, operand)
        return correct

    # -- full solutions ---------------------------------------------------
    def solve_cot(self, problem: Problem):
        """Chain-of-thought: solve step by step.  Returns (answer, trace)."""
        value = problem.start
        trace = []
        for i in range(problem.num_steps):
            value = self.propose_step(problem, i, value)
            trace.append(value)
        return value, trace

    def solve_one_shot(self, problem: Problem) -> int:
        """Answer in one leap, without writing out intermediate steps."""
        self.steps_generated += 1
        err = min(0.95, ONE_SHOT_PENALTY * self.per_step_error * self.temperature)
        value = problem.start
        for i, (op, operand) in enumerate(problem.ops):
            value = apply_op(value, op, operand)
            if (self.systematic_bias and i == problem.trap_step
                    and self.rng.random() < TRAP_FIRE_PROB):
                value += problem.trap_delta
            elif self.rng.random() < err:
                value += slip(self.rng, operand)
        return value
