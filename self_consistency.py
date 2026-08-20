"""Technique 2: majority voting / self-consistency (arXiv:2203.11171).

Sample N chain-of-thought solutions at temperature > 0 and return the
modal final answer.  Independent random slips scatter across many wrong
answers while correct samples pile up on one value, so the mode is right
far more often than any single sample.

The failure mode: systematic bias.  If the solver makes the *same*
mistake in every sample (solver.SimulatedSolver(systematic_bias=True)),
all the votes pile up on the same wrong answer and no amount of extra
sampling helps.  main.py demonstrates both regimes.
"""

from collections import Counter


def majority_vote(problem, solver, n: int) -> int:
    answers = [solver.solve_cot(problem)[0] for _ in range(n)]
    return Counter(answers).most_common(1)[0][0]
