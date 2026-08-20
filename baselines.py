"""Technique 1 (plus the zero-extra-compute baseline): one-shot vs
chain-of-thought.

One-shot answers in a single leap; chain-of-thought writes out every
intermediate step, which (in the simulated solver) lowers the effective
per-step error rate.  Every other technique in this repo builds on
chain-of-thought samples.
"""


def one_shot(problem, solver) -> int:
    return solver.solve_one_shot(problem)


def chain_of_thought(problem, solver) -> int:
    answer, _trace = solver.solve_cot(problem)
    return answer
