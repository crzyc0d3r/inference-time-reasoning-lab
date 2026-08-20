"""Technique 3: best-of-N with an (imperfect) outcome reward model.

Generate N candidate solutions, keep the one the reward model scores
highest.  At small N this beats majority voting per-sample: the reward
model usually separates right from wrong.  At large N accuracy *falls*:
every distinct wrong answer is a fresh chance to hit one of the reward
model's blind spots, and a single "confidently wrong" candidate (scored
~0.90+) outranks every genuinely correct one.  This is reward hacking by
search: the optimizer is optimizing the proxy, not the truth.
"""


def best_of_n(problem, solver, orm, n: int) -> int:
    best_answer, best_score = None, float("-inf")
    for _ in range(n):
        answer, _ = solver.solve_cot(problem)
        score = orm.score(problem, answer)
        if score > best_score:
            best_answer, best_score = answer, score
    return best_answer
