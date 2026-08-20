"""Technique 5: self-refinement (critique -> rewrite loop).

The solver drafts an answer; a critic says "wrong, redo" or "fine, stop";
flagged answers get rewritten; repeat up to a round budget.

With an unreliable critic this is net-NEGATIVE, reproducing a
well-documented failure: the critic's false positives push the solver to
"fix" correct answers -- and once told something is wrong, the rewriter
feels obliged to change it, usually breaking it -- while flagged wrong
answers are only sometimes actually repaired.  More rounds mean more
damage.  With a high-precision critic the same loop is net-positive;
main.py shows both.
"""

from solver import slip

FIX_PROB = 0.30           # flagged wrong answer -> rewrite lands on the fix
KEEP_CORRECT_PROB = 0.10  # flagged correct answer -> rewriter re-derives it anyway


def _rewrite(problem, solver, old_answer: int) -> int:
    rng = solver.rng
    if old_answer == problem.answer:
        # The answer was fine, but the critic said otherwise.  The rewriter
        # usually obliges by changing something -- and breaks it.
        if rng.random() < KEEP_CORRECT_PROB:
            return old_answer
        return old_answer + slip(rng)
    # The answer really was wrong; the rewrite fixes it only sometimes.
    if rng.random() < FIX_PROB:
        return problem.answer
    # Otherwise it wanders to a *different* wrong answer (a rewrite that
    # stumbles onto the right value by luck counts as a fix, handled above).
    new_answer = old_answer + slip(rng)
    while new_answer == problem.answer or new_answer == old_answer:
        new_answer = new_answer + slip(rng)
    return new_answer


def self_refine(problem, solver, critic, rounds: int) -> int:
    answer, _ = solver.solve_cot(problem)
    for _ in range(rounds):
        if not critic.flags(problem, answer):
            break                      # critic is satisfied; stop refining
        answer = _rewrite(problem, solver, answer)
    return answer
