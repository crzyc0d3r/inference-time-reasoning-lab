"""Technique 6: Tree of Thought (arXiv:2305.10601), greedy pruning variant.

At every reasoning step, branch: sample several candidate next steps,
have the process reward model evaluate each candidate, keep only the
best-scored one and continue from there.  Errors are caught at the step
where they happen instead of at the end.

The ceiling is the *evaluator*, not the generator: with a noisy PRM,
wider branching eventually surfaces "lure" steps the PRM deterministically
overrates, so accuracy rises with branching and then bends back down.
"""


def tree_of_thought(problem, solver, prm, branching: int) -> int:
    value = problem.start
    lured = False
    for i in range(problem.num_steps):
        candidates = sorted({solver.propose_step(problem, i, value)
                             for _ in range(branching)})
        best = None
        for cand in candidates:
            score, cand_lured = prm.score_step(problem, i, cand,
                                               parent_lured=lured)
            if best is None or score > best[0]:
                best = (score, cand, cand_lured)
        _, value, lured = best
    return value
