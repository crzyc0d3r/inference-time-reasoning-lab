"""Technique 7: beam search guided by a process reward model (PRM).

Keep the top-K partial solutions ranked by cumulative PRM score, and at
every step expand each survivor with several sampled continuations.

Compute allocation mirrors practice: the width is capped (MAX_WIDTH), so
larger budgets buy more *expansions per step*, sampled at a higher
temperature so the candidates are actually diverse rather than
duplicates.

That allocation explains the characteristic result:

* small budgets  -- beam search beats best-of-N, because bad lines of
  reasoning are pruned at the step where they go wrong instead of
  wasting entire samples;
* large budgets  -- the edge flips.  Sampling many diverse candidates
  per step is a strong optimizer *against the PRM*: sooner or later it
  surfaces a "lure" step the PRM deterministically overrates, and the
  lure's inflated cumulative score keeps it in the beam for good (lures
  are sticky -- see reward_models.ProcessRewardModel).  Best-of-N at its
  mid-budget sweet spot picks a genuinely correct sample instead.  Push
  both to extreme budgets and each is undone by exploiting its own
  verifier (see the table printed by main.py).
"""

MAX_WIDTH = 4
MIN_EXPANSIONS = 2


def beam_config_for_budget(n: int):
    """Match compute: width x expansions x steps ~ n sampled solutions.

    Returns (beam_width, expansions_per_beam, exploration_temperature).
    """
    width = min(MAX_WIDTH, max(1, n // 2))
    expansions = max(MIN_EXPANSIONS, n // width)
    temperature = 1.0 + n / 32.0   # wide searches need diverse candidates
    return width, expansions, temperature


def beam_search(problem, solver, prm, beam_width: int,
                expansions: int = MIN_EXPANSIONS,
                temperature: float = 1.0) -> int:
    old_temperature = solver.temperature
    solver.temperature = temperature
    try:
        # each beam entry: (cumulative_score, value, lured)
        beams = [(0.0, problem.start, False)]
        for i in range(problem.num_steps):
            # Propose children first; each distinct child value is scored
            # exactly once (a PRM assigns one score per partial solution --
            # duplicate samples must not re-roll the verifier's noise).
            proposals = {}   # child value -> (best parent cum, parent lured)
            for cum, value, lured in beams:
                for _ in range(expansions):
                    child = solver.propose_step(problem, i, value)
                    if child not in proposals or cum > proposals[child][0]:
                        proposals[child] = (cum, lured)
            scored = []
            for child in sorted(proposals):
                cum, lured = proposals[child]
                score, child_lured = prm.score_step(problem, i, child,
                                                    parent_lured=lured)
                scored.append((cum + score, child, child_lured))
            scored.sort(key=lambda t: (-t[0], t[1]))
            beams = scored[:beam_width]
        return max(beams, key=lambda t: t[0])[1]
    finally:
        solver.temperature = old_temperature
