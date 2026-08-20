"""Imperfect verifiers: outcome reward model, process reward model, critic.

All three are *simulated*: they check whether an answer/step is actually
correct and then emit a noisy score, including deliberate blind spots
("lures") -- specific wrong answers or steps they deterministically
overrate.  Deterministic lures matter: sampling the same wrong answer
twice does not re-roll the reward model, but every *distinct* wrong answer
is a fresh chance to hit a blind spot.  That is exactly why best-of-N
degrades as N grows (reward hacking) and why wide beams get seduced by
the process reward model.
"""

import hashlib
import random


def _unit(*key) -> float:
    """Deterministic pseudo-random float in [0, 1) derived from a key."""
    h = hashlib.md5(":".join(map(str, key)).encode()).hexdigest()
    return int(h[:8], 16) / 0x100000000


def _clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


class OutcomeRewardModel:
    """Scores a *final answer*.

    Correct answers score ~0.72, ordinary wrong answers ~0.40, but a small
    fraction of wrong answers are "confidently wrong" and score ~0.90+.
    Confident-wrong status is fixed per (problem, answer), i.e. it is a
    reproducible blind spot of the verifier, not resampled noise.
    """

    def __init__(self, rng: random.Random, confident_wrong_rate: float = 0.03):
        self.rng = rng
        self.confident_wrong_rate = confident_wrong_rate

    def score(self, problem, answer: int) -> float:
        if answer == problem.answer:
            return _clamp(self.rng.gauss(0.72, 0.05))
        if _unit("orm-lure", problem.pid, answer) < self.confident_wrong_rate:
            return _clamp(0.90 + 0.08 * _unit("orm-lure-mag", problem.pid, answer))
        return _clamp(self.rng.gauss(0.38, 0.10))


class ProcessRewardModel:
    """Scores the latest step of a *partial* solution.

    Correct steps ~0.70, wrong steps ~0.28, except deterministic lures
    (~0.85+).  Lures are "sticky": continuations of a lured line of
    reasoning are much more likely to look plausible too, modelling
    correlated verifier errors along a bad-but-convincing path.
    """

    def __init__(self, rng: random.Random,
                 lure_rate: float = 0.05, sticky_lure_rate: float = 0.5):
        self.rng = rng
        self.lure_rate = lure_rate
        self.sticky_lure_rate = sticky_lure_rate

    def score_step(self, problem, step_index: int, value: int,
                   parent_lured: bool = False):
        """Returns (score, lured_flag)."""
        if value == problem.intermediates[step_index]:
            return _clamp(self.rng.gauss(0.70, 0.15)), False
        rate = self.sticky_lure_rate if parent_lured else self.lure_rate
        if _unit("prm-lure", problem.pid, step_index, value) < rate:
            return _clamp(0.85 + 0.08 * _unit("prm-lure-mag", problem.pid,
                                              step_index, value)), True
        return _clamp(self.rng.gauss(0.28, 0.13)), False


class Critic:
    """A self-critique model with imperfect precision and recall.

    ``flags()`` returns True when the critic claims the answer is wrong.
    The unreliable default flags 35% of *correct* answers (false positives)
    and catches only 50% of wrong ones -- barely better than chance, and
    enough to make self-refinement a net-negative technique
    (see self_refinement.py).
    """

    def __init__(self, rng: random.Random,
                 false_positive_rate: float = 0.35, recall: float = 0.50):
        self.rng = rng
        self.false_positive_rate = false_positive_rate
        self.recall = recall

    @classmethod
    def reliable(cls, rng: random.Random) -> "Critic":
        return cls(rng, false_positive_rate=0.05, recall=0.80)

    def flags(self, problem, answer: int) -> bool:
        if answer == problem.answer:
            return self.rng.random() < self.false_positive_rate
        return self.rng.random() < self.recall
