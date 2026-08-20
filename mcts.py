"""Technique 8: Monte Carlo Tree Search over reasoning steps.

Classic select / expand / rollout / backpropagate: UCT selection over
candidate intermediate values, random-policy rollouts to a final answer,
and an outcome reward model scoring each rollout.

Why production reasoning systems moved away from this (discussed in the
DeepSeek-R1 report, arXiv:2501.12948): token-level generation has an
enormous branching factor, so the search space explodes; and training a
value model reliable enough to guide the search is itself about as hard
as the original problem.  A noisy value model does not merely waste
compute -- the tree *concentrates* visits on whatever the value model
overrates, which this simulation reproduces at large rollout budgets.
"""

import math

from problems import Problem


class _Node:
    __slots__ = ("step", "value", "parent", "children", "visits", "total")

    def __init__(self, step: int, value: int, parent=None):
        self.step = step
        self.value = value
        self.parent = parent
        self.children = []
        self.visits = 0
        self.total = 0.0

    @property
    def mean(self) -> float:
        return self.total / self.visits if self.visits else 0.0


def _uct(child: _Node, parent: _Node, c: float) -> float:
    return child.mean + c * math.sqrt(math.log(parent.visits + 1) / child.visits)


def mcts_solve(problem: Problem, solver, orm, budget: int,
               c_uct: float = 0.9, max_children: int = 3) -> int:
    k = problem.num_steps
    root = _Node(0, problem.start)

    for _ in range(budget):
        # 1. selection: descend through fully expanded internal nodes
        node = root
        while node.step < k and len(node.children) >= max_children:
            node = max(node.children, key=lambda ch: _uct(ch, node, c_uct))
        # 2. expansion: sample one child (deduplicated on value)
        if node.step < k:
            value = solver.propose_step(problem, node.step, node.value)
            child = next((ch for ch in node.children if ch.value == value), None)
            if child is None:
                child = _Node(node.step + 1, value, node)
                node.children.append(child)
            node = child
        # 3. rollout: finish the solution with the default policy
        value = node.value
        for i in range(node.step, k):
            value = solver.propose_step(problem, i, value)
        reward = orm.score(problem, value)
        # 4. backpropagation
        while node is not None:
            node.visits += 1
            node.total += reward
            node = node.parent

    # answer extraction: follow the most-visited path, finish greedily
    node = root
    while node.children:
        node = max(node.children, key=lambda ch: (ch.visits, ch.total))
    value = node.value
    for i in range(node.step, k):
        value = solver.propose_step(problem, i, value)
    return value
