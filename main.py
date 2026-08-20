"""Run every inference-time reasoning technique over the same problem set
at matched compute budgets and print a comparison table.

Compute proxy: "budget N" = roughly N sampled full solutions
(solution-equivalents).  Parallel techniques spend it on width (samples,
branches, beams, rollouts); sequential techniques spend it on depth
(thinking tokens, refinement rounds).

Usage:
    python main.py [--seed 0] [--problems 120] [--budgets 1,2,4,8,16,32,64]
"""

import argparse
import random
import time

from problems import make_problem_set
from solver import SimulatedSolver
from reward_models import OutcomeRewardModel, ProcessRewardModel, Critic
from baselines import one_shot, chain_of_thought
from self_consistency import majority_vote
from best_of_n import best_of_n
from extended_thinking import extended_thinking
from self_refinement import self_refine
from tree_of_thought import tree_of_thought
from beam_search import beam_search, beam_config_for_budget
from mcts import mcts_solve

TECHNIQUES = [
    "one-shot",
    "chain-of-thought",
    "majority-vote",
    "best-of-n",
    "extended-thinking",
    "self-refine",
    "tree-of-thought",
    "beam-search-prm",
    "mcts",
]

# Techniques that cannot spend extra compute; only shown at N = 1.
SINGLE_SHOT = ("one-shot", "chain-of-thought")


def run_technique(name: str, problem, n: int, rng: random.Random) -> int:
    solver = SimulatedSolver(rng)
    if name == "one-shot":
        return one_shot(problem, solver)
    if name == "chain-of-thought":
        return chain_of_thought(problem, solver)
    if name == "majority-vote":
        return majority_vote(problem, solver, n)
    if name == "best-of-n":
        return best_of_n(problem, solver, OutcomeRewardModel(rng), n)
    if name == "extended-thinking":
        return extended_thinking(problem, rng, n)
    if name == "self-refine":
        return self_refine(problem, solver, Critic(rng), rounds=n - 1)
    if name == "tree-of-thought":
        return tree_of_thought(problem, solver, ProcessRewardModel(rng),
                               branching=n)
    if name == "beam-search-prm":
        width, expansions, temperature = beam_config_for_budget(n)
        return beam_search(problem, solver, ProcessRewardModel(rng),
                           width, expansions, temperature)
    if name == "mcts":
        return mcts_solve(problem, solver, OutcomeRewardModel(rng), budget=n)
    raise ValueError(f"unknown technique {name!r}")


def accuracy(name: str, problems, n: int, seed: int) -> float:
    correct = 0
    for p in problems:
        # Independent, reproducible randomness per (technique, problem, budget).
        rng = random.Random(f"{seed}:{name}:{p.pid}:{n}")
        if run_technique(name, p, n, rng) == p.answer:
            correct += 1
    return correct / len(problems)


def print_table(title, row_labels, col_labels, cells, col0="technique"):
    width = max(len(col0), max(len(r) for r in row_labels)) + 2
    header = col0.ljust(width) + "".join(f"{c:>7}" for c in col_labels)
    print()
    print(title)
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for label, row in zip(row_labels, cells):
        print(label.ljust(width) + "".join(f"{cell:>7}" for cell in row))
    print("-" * len(header))


def main_table(problems, budgets, seed):
    rows = []
    for name in TECHNIQUES:
        row = []
        for n in budgets:
            if name in SINGLE_SHOT and n != 1:
                row.append("--")
            else:
                row.append(f"{accuracy(name, problems, n, seed):.2f}")
        rows.append(row)
    print_table(
        "Accuracy vs compute budget  (N = sampled solution-equivalents)",
        TECHNIQUES, [f"N={b}" for b in budgets], rows,
    )
    print("one-shot / chain-of-thought take no extra compute (shown at N=1 only).")


def bias_demo(problems, seed):
    budgets = [1, 4, 16, 64]
    labels = ["random errors only", "systematic bias"]
    rows = []
    for label in labels:
        biased = label == "systematic bias"
        row = []
        for n in budgets:
            correct = 0
            for p in problems:
                rng = random.Random(f"{seed}:bias:{label}:{p.pid}:{n}")
                solver = SimulatedSolver(rng, systematic_bias=biased)
                correct += majority_vote(p, solver, n) == p.answer
            row.append(f"{correct / len(problems):.2f}")
        rows.append(row)
    trapped = sum(p.trap_step >= 0 for p in problems)
    print_table(
        f"Majority voting vs error type  "
        f"({trapped}/{len(problems)} problems carry a systematic trap)",
        labels, [f"N={b}" for b in budgets], rows, col0="solver errors",
    )
    print("Voting fixes independent slips, but when errors are systematic every")
    print("sample makes the SAME mistake -- the mode is simply wrong, and more")
    print("votes only make it more confidently wrong.")


def refine_demo(problems, seed):
    round_counts = [0, 1, 2, 3, 4, 5]
    labels = ["unreliable critic", "reliable critic"]
    rows = []
    for label in labels:
        row = []
        for r in round_counts:
            correct = 0
            for p in problems:
                rng = random.Random(f"{seed}:refine:{label}:{p.pid}:{r}")
                solver = SimulatedSolver(rng)
                critic = (Critic(rng) if label == "unreliable critic"
                          else Critic.reliable(rng))
                correct += self_refine(p, solver, critic, rounds=r) == p.answer
            row.append(f"{correct / len(problems):.2f}")
        rows.append(row)
    print_table(
        "Self-refinement: accuracy vs number of critique->rewrite rounds",
        labels, [str(r) for r in round_counts], rows, col0="critic quality",
    )
    print("An unreliable critic makes refinement NET-NEGATIVE: false alarms goad")
    print("the rewriter into breaking correct answers faster than real bugs get")
    print("fixed.  The identical loop with a precise critic is net-positive.")


def parse_budgets(text: str):
    return [int(x) for x in text.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0, help="master random seed")
    ap.add_argument("--problems", type=int, default=240,
                    help="number of synthetic problems")
    ap.add_argument("--budgets", type=parse_budgets, default="1,2,4,8,16,32,64",
                    help="comma-separated compute budgets")
    args = ap.parse_args()
    budgets = (args.budgets if isinstance(args.budgets, list)
               else parse_budgets(args.budgets))

    t0 = time.time()
    problems = make_problem_set(args.problems, args.seed)
    print(f"inference-time-reasoning-lab | seed={args.seed} | "
          f"{len(problems)} problems | budgets={budgets}")
    print(f"example problem: {problems[0].text}  (answer: {problems[0].answer})")

    main_table(problems, budgets, args.seed)
    bias_demo(problems, args.seed)
    refine_demo(problems, args.seed)

    print(f"\ndone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
