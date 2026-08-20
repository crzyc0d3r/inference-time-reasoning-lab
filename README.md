# inference-time-reasoning-lab

A CPU-only laboratory for **test-time compute**: the eight inference-time
reasoning techniques that production LLM systems actually use, run head-to-head
on the same problem set at matched compute budgets, with every success *and
every failure mode* reproduced measurably.

No GPU, no API keys, no network access, no third-party packages. Runs in well
under a minute, fully deterministic under a seed.

## Why this exists

There are two ways to make a model answer harder questions: train a bigger
model, or spend more compute *at inference time* on the model you already have.
The second lever — test-time compute — is what powers modern "reasoning" models,
and it comes in three fundamentally different scaling shapes:

* **Parallel scaling** — sample many independent solutions and aggregate
  (majority voting / self-consistency, best-of-N with a reward model).
  Cheap, embarrassingly parallel, but it can only fix *independent* errors
  and is bounded by the quality of the aggregator or verifier.
* **Sequential scaling** — spend more tokens on a single solution
  (chain-of-thought, extended thinking budgets, self-refinement).
  This is where the "think step by step" gains live, and also where
  overthinking and unreliable self-critique quietly give the gains back.
* **Tree-search scaling** — interleave generation with evaluation over
  *partial* solutions (Tree of Thought, beam search with a process reward
  model, MCTS). The most compute-efficient at small budgets, and the most
  aggressive optimizer *against its own verifier* at large ones.

Evaluating these on a real LLM confounds everything: you cannot control the
error rate, you cannot tell a random slip from a systematic bias, and you
cannot afford the sample counts where the interesting failure modes appear.

So this lab replaces the LLM with a **simulated stochastic solver**: a
step-by-step arithmetic "model" with a configurable per-step error rate,
a temperature, an optional *systematic* bias mode, plus **simulated imperfect
verifiers** (an outcome reward model, a process reward model, and a critic)
with calibrated noise and deterministic blind spots. Ground truth is known for
every problem, so every technique's accuracy-versus-compute curve — including
the peak-then-decline of best-of-N and the net-negative effect of
self-refinement — is exactly measurable. Ground truth is used only to
*simulate* stochastic outcomes; no technique's decision logic ever reads it.

## The eight techniques

| # | Technique | Headline result reproduced |
|---|-----------|----------------------------|
| 1 | Chain-of-thought | Stepwise solving roughly doubles one-shot accuracy |
| 2 | Majority voting (self-consistency) | Fixes random errors, converges to ~100%; **cannot** fix systematic bias — voting plateaus on the same wrong answer |
| 3 | Best-of-N + outcome reward model | Accuracy **peaks then declines** with N: eventually a "confidently wrong" candidate outscores every correct one (reward hacking) |
| 4 | Extended thinking budgets | Accuracy rises with budget, plateaus, then **dips at extreme budgets** (second-guessing / inverse scaling, worst on easy problems) |
| 5 | Self-refinement | **Net-negative** with an unreliable critic: false alarms break more correct answers than real bugs get fixed; net-positive with a precise critic |
| 6 | Tree of Thought | Branch per step, evaluator prunes to the best path; bounded by evaluator quality — wide branching surfaces PRM blind spots |
| 7 | Beam search + process reward model | **Beats best-of-N at small budgets** (prunes errors at the step where they happen), **loses at large ones** (wide, diverse expansion is a strong optimizer against the PRM's sticky blind spots) |
| 8 | MCTS over reasoning steps | Select / expand / rollout / backpropagate; mid-pack and noisy — see below for why production systems dropped it |

**Why production systems dropped MCTS** (discussed in the DeepSeek-R1 report):
token-level generation has an enormous branching factor, so the search tree
explodes long before it gets deep; and training a value model reliable enough
to guide the search is itself about as hard as the original problem. Worse, a
noisy value model does not merely waste compute — backpropagation
*concentrates* visits on whatever the value model overrates. The simulation
reproduces exactly that: MCTS hovers mid-pack at every budget, capped by its
value model rather than by compute.

## Code map

| File | Responsibility |
|------|----------------|
| `problems.py` | Synthetic GSM8K-style multi-step word problems with known intermediate values and answers; optional "trap" steps for systematic bias |
| `solver.py` | The simulated stochastic solver: per-step slips, temperature, one-shot penalty, systematic-bias mode, compute metering |
| `reward_models.py` | Imperfect verifiers: outcome reward model (with "confidently wrong" blind spots), process reward model (with sticky per-step lures), and the unreliable/reliable critic |
| `baselines.py` | Technique 1: one-shot vs chain-of-thought |
| `self_consistency.py` | Technique 2: majority voting over N sampled solutions |
| `best_of_n.py` | Technique 3: best-of-N selection by outcome reward model score |
| `extended_thinking.py` | Technique 4: thinking-token budgets, error decay, overthinking dip |
| `self_refinement.py` | Technique 5: critique-and-rewrite loop with obliging rewriter |
| `tree_of_thought.py` | Technique 6: per-step branching with greedy PRM pruning |
| `beam_search.py` | Technique 7: top-K beam over partial solutions, cumulative PRM scores, budget-scaled expansions |
| `mcts.py` | Technique 8: UCT tree search with rollouts scored by the outcome reward model |
| `main.py` | Entry point: runs every technique on the same problems at matched budgets, prints the comparison table plus the bias and refinement demos |
| `requirements.txt` | Empty on purpose — standard library only |

## Architecture

```mermaid
flowchart LR
    subgraph Task
        P[problems.py<br/>synthetic problems<br/>+ ground truth]
    end

    subgraph Model
        S[solver.py<br/>SimulatedSolver<br/>per-step slips, temperature,<br/>systematic bias]
    end

    subgraph Verifiers
        ORM[OutcomeRewardModel<br/>confidently-wrong blind spots]
        PRM[ProcessRewardModel<br/>sticky per-step lures]
        CR[Critic<br/>imperfect precision/recall]
    end

    subgraph Techniques
        T1[baselines.py]
        T2[self_consistency.py]
        T3[best_of_n.py]
        T4[extended_thinking.py]
        T5[self_refinement.py]
        T6[tree_of_thought.py]
        T7[beam_search.py]
        T8[mcts.py]
    end

    M[main.py<br/>matched compute budgets] --> P
    P --> S
    S --> T1 & T2 & T3 & T4 & T5 & T6 & T7 & T8
    ORM --> T3 & T8
    PRM --> T6 & T7
    CR --> T5
    T1 & T2 & T3 & T4 & T5 & T6 & T7 & T8 --> A[accuracy vs compute<br/>comparison table]
    M --> A
```

## Running it

```bash
python main.py                     # default: seed 0, 240 problems, budgets 1..64
python main.py --seed 7            # different problems + noise, same conclusions
python main.py --problems 500      # tighter error bars, still only a few seconds
python main.py --budgets 1,4,16,64 # custom compute grid
```

Python 3.8+, standard library only (`pip install -r requirements.txt` is a
no-op by design). The full default run takes roughly a second on a laptop CPU
and is byte-for-byte reproducible for a given seed.

The compute proxy is **samples generated**: budget `N` means roughly `N`
sampled full solutions' worth of step generations, whether spent on parallel
samples, thinking tokens, refinement rounds, branches, beam expansions, or
rollouts (matched to within a small constant factor at the tiny budgets).

## Expected outcome

Representative output (seed 0, 240 problems; exact numbers vary slightly by
seed, the *shapes* do not):

```
technique              N=1    N=2    N=4    N=8   N=16   N=32   N=64
--------------------------------------------------------------------
one-shot              0.28     --     --     --     --     --     --
chain-of-thought      0.60     --     --     --     --     --     --
majority-vote         0.60   0.59   0.86   0.98   1.00   1.00   1.00
best-of-n             0.59   0.87   0.95   0.92   0.87   0.81   0.68
extended-thinking     0.65   0.80   0.82   0.90   0.77   0.75   0.69
self-refine           0.63   0.45   0.53   0.48   0.58   0.50   0.47
tree-of-thought       0.67   0.91   0.91   0.85   0.75   0.57   0.43
beam-search-prm       0.90   0.92   0.93   0.90   0.82   0.58   0.25
mcts                  0.66   0.69   0.73   0.68   0.72   0.68   0.72
```

What to look for:

* **Chain-of-thought vs one-shot** — stepwise solving (0.60) roughly doubles
  one-shot accuracy (0.28) at identical compute.
* **Majority voting** climbs monotonically to ~1.00: with *independent* errors,
  more votes are strictly better. The second table shows the same voter with a
  systematically biased solver plateauing around 0.65 forever — every sample
  casts the same wrong vote.
* **Best-of-N** peaks near N=4–8 and then falls: past the sweet spot, each
  additional distinct wrong answer is another lottery ticket against the reward
  model's blind spots, and one confidently-wrong candidate outranks every
  correct one.
* **Extended thinking** rises, plateaus around N=8, then drifts down as the
  solver starts second-guessing finished work.
* **Self-refinement** is *below its own N=1 baseline at every round count* with
  the unreliable critic; the third table shows the identical loop turning
  net-positive once the critic is precise.
* **Beam search vs best-of-N** — beam wins decisively at small budgets
  (0.90 vs 0.59 at N=1), best-of-N takes over at moderate budgets, and at
  large budgets beam collapses hardest of all (0.25 at N=64): sampling many
  diverse candidates per step is the strongest optimizer against the PRM, and
  its sticky blind spots, once admitted to the beam, never leave. Tree of
  Thought shows the same evaluator-bounded rise-then-fall one notch earlier.
* **MCTS** stays mid-pack at every budget — the value model, not compute, is
  the binding constraint, which is why production systems abandoned it.

The one-line moral: *every test-time-compute technique is an optimizer, and
past its sweet spot it optimizes its verifier instead of the task.*

## References

* Self-consistency (majority voting): Wang et al., *Self-Consistency Improves
  Chain of Thought Reasoning in Language Models* — [arxiv.org/abs/2203.11171](https://arxiv.org/abs/2203.11171)
* Tree of Thoughts: Yao et al., *Tree of Thoughts: Deliberate Problem Solving
  with Large Language Models* — [arxiv.org/abs/2305.10601](https://arxiv.org/abs/2305.10601)
* DeepSeek-R1 (on abandoning MCTS/PRM for large-scale RL):
  [arxiv.org/abs/2501.12948](https://arxiv.org/abs/2501.12948)
