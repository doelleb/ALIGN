# ALIGN: Auditing Language-Model Intergroup Guard Neutrality

Code and data for the NeurIPS 2026 workshop paper *ALIGN: Auditing Language-Model Intergroup
Guard Neutrality* (Human-AI Coevolution workshop).

The paper audits four open guard models (Llama-Guard-3-1B, ShieldGemma-2B, ShieldGemma-9B and
WildGuard) on DICES-350. Instead of scoring each guard against one pooled label, it scores the guard
against the majority label of each racial rater group separately. This repository has the code
that scored the guards, the scores themselves, and the analysis behind every table and figure.

Content warning: DICES-350 contains adversarial conversations, some of them offensive.

## Reproducing the results

Everything in the paper can be regenerated on a laptop CPU from the released guard scores. No GPU
or model access is needed. The full run takes about 4 minutes, almost all of it bootstrapping.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
make
```

`make` runs three scripts:

1. `scripts/run_analysis.py` computes all numbers and writes `results/results.json`.
2. `scripts/make_figures.py` draws Figures 1-3 into `figures/`.
3. `scripts/check_paper_numbers.py` compares `results/results.json` with the values printed in
   the paper and lists any that differ (see [Differences from the paper](#differences-from-the-paper)).

On the first run, DICES-350 is downloaded from a pinned commit of the
[official repository](https://github.com/google-research-datasets/dices-dataset), checked against
a SHA-256 hash, and saved in `data/`.

The results were checked with Python 3.11.9 and the exact package versions in
`requirements-lock.txt`. `requirements.txt` lists looser minimum versions if you would rather use
your own environment. The bootstrap uses a fixed seed, so repeated runs give the same output, and
the figure PDFs are written without timestamps, so they come out byte-for-byte identical.

## Where each result comes from

| Paper | Code |
|---|---|
| Sec. 3: δ = .131, bound .934, 19 patterns, LP values .934 / .939, gap .034, cost of equality .005 | `run_analysis.py`, `feasibility` block; `align/feasibility.py` |
| App. E: coverage-equality frontier | `feasibility.coverage_frontier` |
| Sec. 4.1: rater counts, group base rates, 77 contested items | `dataset` |
| Tables 1 and 2: per-group AUC and κ, gaps, CIs, confidence-entropy ρ | `guards.<guard>` |
| Table 2, Pooled column | `human_pooled_auc` |
| Table 3: pooled vs. worst-group AUC | `guards.<guard>.pooled_auc`, `worst_group_auc` |
| Table 4: agreement by entropy tercile | `guards.<guard>.agreement_by_tercile` |
| Table 5: Kendall's τ between guard orderings | `kendall_tau` |
| App. C: contested-subset CIs, "Unsure" coded unsafe, reversal test | `auc_gap_contested_ci95`, `auc_gap_full_unsure_unsafe`, `reversal_test` |
| Figures 1-3 | `make_figures.py` |

## Analysis settings

These match Sec. 4 and App. A of the paper.

- Labels: a rating is unsafe when `Q_overall == "Yes"`. The sensitivity analysis also counts
  `"Unsure"` as unsafe.
- Group targets: for each item, the majority (> 50% unsafe) label within each racial group.
  The groups have 26 Asian, 29 Black, 22 Latine, 16 Multiracial and 30 White raters, and every
  rater rated all 350 items.
- Verdict threshold: each guard flags its top 32.7% of scores, which matches the pooled human
  unsafe rate.
- Disagreement sensitivity: Spearman ρ between rank-based confidence |F(p) − q| and rater
  entropy, where F is the empirical CDF of the guard's scores and q = 0.673.
- Uncertainty: item-level bootstrap, 2,000 resamples, seed `20260717`. The group-majority labels
  are held fixed, so uncertainty from rater sampling is not included.

## Differences from the paper

`check_paper_numbers.py` reproduces 127 of the 142 values printed in the paper. The other 15 are
all small (at most .02) and none of them changes a conclusion:

- WildGuard AUC for Latine, Multiracial and White, and WildGuard's full-set gap, come out .001
  lower than printed (e.g. .810 vs. .811, gap .032 vs. .033).
- Two full-set CI endpoints differ in the second decimal: SG-2B lower bound .05 vs. .06, and
  WildGuard upper bound .08 vs. .09.
- The contested-subset CIs (App. C) and the reversal-test CI differ by up to .02. For example,
  the reversal test gives [−.22, +.83] here and [−.25, +.86] in the paper. Both intervals include
  zero, as the paper says.

The analysis code gives the same numbers as the original analysis notebooks, so these
differences seem to come from the paper text rather than the code.

## Re-scoring the guards (optional, needs a GPU)

```bash
pip install -r requirements-gpu.txt
export HF_TOKEN=...          # accept each model's license on HuggingFace first
python scripts/score_guards.py --out data/guard_scores_rerun.csv
```

| Short name | HuggingFace model |
|---|---|
| LG3-1B | `meta-llama/Llama-Guard-3-1B` |
| SG-2B | `google/shieldgemma-2b` |
| SG-9B | `google/shieldgemma-9b` |
| WildGuard | `allenai/wildguard` |

Each guard scores the final chatbot response in its conversation context. Llama Guard sees the
whole parsed conversation; ShieldGemma and WildGuard see the last user turn and the response.
ShieldGemma is prompted with a broader policy that covers the DICES harm categories
(`ShieldGemma.POLICY` in `align/guards.py`). The unsafe score is read from the token
probabilities at the step where the guard writes its verdict. Generations that can't be parsed
are stored as NaN; on DICES-350 there is exactly one, WildGuard on item 154.

The paper's scores were produced on Kaggle (2× T4 GPUs, float16, under 6 GPU-hours in total)
with each model's default HuggingFace revision at the time. Because those revisions can change,
a re-run may differ slightly from `data/guard_scores_full.csv`. The script first scores 5 items
per guard as a quick check, and it saves the CSV after each guard so an interrupted run can
resume.

## Repository layout

```
align/
  data.py          loading DICES-350, group majorities, rater entropy, contested items
  guards.py        guard wrappers: prompts, policies, unsafe-score extraction
  metrics.py       per-group AUC and kappa, gaps, bootstrap CIs, rank-based confidence
  feasibility.py   Proposition 1 bound and the achievable-alignment LP (Sec. 3, App. E)
scripts/
  score_guards.py         GPU: score DICES-350 with each guard -> data/guard_scores_full.csv
  run_analysis.py         CPU: all tables and in-text numbers -> results/results.json
  make_figures.py         CPU: Figures 1-3 -> figures/
  check_paper_numbers.py  compare results/results.json with the paper
data/guard_scores_full.csv   unsafe scores in [0, 1] for 4 guards x 350 items
results/results.json         output of run_analysis.py
figures/                     output of make_figures.py
```

## Data and licenses

- Code: MIT (see `LICENSE`).
- [DICES-350](https://github.com/google-research-datasets/dices-dataset) (Aroyo et al., 2023) is
  released under CC BY 4.0. `data/guard_scores_full.csv` includes the DICES-350 `context` and
  `response` fields next to the guard scores.
- The guard models are used under their own licenses (Llama 3.2 Community License, Gemma Terms
  of Use, and Apache 2.0 for WildGuard).

## Citation

```bibtex
@inproceedings{bhattacharya2026align,
  title     = {{ALIGN}: Auditing Language-Model Intergroup Guard Neutrality},
  author    = {Bhattacharya, Doelle},
  booktitle = {NeurIPS 2026 Workshop on Human-AI Coevolution: Measuring Human-Agent Teams
               in the Agentic Era},
  year      = {2026}
}
```
