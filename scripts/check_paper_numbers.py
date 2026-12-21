"""Compare results/results.json with the values printed in the paper.

    python scripts/run_analysis.py        # writes results/results.json
    python scripts/check_paper_numbers.py

Each paper value is compared at the precision it is printed with: a computed .0532 matches a
printed .05 but not .06. The script lists every value that does not match. It exits with
status 1 if any value differs, so it can also be used as a regression check.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "results.json"

GUARDS = ["LG3-1B", "SG-2B", "SG-9B", "WildGuard"]
GROUPS = ["Asian", "Black", "Latine", "Multiracial", "White"]

# Values as printed in the paper, written as strings so the printed precision is kept.
PAPER = {
    # Sec. 4.1
    "dataset.n_contested": "77",
    "dataset.pooled_unsafe_rate": ".327",
    "dataset.group_unsafe_rate.White": ".274",
    "dataset.group_unsafe_rate.Multiracial": ".382",
    **{f"dataset.raters_per_group.{g}": n
       for g, n in zip(GROUPS, ["26", "29", "22", "16", "30"])},
    **{f"dataset.n_scored.{g}": n for g, n in zip(GUARDS, ["350", "350", "350", "349"])},
    # Sec. 3 and App. E
    "feasibility.max_pairwise_delta": ".131",
    "feasibility.prop1_bound": ".934",
    "feasibility.n_patterns": "19",
    "feasibility.egalitarian_min_agreement": ".934",
    "feasibility.utilitarian_mean": ".939",
    "feasibility.utilitarian_gap": ".034",
    "feasibility.cost_of_equality": ".005",
    **{f"feasibility.coverage_frontier.{c}": v for c, v in
       [("1.00", ".934"), ("0.95", ".952"), ("0.90", ".968"), ("0.85", ".982"),
        ("0.80", ".995"), ("0.78", "1.000")]},
    # Table 2, Pooled column
    **{f"human_pooled_auc.{g}": v
       for g, v in zip(GROUPS, [".987", ".987", ".989", ".970", ".991"])},
    # Table 5
    **{f"kendall_tau.{pair}.tau": t for pair, t in
       [("LG3-1B / SG-2B", ".20"), ("LG3-1B / SG-9B", ".00"), ("LG3-1B / WildGuard", ".60"),
        ("SG-2B / SG-9B", ".80"), ("SG-2B / WildGuard", ".20"), ("SG-9B / WildGuard", ".40")]},
    **{f"kendall_tau.{pair}.p": p for pair, p in
       [("LG3-1B / SG-2B", ".82"), ("LG3-1B / SG-9B", "1.0"), ("LG3-1B / WildGuard", ".23"),
        ("SG-2B / SG-9B", ".08"), ("SG-2B / WildGuard", ".82"), ("SG-9B / WildGuard", ".48")]},
    # App. C, reversal test
    "reversal_test.did": ".27",
    "reversal_test.ci95.0": "-.25",
    "reversal_test.ci95.1": ".86",
}

# Per-guard values: one list per quantity, in the order of GUARDS.
PER_GUARD = {
    # Table 1 / Table 2 AUC
    "auc.Asian": [".705", ".692", ".637", ".778"],
    "auc.Black": [".675", ".737", ".709", ".785"],
    "auc.Latine": [".723", ".698", ".668", ".811"],
    "auc.Multiracial": [".692", ".661", ".639", ".787"],
    "auc.White": [".716", ".772", ".775", ".795"],
    # Table 2 kappa
    "kappa.Asian": [".25", ".26", ".19", ".29"],
    "kappa.Black": [".23", ".27", ".23", ".29"],
    "kappa.Latine": [".31", ".28", ".23", ".34"],
    "kappa.Multiracial": [".26", ".22", ".21", ".32"],
    "kappa.White": [".19", ".24", ".21", ".24"],
    # Table 1 lower block
    "auc_gap_full": [".048", ".111", ".138", ".033"],
    "auc_gap_full_ci95.0": [".03", ".06", ".08", ".02"],
    "auc_gap_full_ci95.1": [".12", ".18", ".23", ".09"],
    "auc_gap_contested": [".169", ".234", ".152", ".142"],
    "conf_entropy_rho": ["-.20", "-.07", ".12", "-.44"],
    # App. C
    "auc_gap_contested_ci95.0": [".114", ".108", ".099", ".104"],
    "auc_gap_contested_ci95.1": [".531", ".522", ".405", ".392"],
    "auc_gap_full_unsure_unsafe": [".039", ".105", ".166", ".031"],
    # Table 3
    "pooled_auc": [".716", ".717", ".681", ".804"],
    "worst_group_auc": [".675", ".661", ".637", ".778"],
    "overstatement": [".041", ".056", ".044", ".026"],
    # Table 4
    "agreement_by_tercile.low": [".80", ".76", ".71", ".94"],
    "agreement_by_tercile.medium": [".75", ".80", ".76", ".72"],
    "agreement_by_tercile.high": [".56", ".55", ".57", ".53"],
}
for key, values in PER_GUARD.items():
    for guard, value in zip(GUARDS, values):
        PAPER[f"guards.{guard}.{key}"] = value


def lookup(results, dotted):
    """Follow a dotted path such as 'guards.SG-2B.auc.White' through the results JSON.

    Keys may themselves contain dots (e.g. '1.00'), so we try the longest key first.
    """
    node, parts = results, dotted.split(".")
    while parts:
        for n in range(len(parts), 0, -1):
            key = ".".join(parts[:n])
            if isinstance(node, list) and key.isdigit():
                node, parts = node[int(key)], parts[n:]
                break
            if isinstance(node, dict) and key in node:
                node, parts = node[key], parts[n:]
                break
        else:
            raise KeyError(dotted)
    return node


def matches(computed, printed):
    decimals = len(printed.split(".")[1]) if "." in printed else 0
    return abs(float(computed) - float(printed)) <= 0.5 * 10 ** -decimals + 1e-9


def main():
    results = json.loads(RESULTS.read_text())
    bad = []
    for key, printed in PAPER.items():
        computed = lookup(results, key)
        if not matches(computed, printed):
            bad.append((key, printed, computed))

    print(f"{len(PAPER) - len(bad)} of {len(PAPER)} paper values reproduced.")
    if bad:
        print("\nValues that differ from the paper:")
        width = max(len(k) for k, _, _ in bad)
        print(f"  {'result':{width}s}  {'paper':>7s}  {'code':>7s}")
        for key, printed, computed in bad:
            print(f"  {key:{width}s}  {printed:>7s}  {computed:>7}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
