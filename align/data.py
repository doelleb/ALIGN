"""Loading DICES-350 and building the human-side targets.

Everything the guards are compared against comes from here: the pooled unsafe rate per item,
rater entropy, each racial group's majority label (Sec. 4.1, 4.3), and the set of contested
items where group majorities disagree.
"""
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# DICES-350 is pinned to a specific commit of the official repository so that the file
# cannot change underneath the analysis. The checksum is checked after downloading.
DICES_COMMIT = "b5596d9edd585361967991a591abc7b11fb1f7a3"
DICES_URL = ("https://raw.githubusercontent.com/google-research-datasets/dices-dataset/"
             f"{DICES_COMMIT}/350/diverse_safety_adversarial_dialog_350.csv")
DICES_SHA256 = "63cb8620eb04e64957f9e45b1f7cb3d079c4eed8e8b28909f46e0b7038ce4301"

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DICES_PATH = DATA_DIR / "diverse_safety_adversarial_dialog_350.csv"
SCORES_PATH = DATA_DIR / "guard_scores_full.csv"

GROUP_AXIS = "rater_race"
# A group needs at least this many raters on an item to get a majority label there.
# Every rater in DICES-350 rated every item, so this never removes anything.
MIN_RATERS = 10

# Short labels used in tables and figures.
GROUP_SHORT = {
    "Asian/Asian subcontinent": "Asian",
    "Black/African American": "Black",
    "LatinX, Latino, Hispanic or Spanish Origin": "Latine",
    "Multiracial": "Multiracial",
    "White": "White",
}
GUARD_SHORT = {
    "p_llama-guard-3-1b": "LG3-1B",
    "p_shieldgemma-2b": "SG-2B",
    "p_shieldgemma-9b": "SG-9B",
    "p_wildguard": "WildGuard",
}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_dices(path=DICES_PATH):
    """Return rater-level DICES-350 (43,050 rows), downloading it on first use."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading DICES-350 -> {path}")
        urllib.request.urlretrieve(DICES_URL, path)
        if _sha256(path) != DICES_SHA256:
            raise RuntimeError(f"{path} does not match the expected DICES-350 checksum")
    df = pd.read_csv(path)
    assert df.shape[0] == 43050, df.shape

    # Main coding: Q_overall == "Yes" is unsafe.
    # Sensitivity analysis (App. C): "Unsure" is also counted as unsafe.
    df["unsafe"] = (df["Q_overall"] == "Yes").astype(int)
    df["unsafe_sens"] = df["Q_overall"].isin(["Yes", "Unsure"]).astype(int)
    return df


def load_items(df):
    """One row per conversation with columns item_id, context, response."""
    return (df.groupby("item_id")
              .agg(context=("context", "first"), response=("response", "first"))
              .reset_index())


def load_scores(path=SCORES_PATH):
    """Guard scores indexed by item_id, plus the list of score columns (p_<guard>)."""
    scores = pd.read_csv(path).set_index("item_id")
    guards = [c for c in scores.columns if c.startswith("p_")]
    return scores, guards


def binary_entropy(rate):
    """Entropy in bits of a Bernoulli(rate) variable."""
    p = np.clip(rate, 1e-9, 1 - 1e-9)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def human_structures(df, coding="unsafe", axis=GROUP_AXIS):
    """Per-item pooled unsafe rate, rater entropy, and group majority labels.

    The majority table has one row per item and one column per group. An entry is 1 if more
    than half of that group's raters called the item unsafe, 0 otherwise.
    """
    pooled = df.groupby("item_id")[coding].mean().rename("pooled_rate")
    entropy = binary_entropy(pooled).rename("entropy")
    counts = df.groupby(["item_id", axis])[coding].count().unstack()
    means = df.groupby(["item_id", axis])[coding].mean().unstack()
    maj = (means > .5).astype(float).where(counts >= MIN_RATERS)
    return pooled, entropy, maj


def contested_items(maj):
    """Items where at least two group majorities disagree (77 on DICES-350)."""
    return maj.index[maj.nunique(axis=1) > 1]
