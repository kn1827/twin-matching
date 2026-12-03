"""Speed Dating (Columbia form) as an item bank + one record per person.

Only PRE-DATE answers become person values (the same fields Stage 1 uses, plus habits / preferences that
Stage 1 keeps for its baselines). Ratings made during or after a date (attr, like, prob, dec, match, ...) are
never read here: on the twin side the six aspects exist only as `appraisal` items the twin answers itself
about its partner, and the real values stay in `pairs` as labels for the evaluation. The person's own
self-ratings (attr3_1 ... amb3_1) are `style` items: never said, they set how the twin comes across.

Person rows and pair rows come from Stage 1's loader, so person indices are the same as in Stage 1's a0
cross-fit cache. `load_speed_dating` also attaches the leakage-safe history input of every date (history.py).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from twinconv.contract import Item

ROOT = Path(__file__).resolve().parents[3]          # repository root (twin/)
STAGE1_SRC = ROOT / "stage1" / "src"
STAGE1_CACHE = ROOT / "stage1" / "result" / "cache"
SETTING = "a four-minute speed date at a university speed dating event"


def ensure_stage1_path() -> None:
    if str(STAGE1_SRC) not in sys.path:
        sys.path.insert(0, str(STAGE1_SRC))


SCALE10 = ("1-2 (not at all)", "3-4", "5-6", "7-8", "9-10 (very much)")
SCALE10_V = (1.5, 3.5, 5.5, 7.5, 9.5)
POINTS = ("0-9 of 100 points", "10-19 of 100 points", "20-29 of 100 points", "30 or more of 100 points")
POINTS_V = (5.0, 15.0, 25.0, 35.0)
FREQ = ("several times a week", "twice a week", "once a week", "twice a month", "once a month",
        "several times a year", "almost never")
FREQ_V = (7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0)            # higher = more often
AGE = ("22 or younger", "23-25", "26-28", "29-31", "32 or older")
AGE_V = (21.0, 24.0, 27.0, 30.0, 34.0)
RACE = ("Black / African American", "European / Caucasian American", "Latino / Hispanic American",
        "Asian / Pacific Islander / Asian American", "Native American", "Other")
FIELD = ("Law", "Math", "Social Science / Psychology", "Medical Science / Pharmaceuticals / Bio Tech",
         "Engineering", "English / Creative Writing / Journalism", "History / Religion / Philosophy",
         "Business / Economics / Finance", "Education / Academia", "Biological Sciences / Chemistry / Physics",
         "Social Work", "Undergraduate / undecided", "Political Science / International Affairs", "Film",
         "Fine Arts / Arts Administration", "Languages", "Architecture", "Other")
GOAL = ("it seemed like a fun night out", "to meet new people", "to get a date",
        "looking for a serious relationship", "to say I did it", "other")
YESNO = ("no", "yes")

INTERESTS = {"sports": "playing sports / athletics", "tvsports": "watching sports", "exercise": "body building / exercising",
             "dining": "dining out", "museums": "museums / galleries", "art": "art", "hiking": "hiking / camping",
             "gaming": "gaming", "clubbing": "dancing / clubbing", "reading": "reading", "tv": "watching TV",
             "theater": "theater", "movies": "movies", "concerts": "going to concerts", "music": "music",
             "shopping": "shopping", "yoga": "yoga / meditation"}
TRAITS = {"attr": "attractive", "sinc": "sincere", "intel": "intelligent", "fun": "fun", "amb": "ambitious",
          "shar": "sharing my interests and hobbies"}


def _bank() -> list[Item]:
    items = [
        Item("age", "How old are you?", AGE, "public", "public", 1, AGE_V, "I am {v} years old"),
        Item("race", "What is your race / ethnicity?", RACE, "public", "public", 1, (), "I am {v}"),
        Item("field", "What is your field of study?", FIELD, "public", "public", 1, (), "I study {v}"),
    ]
    for k, label in INTERESTS.items():
        items.append(Item(f"int_{k}", f"On a scale of 1-10, how much do you enjoy {label}?", SCALE10, "interests",
                          "disclosable", 1, SCALE10_V, f"my interest in {label} is {{v}} out of 10"))
    items += [
        Item("goal", "What is your primary goal in participating in this event?", GOAL, "habits", "disclosable", 2,
             (), "I came here mainly because {v}"),
        Item("go_out", "How often do you go out (not necessarily on dates)?", FREQ, "habits", "disclosable", 2,
             FREQ_V, "I go out {v}"),
        Item("date", "In general, how frequently do you go on dates?", FREQ, "habits", "disclosable", 2, FREQ_V,
             "I go on dates {v}"),
        Item("exphappy", "How happy do you expect to be with the people you meet tonight (1-10)?", SCALE10,
             "habits", "disclosable", 2, SCALE10_V, "I expect to be {v} out of 10 happy with the people tonight"),
    ]
    for k in ("attr", "sinc", "intel", "fun", "amb"):      # never said: they shape how the twin talks (twin.style)
        items.append(Item(f"self_{k}", f"How would you rate yourself on being {TRAITS[k]} (1-10)?", SCALE10, "self",
                          "style", 2, SCALE10_V, f"I'd rate myself {{v}} out of 10 on being {TRAITS[k]}"))
    for k in ("attr", "sinc", "intel", "fun", "amb", "shar"):
        lab = TRAITS[k].replace("my", "your") if k == "shar" else TRAITS[k]
        items.append(Item(f"pref_{k}", f"Out of 100 points spread over six attributes, how many points do you give "
                          f"to a partner being {lab}?", POINTS, "preferences", "private", 3, POINTS_V,
                          f"in a partner I give {{v}} to being {lab}"))
    items += [
        Item("imprace", "How important is it to you that a partner is of the same racial / ethnic background "
             "(1-10)?", SCALE10, "preferences", "private", 3, SCALE10_V,
             "a partner of my own background matters {v} out of 10 to me"),
        Item("imprelig", "How important is it to you that a partner is of the same religious background (1-10)?",
             SCALE10, "preferences", "private", 3, SCALE10_V,
             "a partner of my own religion matters {v} out of 10 to me"),
    ]
    # appraisal items: how the partner comes across on the six Columbia aspects, judged from the conversation
    # (the twin answers them; never person values). No like, no decision: those are the algorithm's.
    for k in ("attr", "sinc", "intel", "fun", "amb", "shar"):
        stem = ("From the conversation so far, how much do you and your date seem to share interests (1-10)?"
                if k == "shar" else f"From the conversation so far, how {TRAITS[k]} does your date seem (1-10)?")
        items.append(Item(f"app_{k}", stem, SCALE10, "appraisal", "appraisal", 0, SCALE10_V))
    return items


ITEMS: list[Item] = _bank()
BANK: dict[str, Item] = {it.item_id: it for it in ITEMS}
PROFILE_ITEMS = [it for it in ITEMS if it.visibility != "appraisal"]
APPRAISAL_ITEMS = [it for it in ITEMS if it.visibility == "appraisal"]


@dataclass
class PersonRecord:
    pid: str
    row: int                                    # person index in Stage 1's DyadicData
    wave: int
    gender: int | None                          # 1 male, 0 female
    answers: dict[str, int] = field(default_factory=dict)   # item_id -> option index (observed pre-date answers)

    def describe_gender(self) -> str:
        return {1: "man", 0: "woman"}.get(self.gender, "person")


def _bin(x: float, edges: list[float]) -> int | None:
    if x is None or not np.isfinite(x):
        return None
    return int(np.searchsorted(edges, x, side="right"))


def _code(x, n: int) -> int | None:
    try:
        v = int(float(x))
    except (TypeError, ValueError):
        return None
    return v - 1 if 1 <= v <= n else None


def person_answers(rich_row: pd.Series) -> dict[str, int]:
    """Observed pre-date answers of one person (Stage 1 `rich` row, Columbia form) as option indices."""
    a: dict[str, int | None] = {
        "age": _bin(rich_row.get("age"), [22.5, 25.5, 28.5, 31.5]),
        "race": _code(rich_row.get("race"), len(RACE)),
        "field": _code(rich_row.get("field_cd"), len(FIELD)),
        "goal": _code(rich_row.get("goal"), len(GOAL)),
        "go_out": _code(rich_row.get("go_out"), len(FREQ)),
        "date": _code(rich_row.get("date"), len(FREQ)),
        "exphappy": _bin(rich_row.get("exphappy"), [2.5, 4.5, 6.5, 8.5]),
        "imprace": _bin(rich_row.get("imprace"), [2.5, 4.5, 6.5, 8.5]),
        "imprelig": _bin(rich_row.get("imprelig"), [2.5, 4.5, 6.5, 8.5]),
    }
    for k in INTERESTS:
        a[f"int_{k}"] = _bin(rich_row.get(k), [2.5, 4.5, 6.5, 8.5])
    for k in ("attr", "sinc", "intel", "fun", "amb"):
        a[f"self_{k}"] = _bin(rich_row.get(f"{k}3_1"), [2.5, 4.5, 6.5, 8.5])
    for k in ("attr", "sinc", "intel", "fun", "amb", "shar"):
        a[f"pref_{k}"] = _bin(rich_row.get(f"{k}1_1"), [9.5, 19.5, 29.5])
    return {k: v for k, v in a.items() if v is not None}


@dataclass
class SpeedDating:
    persons: list[PersonRecord]
    pairs: pd.DataFrame                         # wave, chooser, chosen, y (dec), match, a0
    a0_source: str
    data: object                                # Stage 1 DyadicData

    def __post_init__(self):
        self.by_row = {p.row: p for p in self.persons}


def latest_a0_cache(dataset: str = "columbia") -> Path | None:
    files = [p for p in STAGE1_CACHE.glob(f"crossfit_{dataset}_*.csv") if not p.name.endswith("_waves.csv")]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def load_speed_dating(a0_path: Path | None = None) -> SpeedDating:
    ensure_stage1_path()
    from stage1.data.speed_dating import ensure_file, load
    from twinconv.history import attach
    data = load(download=False)
    persons = []
    for k, per in enumerate(data.personas):
        persons.append(PersonRecord(pid=per.pid, row=k, wave=int(per.wave), gender=per.gender,
                                    answers=person_answers(data.rich.iloc[k])))
    pairs = attach(data.pairs.copy(), data.index, ensure_file(download=False))
    a0_path = a0_path or latest_a0_cache()
    if a0_path is not None and Path(a0_path).exists():
        c = pd.read_csv(a0_path)[["chooser", "chosen", "a0"]]
        pairs = pairs.merge(c, on=["chooser", "chosen"], how="left")
        src = f"Stage 1 SRRM cross-fit ({Path(a0_path).name})"
    else:
        pairs["a0"] = np.nan
        src = "missing"
    pairs["a0_imputed"] = pairs["a0"].isna()
    if pairs["a0"].isna().any():
        pairs["a0"] = pairs["a0"].fillna(pairs["y"].mean() if src == "missing" else pairs["a0"].mean())
        if src == "missing":
            src = "constant base rate (no Stage 1 cache found: run stage1 first)"
    return SpeedDating(persons, pairs, src, data)


def population_stats(persons: list[PersonRecord]) -> tuple[list[str], np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Mean / covariance of ordinal item values and option frequencies of categorical items over `persons`
    (the training persons of a fold): the partner prior of the engine's belief."""
    ords = [it.item_id for it in PROFILE_ITEMS if it.ordinal]
    X = np.full((len(persons), len(ords)), np.nan)
    for r, p in enumerate(persons):
        for c, iid in enumerate(ords):
            if iid in p.answers:
                X[r, c] = BANK[iid].values[p.answers[iid]]
    m = (~np.isnan(X)).astype(float)
    n_obs = m.sum(axis=0)
    mid = np.array([np.mean(BANK[i].values) for i in ords])
    spread = np.array([np.var(BANK[i].values) for i in ords])     # uniform over the options
    mu = np.where(n_obs > 0, np.nansum(X, axis=0) / np.maximum(n_obs, 1), mid)
    Xc = np.where(np.isnan(X), 0.0, X - mu)
    cov = (Xc.T @ Xc) / np.maximum(m.T @ m - 1, 1)
    np.fill_diagonal(cov, np.where(n_obs > 1, np.diag(cov), spread))
    cov = 0.9 * cov + 0.1 * np.diag(np.diag(cov)) + 1e-3 * np.eye(len(ords))     # shrink toward diagonal
    freqs = {}
    for it in PROFILE_ITEMS:
        if not it.ordinal:
            f = np.ones(len(it.options))
            for p in persons:
                if it.item_id in p.answers:
                    f[p.answers[it.item_id]] += 1
            freqs[it.item_id] = f / f.sum()
    return ords, mu, cov, freqs
