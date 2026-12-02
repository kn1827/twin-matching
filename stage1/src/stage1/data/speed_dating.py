"""Speed Dating data (Fisman, Iyengar, Kamenica & Simonson 2006; 21 waves, Columbia Business School,
2002-2004): the original "Speed Dating Data.csv" (Columbia; Gelman's ARM site), one row per directed date
with person ids (iid, pid), wave, goal, field code and every survey item. It is the single dataset of the
project, stored at <repo>/data/speed_dating/columbia_speed_dating.csv and shared by all three stages.

Only PRE-DATE fields are used: no rating made during or after the date (attr_o, like, prob, met,
*_partner, guess_prob_liked, ...) and no appearance field enters Stage 1. The label is the directed
decision (`dec` / `decision`); `match` is both decisions = 1.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from stage1.features import N_INTERESTS, Persona, PersonTable

COLUMBIA_URL = "https://www.stat.columbia.edu/~gelman/arm/examples/speed.dating/Speed%20Dating%20Data.csv"
DEFAULT_DIR = Path(__file__).resolve().parents[4] / "data" / "speed_dating"
FILE = "columbia_speed_dating.csv"

INTERESTS = ("sports", "tvsports", "exercise", "dining", "museums", "art", "hiking", "gaming", "clubbing",
             "reading", "tv", "theater", "movies", "concerts", "music", "shopping", "yoga")
GOAL_CODES = ("fun_night", "meet_new", "get_date", "serious", "say_did", "other")     # Columbia goal 1..6


@dataclass
class DyadicData:
    name: str
    personas: list[Persona]
    pairs: pd.DataFrame                      # wave, chooser, chosen (person row index), y, match
    rich: pd.DataFrame                       # person-level pre-date fields for the baselines (numeric)
    rich_categorical: tuple[str, ...]
    info: dict = field(default_factory=dict)
    sha256: str = ""

    def __post_init__(self):
        self.table = PersonTable.from_personas(self.personas)
        self.index = {p.pid: k for k, p in enumerate(self.personas)}

    @property
    def waves(self) -> np.ndarray:
        return np.sort(self.pairs["wave"].unique())


def ensure_file(directory: Path = DEFAULT_DIR, download: bool = True) -> Path:
    path = Path(directory) / FILE
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} is missing; download it from {COLUMBIA_URL}")
        import urllib.request
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {COLUMBIA_URL} -> {path}", flush=True)
        urllib.request.urlretrieve(COLUMBIA_URL, path)
    return path


def load(directory: Path = DEFAULT_DIR, download: bool = True) -> DyadicData:
    return load_columbia(ensure_file(directory, download))


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _num(v) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return np.nan
    return f


def _norm_weights(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Stated-preference points rescaled to sum to 100 (waves 6-9 used a 1-10 scale)."""
    w = df[cols].astype(float)
    tot = w.sum(axis=1, min_count=1)
    return w.div(tot.where(tot > 0), axis=0) * 100


# ---------------------------------------------------------------------------------------- Columbia
def load_columbia(path: Path) -> DyadicData:
    d = pd.read_csv(path, encoding="latin-1", low_memory=False).copy()
    for c in ("income", "tuition", "mn_sat"):
        if c in d:
            d[c] = pd.to_numeric(d[c].astype(str).str.replace(",", ""), errors="coerce")
    d = d.copy()
    first = d.sort_values(["iid", "round"] if "round" in d else ["iid"]).groupby("iid", as_index=False).first()
    pref = ["attr1_1", "sinc1_1", "intel1_1", "fun1_1", "amb1_1", "shar1_1"]
    opp = ["attr2_1", "sinc2_1", "intel2_1", "fun2_1", "amb2_1", "shar2_1"]
    first[pref] = _norm_weights(first, pref)
    first[opp] = _norm_weights(first, opp)
    personas = []
    for _, r in first.iterrows():
        goal = None if pd.isna(r["goal"]) else GOAL_CODES[int(r["goal"]) - 1]
        personas.append(Persona(
            pid=str(int(r["iid"])), wave=int(r["wave"]), gender=int(r["gender"]), age=_num(r["age"]),
            field=None if pd.isna(r["field_cd"]) else str(int(r["field_cd"])), goal=goal,
            interests=np.array([_num(r[c]) for c in INTERESTS]),
            self_ratings=np.array([_num(r[c]) for c in ("sinc3_1", "intel3_1", "fun3_1", "amb3_1")]),
        ))
    rich_cols_num = (["age", "imprace", "imprelig", "date", "go_out", "exphappy"] + list(INTERESTS) + pref + opp
                     + ["attr3_1", "sinc3_1", "intel3_1", "fun3_1", "amb3_1"])
    rich = first[rich_cols_num].astype(float).copy()
    rich["gender"] = first["gender"].astype(float)
    rich["race"] = first["race"].astype("Int64").astype(str).replace("<NA>", "nan")
    rich["field_cd"] = first["field_cd"].astype("Int64").astype(str).replace("<NA>", "nan")
    rich["goal"] = first["goal"].astype("Int64").astype(str).replace("<NA>", "nan")
    rich["career_c"] = first["career_c"].astype("Int64").astype(str).replace("<NA>", "nan")
    rich.index = range(len(rich))
    idx = {str(int(i)): k for k, i in enumerate(first["iid"])}
    rows = d[d["pid"].notna()].copy()
    rows["pid_s"] = rows["pid"].astype(int).astype(str)
    rows = rows[rows["pid_s"].isin(idx)]
    pairs = pd.DataFrame({
        "wave": rows["wave"].astype(int).values,
        "chooser": rows["iid"].astype(int).astype(str).map(idx).values,
        "chosen": rows["pid_s"].map(idx).values,
        "y": rows["dec"].astype(int).values,
        "match": rows["match"].astype(int).values,
    }).drop_duplicates(["chooser", "chosen"]).reset_index(drop=True)
    info = {"rows": int(len(d)), "pairs": int(len(pairs)), "persons": len(personas),
            "dropped_rows_without_partner": int(len(d) - len(pairs))}
    return DyadicData("columbia", personas, pairs, rich, ("race", "field_cd", "goal", "career_c"),
                      info=info, sha256=_sha(path))
