"""Arms A0 and A1 on EVERY directed pair of Columbia (no LLM): how much the history input adds on its own.

Run from stage2/:  python experiments/history_baseline.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

STAGE2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE2 / "src"))

from twinconv.engine import logit                                                  # noqa: E402
from twinconv.itembank import load_speed_dating                                    # noqa: E402
from twinconv.readout import HISTORY_COLS, crossfit, folds, metrics, paired_bootstrap  # noqa: E402
from run_conversation import md                                                    # noqa: E402


def main() -> None:
    sd = load_speed_dating()
    d = sd.pairs.dropna(subset=["order"]).reset_index(drop=True)
    g, scheme = folds(d)
    y = d["y"].to_numpy()
    X = np.column_stack([logit(d["a0"]), d[HISTORY_COLS].to_numpy(float)])
    s = {"A0": d["a0"].to_numpy(), "A1": crossfit(X, y, g, C=0.1)}
    out = STAGE2 / "result" / "history_baseline"
    out.mkdir(parents=True, exist_ok=True)
    report = [f"# A0 vs A1 on every directed pair ({time.strftime('%Y-%m-%d %H:%M')})", "",
              f"- {len(d)} directed pairs, 21 waves; A1 cross-fit: {scheme}; a0: {sd.a0_source}",
              f"- first date of the night (no history): {(d['h_n'] == 0).mean():.1%} of rows", "",
              md(metrics(d, s)), "", "Paired bootstrap over choosers:", "",
              md(paired_bootstrap(d, s, [("A1", "A0")], B=1000)), ""]
    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
