"""Validation experiments: time-based holdout + expanding-window CV, baselines vs LightGBM."""
from __future__ import annotations

import sys, warnings
import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("src", 1)[0] + "src")
from features import TARGET, build_features, clean, date_level_signals, load
from model import SEED, fit_lgb, flag_outliers, metrics, predict

warnings.filterwarnings("ignore")


def main():
    tr = load("data/train_test.csv"); va = load("data/validation.csv")
    sig = date_level_signals(tr, va)
    wmed = tr["weight"].abs().median()
    tr = clean(tr, sig, wmed)
    y_all = tr[TARGET]

    def run(train_mask, test_mask, label, use_qs=True, drop_out=True, objective="huber", drop_geo=False):
        Xa = build_features(tr, use_qs)
        if drop_geo:
            Xa = Xa.drop(columns=["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"])
        Xt, yt = Xa[train_mask], y_all[train_mask]
        if drop_out:
            keep = ~flag_outliers(Xt, yt)
            Xt, yt = Xt[keep], yt[keep]
        m = fit_lgb(Xt, yt, objective=objective)
        p = predict(m, Xa[test_mask]); y = y_all[test_mask]
        return metrics(y, p), p

    # --- 1. time holdout: train Jan-Aug, test Sep-Oct (mimics the Nov-Dec gap) ---
    trm = tr.date < "2025-09-01"; tem = ~trm
    rows = {}
    # baseline: median rate-per-mile per equipment
    rpm = (y_all[trm] / tr.distance[trm]).groupby(tr.equipment[trm]).median()
    pb = tr.distance[tem] * tr.equipment[tem].map(rpm)
    rows["baseline rpm-by-equipment"] = metrics(y_all[tem], pb)
    # honest 'clean' view: holdout rows that are not corrupted targets
    flag_hold = flag_outliers(build_features(tr, True)[tem], y_all[tem])
    print(f"holdout rows flagged as corrupted targets: {flag_hold.sum()} ({100*flag_hold.mean():.2f}%)")
    variants = {
        "lgb huber, +quote_signal, drop outliers": dict(),
        "lgb huber, NO quote_signal, drop outliers": dict(use_qs=False),
        "lgb huber, NO quote_signal, keep outliers": dict(use_qs=False, drop_out=False),
        "lgb L2, NO quote_signal, drop outliers": dict(use_qs=False, objective="regression"),
        "lgb huber, NO qs, NO lat/lon": dict(use_qs=False, drop_geo=True),
    }
    preds = {}
    for k, kw in variants.items():
        rows[k], preds[k] = run(trm, tem, k, **kw)
    res = pd.DataFrame(rows).T.round(3); print("\n=== Holdout Sep-Oct (all rows) ==="); print(res.to_string())
    yh = y_all[tem].values
    rows_c = {"baseline rpm-by-equipment": metrics(yh[~flag_hold], pb.values[~flag_hold])}
    for k, p in preds.items():
        rows_c[k] = metrics(yh[~flag_hold], p[~flag_hold])
    print("\n=== Holdout Sep-Oct (excluding corrupted-target rows) ==="); print(pd.DataFrame(rows_c).T.round(3).to_string())

    # --- 2. expanding window CV with the chosen config ---
    print("\n=== Expanding-window CV (chosen config: huber, no quote_signal, drop outliers) ===")
    out = []
    for start, end in [("2025-07-01", "2025-08-31"), ("2025-08-01", "2025-09-30"), ("2025-09-01", "2025-10-31")]:
        a = tr.date < start; b = (tr.date >= start) & (tr.date <= end)
        mm, _ = run(a, b, "cv", use_qs=False)
        rp = (y_all[a] / tr.distance[a]).groupby(tr.equipment[a]).median()
        mb = metrics(y_all[b], tr.distance[b] * tr.equipment[b].map(rp))
        out.append({"fold": f"{start[:7]}..{end[:7]}", **{f"lgb_{k}": v for k, v in mm.items()},
                    "base_MAE": mb["MAE"], "base_MAPE": mb["MAPE"]})
    print(pd.DataFrame(out).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
