"""End-to-end pipeline: validate -> fit final model -> write predictions -> check with score.py.

    python src/train.py
Outputs: validation_predictions.csv, december_predictions.csv, outputs/validation_report.json
"""
from __future__ import annotations

import json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import TARGET, build_features, clean, date_level_signals, load
from model import FINAL_PARAMS, SEED, fit_lgb, flag_outliers, metrics, predict

warnings.filterwarnings("ignore")
N_SEEDS = 3


def december_frame(chart: pd.DataFrame, train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """Give the 31 chart rows the features the model needs, without touching the 7-column file.

    - lat/lon: the (fixed) coordinates the data uses for each city
    - market_index / quote_signal: per-date medians over all loads (validation.csv covers December).
      The chart rows have no per-load quote_signal, so they get the date median (qs_dev = 0).
      The Dry-Van-only median was noisier and per-load quote_signal carries ~no signal for Dry Van.
    """
    allrows = pd.concat([train, val])
    coords = {}
    for role in ("pickup", "delivery"):
        g = allrows.groupby(role)[[f"{role}_lat", f"{role}_lon"]].first()
        coords[role] = g
    out = chart.copy(); out["date"] = pd.to_datetime(out["date"])
    for role in ("pickup", "delivery"):
        out[f"{role}_lat"] = out[role].map(coords[role][f"{role}_lat"])
        out[f"{role}_lon"] = out[role].map(coords[role][f"{role}_lon"])
    out["market_index"] = out["date"].map(allrows.groupby("date").market_index.median())
    out["quote_signal"] = out["date"].map(allrows.groupby("date").quote_signal.median())
    assert out[["pickup_lat", "delivery_lat", "market_index", "quote_signal"]].notna().all().all()
    return out


def main() -> None:
    train = load(ROOT / "data/train_test.csv"); val = load(ROOT / "data/validation.csv")
    template = pd.read_csv(ROOT / "data/validation_predictions_template.csv")
    chart = pd.read_csv(ROOT / "data/december_chart_inputs.csv")
    signals = date_level_signals(train, val)
    wmed = train["weight"].abs().median()
    tr = clean(train, signals, wmed); va = clean(val, signals, wmed)
    Xtr, Xva = build_features(tr), build_features(va); y = tr[TARGET]
    report = {}

    # ---- time-based validation (train on the past, test on later months) ----
    folds = [("2025-07-01", "2025-08-31"), ("2025-08-01", "2025-09-30"), ("2025-09-01", "2025-10-31")]
    rows = []
    for start, end in folds:
        a = (tr.date < start).values; b = ((tr.date >= start) & (tr.date <= end)).values
        keep = ~flag_outliers(Xtr[a], y[a])
        m = fit_lgb(Xtr[a][keep], y[a][keep], **FINAL_PARAMS)
        p = predict(m, Xtr[b]); yb = y[b].values
        clean_b = ~flag_outliers(Xtr[b], y[b])
        rpm = (y[a] / tr.distance[a]).groupby(tr.equipment[a]).median()
        pb = (tr.distance[b] * tr.equipment[b].map(rpm)).values
        rows.append({"fold": f"{start[:7]}..{end[:7]}",
                     **{f"model_{k}": v for k, v in metrics(yb[clean_b], p[clean_b]).items()},
                     **{f"model_all_{k}": v for k, v in metrics(yb, p).items()},
                     **{f"baseline_{k}": v for k, v in metrics(yb[clean_b], pb[clean_b]).items()}})
    cv = pd.DataFrame(rows); print(cv.round(2).T.to_string(header=True)); report["cv"] = cv.round(3).to_dict("records")

    # ---- final model on all labeled data (Jan-Oct) ----
    flagged = flag_outliers(Xtr, y); print(f"\ncorrupted training targets removed: {flagged.sum()} ({100*flagged.mean():.2f}%)")
    Xfit, yfit = Xtr[~flagged], y[~flagged]
    models = [fit_lgb(Xfit, yfit, seed=SEED + i, **FINAL_PARAMS) for i in range(N_SEEDS)]
    ens = lambda X: np.exp(np.mean([m.predict(X) for m in models], axis=0))

    pred = pd.DataFrame({"load_id": va["load_id"], "predicted_rate": ens(Xva).round(2)})
    out = template[["load_id"]].merge(pred, on="load_id", how="left")      # keep template order
    assert len(out) == 12000 and out.predicted_rate.notna().all() and (out.predicted_rate > 0).all()
    out.to_csv(ROOT / "validation_predictions.csv", index=False)

    dec = december_frame(chart, train, val)
    dec_clean = clean(dec.assign(weight_=dec.weight), signals, wmed)
    dec_out = chart.copy()
    dec_out["predicted_rate"] = ens(build_features(dec_clean)).round(2)
    dec_out.to_csv(ROOT / "december_predictions.csv", index=False)

    report["validation_pred_summary"] = out.predicted_rate.describe().round(2).to_dict()
    report["train_rate_summary"] = y.describe().round(2).to_dict()
    report["december"] = dec_out.assign(date=dec_out.date.astype(str)).predicted_rate.tolist()
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs/validation_report.json").write_text(json.dumps(report, indent=1))
    print("\nvalidation predictions:", report["validation_pred_summary"])
    print("December:", dec_out.predicted_rate.min(), "-", dec_out.predicted_rate.max())


if __name__ == "__main__":
    main()
