"""Sanity tests for the submission files. Run after `python src/train.py`:  pytest -q"""
import json, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_validation_predictions_format_and_order():
    p = pd.read_csv(ROOT / "validation_predictions.csv")
    t = pd.read_csv(ROOT / "data/validation_predictions_template.csv")
    assert list(p.columns) == ["load_id", "predicted_rate"]
    assert len(p) == 12000 and p.load_id.is_unique
    assert p.load_id.tolist() == t.load_id.tolist(), "must keep template order"
    assert p.predicted_rate.notna().all() and np.isfinite(p.predicted_rate).all() and (p.predicted_rate > 0).all()


def test_prediction_distribution_is_plausible():
    p = pd.read_csv(ROOT / "validation_predictions.csv").merge(pd.read_csv(ROOT / "data/validation.csv"), on="load_id")
    tr = pd.read_csv(ROOT / "data/train_test.csv")
    assert 0.8 < p.predicted_rate.median() / tr.posted_rate.median() < 1.2
    # rate must rise with distance and differ by equipment in the expected order
    assert p[["predicted_rate", "distance"]].corr().iloc[0, 1] > 0.9
    m = p.groupby("equipment").apply(lambda s: (s.predicted_rate / s.distance).median())
    assert m["Dry Van"] < m["Flatbed"] < m["Reefer"] * 1.02
    # loads with unseen cities / missing or negative weight must still get sane predictions
    seen = set(tr.pickup) | set(tr.delivery)
    odd = p[~p.pickup.isin(seen) | ~p.delivery.isin(seen) | p.weight.isna() | (p.weight < 0)]
    assert len(odd) > 1000
    assert 0.8 < (odd.predicted_rate / odd.distance).median() / (p.predicted_rate / p.distance).median() < 1.25


def test_december_file_unchanged_inputs_and_shape():
    d = pd.read_csv(ROOT / "december_predictions.csv"); t = pd.read_csv(ROOT / "data/december_chart_inputs.csv")
    assert list(d.columns) == list(t.columns) and len(d) == 31
    assert d.drop(columns="predicted_rate").equals(t.drop(columns="predicted_rate"))
    assert (d.predicted_rate > 0).all()
    assert 600 < d.predicted_rate.mean() < 1100            # ~360 mi dry van lane
    assert d.predicted_rate.max() / d.predicted_rate.min() < 1.3   # no wild jumps
    assert d.predicted_rate.nunique() > 20                  # not a flat line


def test_no_calendar_leakage_features():
    from features import build_features, clean, date_level_signals, load
    tr = load(ROOT / "data/train_test.csv"); va = load(ROOT / "data/validation.csv")
    X = build_features(clean(tr, date_level_signals(tr, va), tr.weight.abs().median()))
    assert not {"date", "month", "day_of_year", "load_id", "posted_rate"} & set(X.columns)


def test_cleaning_keeps_all_rows_and_fixes_problems():
    from features import clean, date_level_signals, load
    tr = load(ROOT / "data/train_test.csv"); va = load(ROOT / "data/validation.csv")
    c = clean(va, date_level_signals(tr, va), tr.weight.abs().median())
    assert len(c) == 12000 and c.weight.min() >= 5000 and c.weight.notna().all() and c.market_index.notna().all()


def test_official_scorer_passes(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "score.py"), "--predictions", str(ROOT / "validation_predictions.csv"),
                        "--december-predictions", str(ROOT / "december_predictions.csv"), "--output-dir", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "candidate_december.png").is_file()


def test_model_beats_baseline_in_time_validation():
    rep = json.loads((ROOT / "outputs/validation_report.json").read_text())
    for f in rep["cv"]:
        assert f["model_MAE"] < 0.6 * f["baseline_MAE"], f
