# Freight Rate Prediction Challenge

Predicts `posted_rate` for 12,000 validation loads with LightGBM, validated with time-ordered folds.

## Run
```bash
python -m venv .venv && .venv/Scripts/activate      # (source .venv/bin/activate on macOS/Linux)
python -m pip install -r requirements.txt
# put the data in data/: train_test.csv, validation.csv, validation_predictions_template.csv, december_chart_inputs.csv
python src/train.py          # CV + final model -> validation_predictions.csv, december_predictions.csv
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
python src/make_report.py    # -> report.docx (includes scorer_results/candidate_december.png)
pytest -q tests              # sanity tests on the outputs
```

## Layout
| Path | Purpose |
|---|---|
| `src/features.py` | cleaning (negative/missing weight, missing market_index) and feature engineering |
| `src/model.py` | LightGBM fitting, metrics, corrupted-target flagging |
| `src/train.py` | end-to-end pipeline and December chart rows |
| `src/experiments.py` | the feature/loss comparisons used to choose the model |
| `tests/test_outputs.py` | checks on format, order, plausibility and the official scorer |
| `report.docx`, `LOOM_NOTES.md` | report and video notes |

See `report.docx` for validation design, data-quality findings and results.
