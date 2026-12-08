"""Builds report.docx (validation approach, data issues, December chart)."""
import json
from pathlib import Path
from docx import Document
from docx.shared import Inches

ROOT = Path(__file__).resolve().parents[1]
rep = json.loads((ROOT / "outputs/validation_report.json").read_text())
doc = Document(); doc.add_heading("Freight Rate Prediction - Approach & Validation", 0)

doc.add_heading("1. Problem", 1)
doc.add_paragraph("Predict posted_rate for 12,000 loads (Nov-Dec 2025) from 48,000 labeled loads (Jan-Oct 2025). "
                  "Because the unseen loads lie strictly AFTER the training period, the validation design must be "
                  "time-based; a random split would leak the date-level market state and overstate accuracy.")

doc.add_heading("2. Data quality issues found and fixes", 1)
for t in [
    "Corrupted targets: ~1.4% of training rates (677 rows) are far from what distance/equipment/market imply (x0.2-0.4 or x2.5-3.5). "
    "Flagged with an out-of-fold model (|log residual| > 0.5) and removed from TRAINING only; they remain in the holdout so reported 'all rows' metrics are honest.",
    "Negative weights (292 train / 145 val): sign errors - |w| matches the valid 5,000-47,500 range, so the absolute value is used.",
    "Missing weight (300 / 165): imputed with the training median (+ flag). Missing market_index (374 / 249): filled with the median of the same date, "
    "since market_index is almost purely date-level (std within a date 0.025 vs 0.17 between dates).",
    "Unseen cities: 8 cities (Chicago, Charlotte, ...) appear only in validation (1,447 rows). The model uses coordinates, distance and haversine distance rather than city identity, so it generalises to them.",
    "Distance anomalies: distance floored at exactly 70 mi for some short lanes (48 train / 21 val); haversine distance is added as a second view of length.",
    "No duplicate rows or conflicting city coordinates were found. Validation rows are never dropped (12,000 in, 12,000 out, template order kept).",
]: doc.add_paragraph(t, style="List Bullet")

doc.add_heading("3. Feature design", 1)
for t in [
    "No month / day-of-year / raw-date features: training ends in October and tree models cannot extrapolate calendar time, so they would freeze October behaviour for Nov-Dec.",
    "Time enters through date-level market signals that exist in validation: market_index, the per-date median of quote_signal (+ 7-day trailing mean), and day-of-week (stable weekly cycle).",
    "quote_signal looks like noise by plain correlation (0.05) but is the single most valuable addition: its date-level median tracks the slow upward drift in rates (corr 0.57 with the date-level residual) and per-load it helps Flatbed/Reefer. Holdout MAE (clean rows): 116.6 without -> 60.4 with these features.",
    "Other features: distance, log distance, haversine distance, distance/haversine, cleaned weight, equipment, pickup/delivery lat/lon.",
]: doc.add_paragraph(t, style="List Bullet")

doc.add_heading("4. Validation approach and split", 1)
doc.add_paragraph("Expanding-window, time-ordered folds - always train on the past and test on the next two months, "
                  "mirroring the 2-month Nov-Dec gap: train <Jul -> test Jul-Aug; train <Aug -> test Aug-Sep; train <Sep -> test Sep-Oct. "
                  "Model: LightGBM on log(rate), L1 loss, 63 leaves, 1,200 trees, 3-seed average; final fit on all of Jan-Oct. "
                  "Baseline: median rate-per-mile by equipment x distance. Metrics are reported on non-corrupted rows (the model/baseline comparison) "
                  "and on all rows (RMSE is dominated by the ~1.5% corrupted targets, ~630 for every model).")
cols = ["fold", "model_MAE", "model_RMSE", "model_MAPE", "model_all_MAE", "baseline_MAE", "baseline_MAPE"]
t = doc.add_table(rows=1, cols=len(cols)); t.style = "Light Grid Accent 1"
for i, c in enumerate(cols): t.rows[0].cells[i].text = c
for r in rep["cv"]:
    cells = t.add_row().cells
    for i, c in enumerate(cols): cells[i].text = str(r[c]) if c == "fold" else f"{r[c]:.2f}"
doc.add_paragraph("MAE/MAPE in $ and % - model_* on non-corrupted rows, model_all_MAE on all rows. The model cuts error ~3x vs the baseline in every fold.")

doc.add_heading("5. Fixed December prediction chart (from score.py)", 1)
doc.add_paragraph("Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb. Only the date changes, so the model moves only through the date-level market signals "
                  "(taken from validation.csv, which covers December): a weekly cycle with lows around Sun/Mon and highs mid-week, $795-$820, in line with this lane's historical $780-$920.")
doc.add_picture(str(ROOT / "scorer_results/candidate_december.png"), width=Inches(6.3))

doc.add_heading("6. Limitations", 1)
for t in ["Residual drift: holdout predictions run ~2-3% low in the newest months; the final model trains on Sep-Oct to reduce this.",
          "December holiday effects cannot be learned from Jan-Oct labels; the model relies on market_index / quote_signal to reflect them.",
          "True test metrics are computed by Spotter after submission; no test labels were used."]:
    doc.add_paragraph(t, style="List Bullet")
doc.save(ROOT / "report.docx"); print("report.docx written")
