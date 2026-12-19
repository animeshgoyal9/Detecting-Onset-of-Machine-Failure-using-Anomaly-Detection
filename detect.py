"""Detecting onset of machine failure — v2 (2026 refresh).

Streaming-honest evaluation on the NAB machine_temperature_system_failure
series (5-minute readings, 4 labeled incident windows):
- Everything (scaler, model, threshold) is fit ONLY on data before
  2013-12-10, i.e. before the first incident window opens.
- Detectors score each point using only past data (rolling features).
- Reported metrics are operational: incident windows detected, false
  alarms per day outside windows, and detection delay inside each window.
  Point-wise accuracy on a 0.02%-positive problem is meaningless and is
  not reported.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
WINDOWS = [("2013-12-10 06:25", "2013-12-12 05:35"),
           ("2013-12-15 17:50", "2013-12-17 17:00"),
           ("2014-01-27 14:20", "2014-01-29 13:30"),
           ("2014-02-07 14:55", "2014-02-09 14:05")]
TRAIN_END = pd.Timestamp("2013-12-10 00:00")


def features(df: pd.DataFrame) -> pd.DataFrame:
    v = df["value"]
    out = pd.DataFrame(index=df.index)
    out["value"] = v
    for w in (12, 72, 288):  # 1h, 6h, 24h
        out[f"mean_{w}"] = v.rolling(w).mean()
        out[f"std_{w}"] = v.rolling(w).std()
    out["diff_1"] = v.diff()
    out["diff_12"] = v.diff(12)
    out["ewma_resid"] = v - v.ewm(halflife=72).mean().shift(1)
    return out


def evaluate(name, ts, alarm):
    """Window-level detection + false alarms/day outside windows."""
    in_window = np.zeros(len(ts), dtype=bool)
    per_window = []
    for start, end in WINDOWS:
        mask = (ts >= start) & (ts <= end)
        in_window |= mask.to_numpy()
        hits = ts[mask & alarm]
        per_window.append({
            "window": f"{start} → {end}",
            "detected": bool(len(hits)),
            "first_alarm_delay_h": round(float((hits.iloc[0] - pd.Timestamp(start)).total_seconds() / 3600), 2) if len(hits) else None,
        })
    test_mask = (ts >= TRAIN_END).to_numpy()
    false_alarms = int((alarm & ~in_window & test_mask).sum())
    days_outside = float((test_mask & ~in_window).sum()) * 5 / 60 / 24
    return {"detector": name,
            "windows_detected": f"{sum(w['detected'] for w in per_window)}/4",
            "false_alarms_per_day": round(false_alarms / days_outside, 2),
            "per_window": per_window}


def main():
    df = pd.read_csv(ROOT / "machine_temperature_system_failure.csv", parse_dates=["timestamp"])
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    X = features(df)
    train_mask = (df["timestamp"] < TRAIN_END) & X.notna().all(axis=1)
    test_mask = df["timestamp"] >= TRAIN_END
    print(f"{len(df):,} points | train {train_mask.sum():,} | test {test_mask.sum():,}")

    scaler = StandardScaler().fit(X[train_mask])
    results = {}

    # 1) Rolling z-score on EWMA residual (simple, streaming)
    resid = X["ewma_resid"]
    mu, sd = resid[train_mask].mean(), resid[train_mask].std()
    z = (resid - mu) / sd
    for k in (3, 4, 5):
        results[f"EWMA residual |z|>{k}"] = evaluate(f"EWMA residual |z|>{k}", df["timestamp"], (z.abs() > k).to_numpy())

    # 2) Isolation Forest on rolling features, threshold = 99.5th pct of train scores
    iso = IsolationForest(n_estimators=300, contamination="auto", random_state=0)
    iso.fit(scaler.transform(X[train_mask]))
    scores = np.full(len(df), np.nan)
    valid = X.notna().all(axis=1)
    scores[valid] = -iso.score_samples(scaler.transform(X[valid]))
    thr = np.nanpercentile(scores[train_mask.to_numpy()], 99.5)
    results["Isolation Forest"] = evaluate("Isolation Forest", df["timestamp"], scores > thr)

    # 3) Ensemble: either fires
    results["EWMA z>4 OR Isolation Forest"] = evaluate(
        "EWMA z>4 OR Isolation Forest", df["timestamp"],
        ((z.abs() > 4).to_numpy()) | (scores > thr))

    for r in results.values():
        print(r["detector"], "| windows", r["windows_detected"],
              "| false alarms/day", r["false_alarms_per_day"],
              "| delays h", [w["first_alarm_delay_h"] for w in r["per_window"]])

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(
        {"points": int(len(df)), "train_points": int(train_mask.sum()),
         "windows": WINDOWS, "results": list(results.values())}, indent=2))
    pd.DataFrame({"timestamp": df["timestamp"], "value": df["value"],
                  "ewma_z": z, "iso_score": scores}).to_csv(ROOT / "results" / "scores.csv", index=False)


if __name__ == "__main__":
    main()
