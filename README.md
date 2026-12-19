# Detecting Onset of Machine Failure — v2 (2026 refresh)

Streaming anomaly detection on the NAB `machine_temperature_system_failure`
series: 22,683 five-minute temperature readings (Dec 2013 – Feb 2014) with
**4 labeled incident windows**.

![Machine temperature with failure windows](results/temperature_windows.svg)

## Results — operational metrics, not accuracy

Everything (scaler, model, threshold) is fit **only on data before
2013-12-10**, before the first incident window opens. Detectors use only
past data at each point.

| Detector | Incident windows detected | False alarms / day |
|---|---|---|
| EWMA residual \|z\| > 3 | 3/4 | 6.02 |
| EWMA residual \|z\| > 4 | 3/4 | 1.22 |
| EWMA residual \|z\| > 5 | 2/4 | 0.55 |
| **Isolation Forest (rolling features)** | **4/4** | **2.84** |
| EWMA z>4 OR Isolation Forest | 4/4 | 3.87 |

Isolation Forest first-alarm delay inside each window: 16.0h, 2.8h, 29.3h,
5.9h. The ensemble adds false alarms without catching anything earlier —
the single model wins.

## What was wrong in v1

- Notebook fit K-Means / Elliptic Envelope / Isolation Forest / One-Class
  SVM on the **whole series** and eyeballed plots — no train/test boundary,
  so "detection" used future data, and no labeled-window scoring at all.
- The repo vendored the entire NAB dataset (~32 MB), two PDFs, a .docx,
  and `.DS_Store` files. v2 keeps the one series it uses; get the rest
  from [numenta/NAB](https://github.com/numenta/NAB).
- TODO list (RNN, Markov Chain, DBScan) sat unimplemented since 2021.

## v2 approach

- Rolling features (1h/6h/24h mean & std, diffs, EWMA residual), all causal.
- Isolation Forest threshold = 99.5th percentile of training-normal scores.
- Metrics an operator cares about: windows detected, false alarms/day,
  detection delay. Point-wise accuracy is not reported — with 4 incidents
  in 22,683 points, a detector that never fires is "99.98% accurate."

## Run

```bash
pip install -r requirements.txt
python detect.py
```

## Honest limits

2.84 false alarms/day is still a lot for an operator, and detection delays
of 16–29h in two windows mean this catches failures, it doesn't predict
onset. Earlier detection needs either a lower threshold (more false
alarms — see the z>3 row) or richer signals than one temperature probe.
