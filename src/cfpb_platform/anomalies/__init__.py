"""Phase 7: spike detection on daily complaint volume.

- series.py: builds the daily count series (company x product, product, total) from the marts
- scope.py: decides which series get scored and records why the others are skipped
- lag.py: measures how long a day's count takes to settle
- baseline.py: the two seasonal baselines (same-weekday robust z, STL residual z)
- detect.py: turns scores into spike flags, respecting the lag and truncation exclusions
- synthetic.py: injects spikes of known size into history and scores the detectors
"""
