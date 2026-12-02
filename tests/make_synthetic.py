"""Creates a small synthetic dataset with the N-BaIoT file layout and 115 feature names.

Used only to check that the pipeline runs end to end. Its numbers mean nothing.
    python tests/make_synthetic.py /tmp/nbaiot_synth
    NBAIOT_RAW_DIR=/tmp/nbaiot_synth NBAIOT_SAMPLE_FRACTION=1.0 python 01_data_understanding.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/nbaiot_synth")
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
windows = ["L5", "L3", "L1", "L0.1", "L0.01"]
cols = []
for grp, stats in [("MI_dir", ["weight", "mean", "variance"]), ("H", ["weight", "mean", "variance"]),
                   ("HH", ["weight", "mean", "std", "magnitude", "radius", "covariance", "pcc"]),
                   ("HH_jit", ["weight", "mean", "variance"]),
                   ("HpHp", ["weight", "mean", "std", "magnitude", "radius", "covariance", "pcc"])]:
    for w in windows:
        cols += [f"{grp}_{w}_{s}" for s in stats]
assert len(cols) == 115
classes = ["benign", "gafgyt.combo", "gafgyt.junk", "gafgyt.scan", "gafgyt.tcp", "gafgyt.udp",
           "mirai.ack", "mirai.scan", "mirai.syn", "mirai.udp", "mirai.udpplain"]
sizes = dict(zip(classes, [400, 300, 120, 110, 380, 420, 290, 240, 330, 520, 230]))
centers = {c: rng.normal(0, 1, 115) * (i + 1) for i, c in enumerate(classes)}
for dev in range(1, 10):
    for c in classes:
        if c.startswith("mirai") and dev in (3, 7):
            continue
        n = sizes[c] // 3
        X = np.abs(centers[c] + rng.normal(0, 3, (n, 115)))
        X[: n // 20] = X[n // 20: 2 * (n // 20)]          # inject exact duplicates
        pd.DataFrame(X, columns=cols).to_csv(out / f"{dev}.{c}.csv", index=False)
pd.DataFrame({"feature": cols}).to_csv(out / "features.csv", index=False)
print("wrote", out)
