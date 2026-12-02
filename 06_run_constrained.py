"""Stage 6: runs every efficiency measurement inside the 1-core / 512 MB constraint.

Each configuration is measured in a fresh, separately limited process, repeated
EFFICIENCY_REPEATS times, and averaged. A run that is killed for exceeding the memory
limit, or times out, is RECORDED as an outcome rather than dropped (Section 3.9.1).

Backends
  docker   (recommended, works on Windows/macOS/Linux) every run is a new container:
           docker run --cpuset-cpus=0 --cpus=1 --memory=512m --memory-swap=512m
  systemd  Linux without Docker: systemd-run --user --scope -p MemoryMax=512M
           -p MemorySwapMax=0 taskset -c 0
  colab    Google Colab, or any Linux machine without Docker. The worker pins itself to one
           CPU core (process affinity) and every numerical library to one thread. The
           controller watches the worker's resident memory every 5 ms and stops it the moment
           it passes 512 MB; afterwards the worker's own exact peak (ru_maxrss) is checked
           too, so a run whose true peak exceeded 512 MB is always recorded as exceeded.
  none     NO limits. Only for testing the code; results are marked unconstrained.

Run:  docker build -t nbaiot-xai .
      python 06_run_constrained.py --backend docker
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

import pandas as pd

import config as C
from common import ensure_dirs, save_json

IMAGE = "nbaiot-xai"
TIMEOUT_S = 4 * 3600


def command(backend: str, args: list[str]) -> list[str]:
    py = ["python", *args]
    if backend == "docker":
        return ["docker", "run", "--rm",
                f"--cpuset-cpus=0", f"--cpus={C.CPU_CORES}",
                f"--memory={C.MEMORY_LIMIT_MB}m", f"--memory-swap={C.MEMORY_LIMIT_MB}m",
                "-v", f"{C.ROOT}:/app", "-w", "/app", IMAGE, *py]
    if backend == "systemd":
        return ["systemd-run", "--user", "--scope", "--quiet",
                f"-p", f"MemoryMax={C.MEMORY_LIMIT_MB}M", "-p", "MemorySwapMax=0",
                "taskset", "-c", "0", sys.executable, *args]
    return [sys.executable, *args]


def run_watched(cmd):
    """Run cmd, killing it if its resident memory passes the limit (colab backend).

    Output goes to temporary files rather than pipes, so a chatty worker can never
    block on a full pipe while the controller is polling its memory.
    """
    import tempfile
    import time
    import psutil
    limit = C.MEMORY_LIMIT_MB * 2**20
    with tempfile.TemporaryFile("w+") as fo, tempfile.TemporaryFile("w+") as fe:
        p = subprocess.Popen(cmd, stdout=fo, stderr=fe, text=True, cwd=C.ROOT)
        proc, killed, start = psutil.Process(p.pid), False, time.time()
        while p.poll() is None:
            try:
                if proc.memory_info().rss > limit:
                    p.kill(); killed = True
                    break
            except psutil.NoSuchProcess:
                break
            if time.time() - start > TIMEOUT_S:
                p.kill(); p.wait()
                raise subprocess.TimeoutExpired(cmd, TIMEOUT_S)
            time.sleep(0.005)
        p.wait()
        fo.seek(0); fe.seek(0)
        return subprocess.CompletedProcess(cmd, -9 if killed else p.returncode, fo.read(), fe.read())


def run_one(backend, code, mode, repeat):
    cmd = command(backend, ["05_measure_worker.py", "--model", code, "--mode", mode])
    try:
        if backend == "colab":
            p = run_watched(cmd)
        else:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S, cwd=C.ROOT)
    except subprocess.TimeoutExpired:
        return {"model": code, "mode": mode, "repeat": repeat, "status": "timeout"}
    for line in p.stdout.splitlines()[::-1]:
        if line.startswith("RESULT "):
            r = json.loads(line[7:])
            r["repeat"] = repeat
            if r.get("peak_rss_mb", 0) > C.MEMORY_LIMIT_MB:   # exact peak above the limit
                r["status"] = "memory_limit_exceeded"
            return r
    status = "memory_limit_exceeded" if p.returncode in (137, -9) else f"failed_exit_{p.returncode}"
    return {"model": code, "mode": mode, "repeat": repeat, "status": status,
            "stderr_tail": p.stderr[-800:]}


def main(backend: str, repeats: int) -> None:
    ensure_dirs()
    env = subprocess.run(command(backend, ["00_environment.py", "--out", "results/environment_measurement.json"]),
                         capture_output=True, text=True, cwd=C.ROOT)
    if env.returncode:
        print(env.stderr[-800:])

    raw = []
    for code in C.PARAM_GRIDS:
        raw.append({**run_one(backend, code, "size", 0)})
        for rep in range(repeats):
            for mode in ("train", "predict", "shap", "lime"):
                r = run_one(backend, code, mode, rep)
                r["constrained"] = backend != "none"
                raw.append(r)
                print(f"{code:<3} {mode:<8} rep {rep}: {r['status']}", flush=True)
    with open(C.RESULTS_DIR / "efficiency_raw.jsonl", "w") as f:
        for r in raw:
            f.write(json.dumps(r) + "\n")

    # ---------------- aggregate
    df = pd.json_normalize(raw)
    ok = df[df.status == "ok"]
    rows = []
    for code in C.PARAM_GRIDS:
        d = ok[ok.model == code]
        size = d[d["mode"] == "size"]
        tr, pr = d[d["mode"] == "train"], d[d["mode"] == "predict"]
        fail = df[(df.model == code) & (df.status != "ok")]["mode"].unique().tolist()
        rows.append({
            "model": code,
            "pipeline_kb": size.pipeline_bytes.mean() / 1024 if len(size) else None,
            "classifier_kb": size.classifier_bytes.mean() / 1024 if len(size) else None,
            "train_seconds": tr.train_seconds.mean() if len(tr) else None,
            "train_peak_rss_mb": tr.peak_rss_mb.mean() if len(tr) else None,
            "latency_median_ms": pr["latency_classifier.median_ms"].mean() if len(pr) else None,
            "latency_p95_ms": pr["latency_classifier.p95_ms"].mean() if len(pr) else None,
            "pipeline_latency_median_ms": pr["latency_pipeline.median_ms"].mean() if len(pr) else None,
            "throughput_per_s": pr.batch_throughput_per_s.mean() if len(pr) else None,
            "inference_peak_rss_mb": pr.peak_rss_mb.mean() if len(pr) else None,
            "inference_rss_increase_mb": (pr.peak_rss_mb - pr.baseline_rss_mb).mean() if len(pr) else None,
            "failed_modes": ";".join(fail),
        })
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "efficiency_models.csv", index=False)

    xrows = []
    for code in C.PARAM_GRIDS:
        for method in ("shap", "lime"):
            d = ok[(ok.model == code) & (ok["mode"] == method)]
            all_runs = df[(df.model == code) & (df["mode"] == method)]
            xrows.append({
                "model": code, "method": method.upper(),
                "status": "ok" if len(d) == len(all_runs) else ";".join(all_runs.status.unique()),
                "setup_seconds": d.setup_seconds.mean() if len(d) else None,
                "prediction_median_ms": d["prediction.median_ms"].mean() if len(d) and "prediction.median_ms" in d else None,
                "explanation_median_ms": d["explanation.median_ms"].mean() if len(d) else None,
                "explanation_p95_ms": d["explanation.p95_ms"].mean() if len(d) else None,
                "end_to_end_median_ms": d["end_to_end.median_ms"].mean() if len(d) else None,
                "explanation_peak_rss_mb": d.peak_rss_mb.mean() if len(d) else None,
            })
    pd.DataFrame(xrows).to_csv(C.RESULTS_DIR / "efficiency_explanations.csv", index=False)
    save_json({"backend": backend, "repeats": repeats, "cpu_cores": C.CPU_CORES,
               "memory_limit_mb": C.MEMORY_LIMIT_MB, "constrained": backend != "none"},
              C.RESULTS_DIR / "efficiency_settings.json")
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(xrows).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["docker", "systemd", "colab", "none"], default="docker")
    ap.add_argument("--repeats", type=int, default=C.EFFICIENCY_REPEATS)
    a = ap.parse_args()
    main(a.backend, a.repeats)
