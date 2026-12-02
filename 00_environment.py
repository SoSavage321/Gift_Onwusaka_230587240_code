"""Records hardware, operating system and library versions (Section 3.12).

Run it on the host (results/environment_host.json) and let 06_run_constrained.py run it
inside the constrained environment (results/environment_measurement.json).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from importlib import metadata
from pathlib import Path

PACKAGES = ["numpy", "pandas", "scikit-learn", "imbalanced-learn", "shap", "lime",
            "scipy", "matplotlib", "seaborn", "joblib", "psutil", "pyarrow"]


def cpu_name() -> str:
    try:
        if sys.platform.startswith("linux"):
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            import subprocess
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def cgroup_memory_limit():
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(p).read().strip()
            return None if v == "max" else int(v) / 2**20
        except Exception:
            continue
    return None


def main(out: str) -> None:
    import psutil

    info = {
        "processor": cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_processors": psutil.cpu_count(logical=True),
        "cpus_available_to_process": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "installed_memory_gb": round(psutil.virtual_memory().total / 2**30, 2),
        "cgroup_memory_limit_mb": cgroup_memory_limit(),
        "os": f"{platform.system()} {platform.release()}",
        "os_version": platform.version(),
        "python": sys.version.split()[0],
        "packages": {},
    }
    for p in PACKAGES:
        try:
            info["packages"][p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            info["packages"][p] = None
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/environment_host.json")
    main(ap.parse_args().out)
