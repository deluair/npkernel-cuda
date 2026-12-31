"""Full-vector parity on the same bytes and in-process timings in seconds."""
import gzip
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels
from parity import verify, cli
from scipy.spatial.distance import cdist


def run(*args, stdin=""):
    return subprocess.check_output(args, text=True, input=stdin).strip()


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def weights(q, x, h, categories):
    w = cdist(q[:, :1], x[:, :1], "sqeuclidean")
    w *= -.5 / h**2
    np.exp(w, out=w)
    w *= np.where(q[:, 1, None] == x[:, 1], .75, .25/(categories-1))
    w *= ORDERED[np.abs(q[:, 2, None] - x[:, 2]).astype(np.int32)]
    return w


ORDERED = np.array([1.] + [.5**(i+1) for i in range(1, 64)])


def sweep(data, held, h, categories):
    x = data[:-held] if held else data
    q = data[-held:] if held else data
    y = x[:, 3]
    result = np.empty(len(q))
    block = min(128, 1_000_000//len(x))
    for i in range(0, len(q), block):
        w = weights(q[i:i+block], x, h, categories)
        if not held:
            np.fill_diagonal(w[:, i:], 0.)
        result[i:i+len(w)] = (w @ y) / w.sum(axis=1)
    return result


def measure(name, data, held, h, categories):
    n = len(data)-held
    assert np.isfinite(data).all()
    path = Path("target", name+".txt")
    np.savetxt(path, data, fmt="%d %d %d %.17g")
    payload = path.read_text()
    args = list(map(str, (held, h, categories)))
    engines = {"rust": ["target/release/bench", str(n), *args],
               "clang_direct": ["target/reference", str(n), *args],
               "clang_grouped": ["target/reference", str(n), *args, "grouped"]}
    if shutil.which("Rscript"):
        engines["R"] = ["Rscript", "--vanilla", "benchmarks/reference.R", str(path), *args]
    times, outputs = {}, {}
    for lang, cmd in engines.items():
        vals = np.array(run(*cmd, stdin="" if lang == "R" else payload).split(), float)
        assert vals.shape == (7+(held or n),)
        times[lang] = (vals[:7]*1000).tolist()
        outputs[lang] = vals[7:]
        print(name, lang, times[lang], flush=True)
    times["scipy"] = []
    for i in range(8):
        start = time.perf_counter()
        outputs["scipy"] = sweep(data, held, h, categories)
        elapsed = time.perf_counter()-start
        if i:
            times["scipy"].append(elapsed*1000)
    checks = {}
    predictions = outputs["rust"]
    for lang, out in outputs.items():
        assert np.isfinite(out).all()
        error = float(abs(out-predictions).max())
        diff = abs(math.fsum(out)-math.fsum(predictions))
        assert max(error, diff) <= 1e-10, (lang, error, diff)
        checks[lang] = dict(sum=math.fsum(out), sum_hex=math.fsum(out).hex(),
                            sum_error=diff, max_abs_error=error,
                            sha256_f64le=digest(out.astype("<f8").tobytes()))
    med = {k: statistics.median(v) for k, v in times.items()}
    y = data[-held:, 3] if held else data[:, 3]
    findings = dict(response_mean=y.mean(), prediction_mean=predictions.mean(),
                    mse=np.mean((predictions-y)**2))
    if not held:
        for a in (0, 1):
            mask = data[:, 1] == a
            findings[str(a)] = dict(n=int(mask.sum()), observed=y[mask].mean(),
                                    predicted=predictions[mask].mean())
    print(name, med, findings, flush=True)
    return dict(training=n, queries=len(y), loo=not held, bandwidths=[h,.25,.5],
                input_sha256=digest(path.read_bytes()), times_ms=times, median_ms=med,
                speedup={k: v/med["rust"] for k,v in med.items()}, checks=checks,
                findings=findings)


def main():
    if not __debug__:
        raise RuntimeError("enable Python assertions to run parity checks")
    sources = {}
    manifest = Path("data/MANIFEST.md").read_text()
    for path in sorted(Path("data").glob("*.csv*")):
        blob = path.read_bytes()
        sources[path.name] = digest(blob)
        assert digest(blob) in manifest
        if path.suffix == ".gz":
            assert digest(gzip.decompress(blob)) in manifest
    sipp = pd.read_csv("data/sipp1991_401k.csv")
    ff = pd.read_csv("data/ff49_daily_2000_2026.csv.gz", index_col=0)
    assert sipp.shape == (9915, 14) and ff.shape == (6748,49)
    assert ff.index.is_monotonic_increasing and ff.index.is_unique
    days = pd.to_datetime(ff.index.astype(str)).day_of_week.to_numpy()
    lag = ff.values[:-1].ravel()*10000
    np.testing.assert_allclose(lag, lag.round(), atol=1e-10, rtol=0)
    panel = np.column_stack((lag.round(), np.tile(np.arange(49), len(days)-1),
                             np.repeat(days[1:], 49), ff.values[1:].ravel()))
    results = dict(host=platform.platform(), machine=platform.machine(),
                   cpu=run("sysctl","-n","machdep.cpu.brand_string") if platform.system()=="Darwin"
                   else platform.processor(), logical_cpus=os.cpu_count(),
                   rustc=run("rustc","-V"), rustflags=os.getenv("RUSTFLAGS"),
                   clang=run("clang","--version").splitlines()[0], cflags=os.getenv("CFLAGS"),
                   python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                   statsmodels=statsmodels.__version__, pandas=pd.__version__, R=run("Rscript","--version") if shutil.which("Rscript") else None,
                   data=sources, warmups=1, runs=7, kernel="mixed NW",
                   heldout_dates=[int(ff.index[-10]),int(ff.index[-1])])
    results["protocol"] = {
        "timer": "in-process elapsed, excludes parsing, startup and output; includes aggregation and worker launch",
        "threads": "native engines min(logical CPUs, ceil(queries/64)); R and SciPy single-thread BLAS",
        "clang_direct": "pthread tiled pair sweep, integer distance tables",
        "clang_grouped": "pthread pooled and category cells, integer distance tables",
        "rust": "scoped pooled and category cells plus repeated training query cache",
        "R": "base R vector operations per query" if results["R"] else None,
        "scipy": "blocked squared distances and NumPy reductions",
        "absolute_tolerance": 1e-10,
        "sipp": "age, eligibility, education -> participation, all rows",
        "ff49": "prior return in integer bp, industry, weekday -> return, last 10 dates held out",
    }
    results["cli_abs_error"] = verify(sipp)
    results["robinson_hc3"] = json.loads(cli("partial","c,u2,o","4,.25,.5","hc3","--file",
                                             "data/sipp1991_401k.csv","age,marr,educ,e401,db,p401"))
    results["workloads"] = {
        "sipp": measure("sipp",sipp[["age","e401","educ","p401"]].to_numpy(float),0,4,2),
        "ff49": measure("ff49",panel,490,100,49),
    }
    results["measured_utc"] = datetime.now(timezone.utc).isoformat()
    Path("benchmarks/results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
