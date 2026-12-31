"""Compare all predictions before recording in-process medians."""
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import scipy
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.spatial.distance import cdist

URL = "https://vincentarelbundock.github.io/Rdatasets/csv/ggplot2/diamonds.csv"
SHA = "974c2ce1c1ce245508bd357ca11a7fba2b37813ecf0f1158808a9249ebff67a1"
path = Path("target/diamonds.csv")
if not path.exists():
    with urllib.request.urlopen(URL, timeout=30) as src:
        raw = src.read()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("dataset changed")
    path.write_bytes(raw)
if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
    raise ValueError("invalid cached dataset")
cuts = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
with path.open() as stream:
    rows = [(float(r["carat"]), cuts.index(r["cut"]), "DEFGHIJ".index(r["color"]),
             int(r["price"])) for r in csv.DictReader(stream)]
data = np.array(rows[::5][:10000])
n = len(data)
x, cut, color, y = data.T
ordered = np.array([1.] + [0.5**(d+1) for d in range(1, 7)])


def weights(a, b):
    z = cdist(a[:, :1], b[:, :1], "sqeuclidean")
    z *= -32
    np.exp(z, out=z)
    z *= np.where(a[:, 1, None] == b[:, 1], .75, .0625)
    z *= ordered[np.abs(a[:, 2, None] - b[:, 2]).astype(int)]
    return z


def python_kernel():
    out = np.empty(n)
    for i in range(0, n, 64):
        w = weights(data[i:i+64], data)
        np.fill_diagonal(w[:, i:], 0.)
        out[i:i+len(w)] = (w @ y) / w.sum(axis=1)
    return out


def run(*args, stdin=""):
    return subprocess.check_output(args, text=True, input=stdin).strip()


def verify_cli():
    a = data[::125]
    u, _, _, v = a.T
    w = weights(a, a)
    norm = .5 / (.125 * math.sqrt(2*math.pi))
    s = w.sum(axis=1)
    m = (w @ v) / s
    diag = np.diag(w)
    loo = (w @ v - diag*v) / (s-diag)
    tr = (diag/s).sum()
    hy = 500
    density = np.exp(-.5*((v[:, None]-v)/hy)**2)/(hy*math.sqrt(2*math.pi))
    expected = {
        "nw": m, "loo": loo,
        "linear": [np.linalg.lstsq(np.column_stack((np.ones(len(u)), u-t))*np.sqrt(r[:, None]),
                                    v*np.sqrt(r), rcond=None)[0][0] for r, t in zip(w, u)],
        "density": s*norm/len(s),
        "conditional": (w*density).sum(axis=1)/s,
        "quantile": [brentq(lambda t: r @ ndtr((t-v)/hy) / r.sum() - .35,
                             v.min()-10*hy, v.max()+10*hy) for r in w],
        "ls": [np.mean((loo-v)**2)],
        "kl": [-np.log((s-diag)*norm/(len(s)-1)).mean()],
        "aicc": [np.log(np.mean((m-v)**2)) + (len(s)+tr)/(len(s)-tr-2)],
    }
    for op, ref in expected.items():
        cols = a[:, :3] if op in ("density", "kl") else a
        csv_input = "".join(",".join(map(str, r))+"\n" for r in cols)
        extra = {"conditional": ["500"], "quantile": ["500", ".35"]}.get(op, [])
        result = run("target/release/npkernel", op, "c,u5,o", ".125,.25,.5",
                     *extra, stdin=csv_input)
        np.testing.assert_allclose(np.array(result.split(), float), ref, rtol=2e-10, atol=1e-8)
    return list(expected)


verified = verify_cli()
payload = "".join(" ".join(map(str, r))+"\n" for r in data)
times, outputs = {}, {}
for lang, exe in [("rust", "target/release/bench"), ("clang", "target/reference")]:
    numbers = np.array(run(exe, stdin=payload).split(), dtype=float)
    assert numbers.shape == (7+n,)
    times[lang] = numbers[:7].tolist()
    outputs[lang] = numbers[7:]
times["scipy"] = []
for i in range(8):
    start = time.perf_counter()
    outputs["scipy"] = python_kernel()
    elapsed = time.perf_counter()-start
    if i:
        times["scipy"].append(elapsed)
checks = {}
for lang, out in outputs.items():
    np.testing.assert_allclose(out, outputs["rust"], rtol=1e-11, atol=1e-9)
    checks[lang] = {"sum": math.fsum(out), "sum_hex": math.fsum(out).hex(),
                    "max_abs_error": float(np.max(np.abs(out-outputs["rust"]))),
                    "fixed_point_sum": int(np.rint(out*10000).astype("<i8").sum()),
                    "fixed_point_sha256": hashlib.sha256(
                        np.rint(out*10000).astype("<i8").tobytes()).hexdigest()}
assert len({v["fixed_point_sum"] for v in checks.values()}) == 1
assert len({v["fixed_point_sha256"] for v in checks.values()}) == 1
med = {k: statistics.median(v) for k, v in times.items()}
results = dict(measured_utc=datetime.now(timezone.utc).isoformat(), kernel="mixed NW leave-one-out", n=n, source=URL, sha256=SHA,
               rows="one-based 1,6,...,49996", bandwidths=[.125, .25, .5],
               host=platform.platform(), machine=platform.machine(),
               cpu=run("sysctl", "-n", "machdep.cpu.brand_string") if platform.system()=="Darwin"
               else platform.processor(), logical_cpus=os.cpu_count(),
               rustc=run("rustc", "--version"), clang=run("clang", "--version").splitlines()[0],
               python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               cli_parity=verified, warmups=1, seconds=times, median_seconds=med,
               speedup={k: med[k]/med["rust"] for k in ("clang", "scipy")}, checksums=checks)
Path("benchmarks/results.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
print(med, results["speedup"], checks)
