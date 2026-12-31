"""Refresh only the measured tables, from the persisted benchmark record."""
import json
from pathlib import Path

record = json.loads(Path("benchmarks/results.json").read_text())
workloads = record["workloads"]
s = workloads["sipp"]["findings"]
f = workloads["ff49"]["findings"]
model = record["robinson_hc3"]
lines = [
    "### Participation in a 401(k), SIPP 1991",
    "",
    "| Eligibility | Observations | Participation | Mean LOO estimate |",
    "|---|---:|---:|---:|",
]
for key, label in [("0","Ineligible"),("1","Eligible")]:
    g = s[key]
    lines.append(f"| {label} | {g['n']:,} | {g['observed']:.3%} | {g['predicted']:.3%} |")
lines += [
    f"| Overall | {model['n']:,} | {s['response_mean']:.3%} | {s['prediction_mean']:.3%} |",
    "",
    f"Mean squared leave-one-out error was {s['mse']:.8f}. The separate Robinson fit gave the following linear coefficients in probability units.",
    "",
    "| Regressor | Slope | HC3 SE |",
    "|---|---:|---:|",
]
for j,label in enumerate(["401(k) eligibility", "Defined-benefit plan indicator"]):
    lines.append(f"| {label} | {model['beta'][j]:.6f} | {model['se'][j]:.6f} |")
lines += [
    "",
    "### Daily returns, 49 industries",
    "",
    "| Training pairs | Held-out pairs | Mean realized | Mean prediction | RMSE |",
    "|---:|---:|---:|---:|---:|",
    f"| {workloads['ff49']['training']:,} | {workloads['ff49']['queries']:,} | {f['response_mean']:.5%} | {f['prediction_mean']:.5%} | {f['mse']**.5:.5%} |",
    "",
    "### Same-host CPU performance",
    "",
    f"{record['cpu']}, {record['logical_cpus']} logical CPUs, {record['host']}. Each median covers {record['runs']} timed runs following one warmup.",
    "",
    "| Workload | Engine | Median ms | Time / Rust | Sum of predictions | Absolute sum difference | Max absolute difference |",
    "|---|---|---:|---:|---:|---:|---:|",
]
names = {"rust":"Rust", "clang_direct":"Clang direct", "clang_grouped":"Clang grouped",
         "R":"Base R", "scipy":"NumPy/SciPy"}
for name, w in workloads.items():
    for engine, median in w["median_ms"].items():
        c = w["checks"][engine]
        lines.append(f"| {name.upper()} | {names[engine]} | {median:.4f} | {w['speedup'][engine]:.2f}× | "
                     f"{c['sum']:.17g} | {c['sum_error']:.3g} | {c['max_abs_error']:.3g} |")
path = Path("README.md")
head, rest = path.read_text().split("<!-- measured:start -->")
_, tail = rest.split("<!-- measured:end -->")
path.write_text(head + "<!-- measured:start -->\n" + "\n".join(lines) +
                "\n<!-- measured:end -->" + tail)
