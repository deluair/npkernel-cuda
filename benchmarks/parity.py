"""Untimed estimator and covariance checks on systematic SIPP subsamples."""
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from scipy.optimize import brentq
from scipy.special import ndtr


def cli(*args, payload=""):
    return subprocess.check_output(["target/release/npkernel", *args],
                                   input=payload, text=True)


def verify(sipp):
    # Use marriage as the binary kernel field to keep eligibility in the
    # linear stage. Rows span both eligibility blocks of the source.
    df = sipp.iloc[::97]
    n = len(df)
    u, a, r, y = df[["age", "marr", "educ", "p401"]].to_numpy(float).T
    z = np.column_stack([u, a, r])
    delta = u[:, None]-u
    rank = abs(r[:, None]-r)
    w = (np.exp(-.5*(delta/4)**2) * np.where(a[:, None] == a, .75, .25)
         * np.where(rank == 0, 1., .5**(1+rank)))
    total = w.sum(axis=1)
    m = w@y / total
    tr = (w.diagonal()/total).sum()
    leave = w.copy()
    np.fill_diagonal(leave, 0)
    den = leave.sum(axis=1)
    loo = leave@y / den
    norm = .5/(4*math.sqrt(2*math.pi))
    hy = .25
    diff = y[:, None]-y
    density = np.exp(-.5*(diff/hy)**2)/(hy*math.sqrt(2*math.pi))
    conv = np.exp(-.25*(diff/hy)**2)/(2*hy*math.sqrt(math.pi))
    log_cond = (leave*density).sum(axis=1)/den
    q = leave / den[:, None]
    expected = {
        "nw": m, "loo": loo,
        "linear": [np.linalg.lstsq(np.column_stack((np.ones(n), u-t))*np.sqrt(v[:, None]),
                                    y*np.sqrt(v), rcond=None)[0][0] for v,t in zip(w,u)],
        "density": total*norm/n,
        "conditional": (w*density).sum(axis=1)/total,
        "quantile": [brentq(lambda t: v @ ndtr((t-y)/hy) / v.sum() - .35,
                             y.min()-10*hy, y.max()+10*hy) for v in w],
        "ls": [np.mean((loo-y)**2)],
        "kl": [-np.log(den*norm/(n-1)).mean()],
        "conditional-kl": [-np.log(log_cond).mean()],
        "conditional-ls": [np.mean(((q@conv)*q).sum(axis=1)-2*log_cond)],
        "aicc": [np.log(np.mean((m-y)**2)) + (n+tr)/(n-tr-2)],
    }
    errors = {}

    def check(label, observed, target):
        observed, target = np.asarray(observed), np.asarray(target)
        assert observed.shape == target.shape
        err = float(abs(observed-target).max())
        assert err <= 1e-10, (label, err)
        errors[label] = err

    for op, ref in expected.items():
        cols = z if op in ("density", "kl") else np.column_stack([z, y])
        payload = "".join(",".join(map(str,row))+"\n" for row in cols)
        extra = [str(hy)] if op.startswith("conditional") else []
        if op == "quantile":
            extra = [str(hy), ".35"]
        result = cli(op, "c,u2,o","4,.25,.5",*extra,payload=payload)
        check(op, np.array(result.split(),float), ref)

    path = Path("target/parity.json")
    df.to_json(path,orient="records")
    x = df[["e401","db"]].to_numpy(float)
    design = x-q@x
    model = sm.OLS(y-loo,design).fit()
    ids = df.fsize.to_numpy()
    references = {f"hc{i}": getattr(model,f"cov_HC{i}") for i in range(4)}
    references["hac"] = sm.stats.sandwich_covariance.cov_hac(model, nlags=3, use_correction=False)
    references["crv1"] = sm.stats.sandwich_covariance.cov_cluster(model, ids)
    # Direct cluster-space (I-H_gg)^-alpha reference, independent of
    # the production implementation's coefficient-space calculation.
    bread = np.linalg.inv(design.T@design)
    groups = np.unique(ids)
    for method, power in [("crv2", -.5),("crv3", -1.)]:
        cov = np.zeros_like(bread)
        for g in groups:
            v = design[ids == g]
            d, basis = np.linalg.eigh(np.eye(len(v))-v@bread@v.T)
            score = bread@v.T@(basis*d**power)@basis.T@model.resid[ids == g]
            cov += np.outer(score,score)
        references[method] = cov if method=="crv2" else cov*(len(groups)-1)/len(groups)
    for method, cov in references.items():
        cols = "age,marr,educ,e401,db," + ("fsize," if method.startswith("crv") else "") + "p401"
        args = ["3"] if method=="hac" else []
        res = json.loads(cli("partial","c,u2,o","4,.25,.5",method,*args,"--file",str(path),cols))
        check("beta", res["beta"], model.params)
        check(method, res["covariance"], cov.ravel())
        check(method+"_se",res["se"],np.sqrt(cov.diagonal()))
    return errors
