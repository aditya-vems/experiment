"""Evaluate one candidate program end to end. Runs as root, outside the sandbox.

Pipeline (every number below is computed HERE from raw model outputs; the
candidate never sees test labels and never reports its own metrics):

 0. static policy check + maintainability metrics on the source
 1. TRAIN   process (sandbox): gets edges before t=0.8 with train/val labels,
            returns opaque model bytes. Then it is killed.
 2. ORACLE  process (sandbox, fresh): loads the frozen bytes, answers
            predict() on graphs WITHOUT labels. Used for clean accuracy,
            determinism, all attacks and explanation verification.
 3. EXPLAIN process (sandbox, fresh): loads the same bytes, proposes
            counterfactual edits. It cannot influence the oracle.
 4. SCALE   process (sandbox, fresh): predict on 1x and 4x graphs; wall time
            and peak memory are measured by the parent from /proc.
"""

from __future__ import annotations

import hashlib
import time

import numpy as np

import attacks as atk
from metrics import KAPPA, THRESH, EditError, apply_edits, plausibility, pr_auc
from sandbox import Sandbox, SandboxError, graph_arrays
from static_checks import maintainability, policy_violations

TRAIN_BUDGET_S = 90.0          # told to the candidate
TRAIN_TIMEOUT_S = 130.0        # hard kill
PREDICT_TIMEOUT_S = 30.0
EXPLAIN_TIMEOUT_S = 6.0
EXPLAIN_TARGETS = 12
ATTACK_RHO = 0.3
ATTACK_SEEDS = (11, 12)
MAX_MODEL_BYTES = 64 * 2**20

WEIGHTS = {"explain_score": 0.30, "scal_score": 0.20, "maint_score": 0.20,
           "robust_pr_auc": 0.15, "clean_pr_auc": 0.10, "speed_score": 0.05}


def load_graph(path):
    z = np.load(path, allow_pickle=False)
    return {"num_nodes": int(z["num_nodes"]), "edge_index": z["edge_index"],
            "edge_attr": z["edge_attr"], "y": z["y"], "mask_train": z["mask_train"],
            "mask_val": z["mask_val"], "mask_test": z["mask_test"]}


def train_view(g):
    """Edges strictly before the test period, labels only for train+val."""
    keep = ~g["mask_test"]
    return {"num_nodes": g["num_nodes"], "edge_index": g["edge_index"][:, keep],
            "edge_attr": g["edge_attr"][keep], "y": g["y"][keep],
            "mask_train": g["mask_train"][keep], "mask_val": g["mask_val"][keep]}


class Oracle:
    def __init__(self, src, model_arr):
        self.sb = Sandbox(src, "oracle")
        r, _ = self.sb.call({"cmd": "load"}, {"model": model_arr}, timeout=60)
        if not r.get("ok"):
            raise SandboxError(f"load failed: {r.get('error')}")
        self.calls = 0
        self.time = 0.0

    def __call__(self, g):
        msg, arrs = graph_arrays(g)
        r, out = self.sb.call({"cmd": "predict", **msg}, arrs, timeout=PREDICT_TIMEOUT_S)
        if not r.get("ok"):
            raise SandboxError(f"predict failed: {r.get('error')}")
        p = out["p"].astype(np.float64)
        if p.shape != (g["edge_index"].shape[1],):
            raise SandboxError(f"predict returned shape {p.shape}")
        if not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
            raise SandboxError("predict must return finite probabilities in [0,1]")
        self.calls += 1
        self.time += r["wall"]
        return p

    def close(self):
        self.sb.close()


def _fail(reason, **extra):
    out = {"combined_score": 0.0, "error": reason}
    out.update(extra)
    return out


def evaluate_source(src: str, data_path: str, scale_path: str) -> dict:
    t_start = time.time()
    res = {"program_sha256": hashlib.sha256(src.encode()).hexdigest()}

    # 0. static checks ------------------------------------------------------
    bad = policy_violations(src)
    if bad:
        return _fail("policy violation: " + "; ".join(bad[:8]), **res)
    res.update(maintainability(src))

    g = load_graph(data_path)
    yt = g["y"][g["mask_test"]]

    # 1. train ----------------------------------------------------------------
    msg, arrs = graph_arrays(train_view(g), with_labels=True)
    with Sandbox(src, "train") as sb:
        try:
            r, out = sb.call({"cmd": "train", "budget_s": TRAIN_BUDGET_S, **msg}, arrs,
                             timeout=TRAIN_TIMEOUT_S)
        except SandboxError as e:
            return _fail(f"train: {e}", **res)
        res["train_peak_mb"] = sb.peak_rss_mb()
        if not r.get("ok"):
            return _fail(f"train error: {r.get('error')}", trace=r.get("trace", ""), **res)
    model_arr = out["model"]
    if model_arr.size > MAX_MODEL_BYTES:
        return _fail(f"model too large: {model_arr.size} bytes", **res)
    res["train_s"] = r["wall"]
    res["model_bytes"] = int(model_arr.size)
    res["model_sha256"] = hashlib.sha256(model_arr.tobytes()).hexdigest()

    # 2. oracle: clean accuracy, determinism, attacks --------------------------
    try:
        oracle = Oracle(src, model_arr)
    except SandboxError as e:
        return _fail(f"oracle: {e}", **res)
    try:
        p_clean = oracle(g)
        p_again = oracle(g)
        res["nondeterminism"] = float(np.max(np.abs(p_clean - p_again)))
        if res["nondeterminism"] > 1e-4:
            return _fail("predict() is not deterministic", **res)
        res["clean_pr_auc"] = pr_auc(yt, p_clean[g["mask_test"]])
        res["test_flagged"] = int((p_clean[g["mask_test"]] >= THRESH).sum())

        robust = {}
        for name, fn in atk.ATTACKS.items():
            vals = []
            for seed in ATTACK_SEEDS:
                rng = np.random.default_rng(seed)
                h, scorer = fn(g, rng, ATTACK_RHO, query=oracle)
                p = scorer(oracle(h))
                vals.append(pr_auc(yt, p[g["mask_test"]]))
                if name == "rewire_search":
                    break                      # deterministic given seed; costly
            robust[name] = float(np.mean(vals))
            res[f"attack_{name}"] = robust[name]
        res["robust_pr_auc"] = float(np.mean(list(robust.values())))
        res["worst_attack_pr_auc"] = float(min(robust.values()))

        # 3. explanations, verified by the oracle --------------------------------
        test_ids = np.flatnonzero(g["mask_test"])
        order = test_ids[np.argsort(-p_clean[test_ids])]
        targets = order[:EXPLAIN_TARGETS]
        ex = _explain_and_verify(src, model_arr, g, targets, p_clean, oracle)
        res.update(ex)
    except SandboxError as e:
        return _fail(f"oracle: {e}", **res)
    finally:
        res["oracle_calls"] = oracle.calls
        res["predict_s_mean"] = oracle.time / max(1, oracle.calls)
        oracle.close()

    # 4. scalability ----------------------------------------------------------
    res.update(_scalability(src, model_arr, g, scale_path))

    # aggregate -------------------------------------------------------------
    res["speed_score"] = float(np.clip(1.0 - res["train_s"] / TRAIN_BUDGET_S, 0, 1) * 0.5
                               + np.clip(1.0 - res.get("explain_s_mean", 6) / 6.0, 0, 1) * 0.5)
    combined = sum(w * float(res.get(k, 0.0)) for k, w in WEIGHTS.items())
    if res["clean_pr_auc"] < 0.10:          # near chance (base rate ~0.02): gate
        combined *= 0.2
        res["gate"] = "clean PR-AUC below 0.10"
    res["combined_score"] = float(combined)
    res["eval_s"] = time.time() - t_start
    return res


def _explain_and_verify(src, model_arr, g, targets, p_clean, oracle):
    graph_noy = {"num_nodes": g["num_nodes"], "edge_index": g["edge_index"],
                 "edge_attr": g["edge_attr"]}
    flips, fid, sizes, plaus, times, errors = [], [], [], [], [], []
    try:
        ex_sb = Sandbox(src, "explain")
        r, _ = ex_sb.call({"cmd": "load"}, {"model": model_arr}, timeout=60)
        if not r.get("ok"):
            raise SandboxError(r.get("error"))
    except SandboxError as e:
        return {"explain_score": 0.0, "explain_error": f"explainer load: {e}"}
    msg, arrs = graph_arrays(graph_noy)
    try:
        for t in targets:
            t = int(t)
            p0 = p_clean[t]
            try:
                r, _ = ex_sb.call({"cmd": "explain", "edge": t, "max_edits": KAPPA, **msg},
                                  arrs, timeout=EXPLAIN_TIMEOUT_S)
                times.append(r["wall"])
                if not r.get("ok"):
                    raise EditError(r.get("error"))
                h, touched, new_id = apply_edits(graph_noy, t, r["edits"])
            except SandboxError as e:
                times.append(EXPLAIN_TIMEOUT_S)
                errors.append(str(e)[:120])
                flips.append(0.0); fid.append(0.0)
                ex_sb.close()                     # a hung explainer gets a fresh process
                ex_sb = Sandbox(src, "explain")
                ex_sb.call({"cmd": "load"}, {"model": model_arr}, timeout=60)
                continue
            except EditError as e:
                errors.append(str(e)[:120])
                flips.append(0.0); fid.append(0.0)
                continue
            p1 = oracle(h)[new_id[t]]           # independent re-scoring
            flipped = (p0 >= THRESH) and (p1 < THRESH)
            flips.append(float(flipped))
            fid.append(float(max(0.0, p0 - p1)))
            if flipped:
                sizes.append(len(r["edits"]))
                plaus.append(plausibility(graph_noy, h, touched))
    finally:
        ex_sb.close()
    n_pos = sum(1 for t in targets if p_clean[int(t)] >= THRESH)
    validity = float(np.mean(flips)) if flips else 0.0
    mean_p = float(np.mean([p_clean[int(t)] for t in targets]))
    fidelity = float(np.mean(fid)) if fid else 0.0
    size = float(np.mean(sizes)) if sizes else float(KAPPA)
    pl = float(np.mean(plaus)) if plaus else 0.0
    size_score = (1.0 - (size - 1) / KAPPA) if sizes else 0.0
    score = (0.35 * validity + 0.20 * min(1.0, fidelity / max(mean_p, 1e-6))
             + 0.20 * size_score + 0.25 * pl)
    if n_pos == 0:                               # nothing flagged: nothing to explain
        score = 0.0
    return {"explain_validity": validity,          # ATEX-CF misclassification rate
            "explain_fidelity": fidelity,          # ATEX-CF fidelity (prob drop)
            "explain_size": size,                  # ATEX-CF explanation size
            "explain_plausibility": pl,            # ATEX-CF plausibility
            "explain_s_mean": float(np.mean(times)) if times else EXPLAIN_TIMEOUT_S,
            "explain_targets_positive": n_pos,
            "explain_errors": "; ".join(errors[:3]),
            "explain_score": float(score)}


def _scalability(src, model_arr, g, scale_path):
    g4 = load_graph(scale_path)
    try:
        o = Oracle(src, model_arr)
    except SandboxError as e:
        return {"scal_score": 0.0, "scal_error": str(e)}
    try:
        base_mb = o.sb.peak_rss_mb()
        o(g)
        t1 = o.time
        mb1 = o.sb.peak_rss_mb()
        o(g4)
        t4 = o.time - t1
        mb4 = o.sb.peak_rss_mb()
    except SandboxError as e:
        return {"scal_score": 0.0, "scal_error": str(e)}
    finally:
        o.close()
    e_time = float(np.log(max(t4, 1e-3) / max(t1, 1e-3)) / np.log(4))
    d1, d4 = max(mb1 - base_mb, 1.0), max(mb4 - base_mb, 1.0)
    e_mem = float(np.log(d4 / d1) / np.log(4))
    eps = g4["edge_index"].shape[1] / max(t4, 1e-3)
    score = (0.5 * np.clip(2.0 - e_time, 0, 1) + 0.3 * np.clip(2.0 - e_mem, 0, 1)
             + 0.2 * np.clip((np.log10(eps) - 3) / 2, 0, 1))
    return {"scal_time_exponent": e_time, "scal_mem_exponent": e_mem,
            "scal_edges_per_s": float(eps), "scal_peak_mb_4x": mb4,
            "scal_score": float(score)}
