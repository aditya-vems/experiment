"""Evaluate one candidate program end to end (v1). Runs as root, outside the sandbox.

Every number is computed HERE from raw model outputs. The candidate never
sees test labels, never reports its own metrics, and never sees two related
graphs in one process:

 0. static policy check + maintainability (comment-stripped source)
 1. TRAIN   (sandbox): inductive split, train graph t<0.6, val graph t<0.8;
            returns opaque model bytes; CPU time and peak memory read from /proc
 2. CLEAN   (fresh sandbox): two independently relabelled copies of the test
            graph -> determinism + permutation-equivariance check, PR-AUC,
            pattern-cluster bootstrap CI, calibration (ECE)
 3. ATTACKS (one fresh sandbox per attacked graph): 5 precomputed transfer
            attacks x 3 seeds + an adaptive black-box rewiring attack
 4. EXPLAIN (one explainer sandbox; one fresh verification sandbox per
            target): harness-chosen targets, local edits only, harness-chosen
            features for added edges, collateral check, random-edit null model
 5. SCALE   (fresh sandboxes): warm-up on an unrelated graph, then timed runs
            at 1x/2x/4x; marginal cost exponent (constant padding cancels),
            memory growth, and accuracy at 4x
Every query graph is independently relabelled (node ids + edge order).
"""

from __future__ import annotations

import hashlib
import io
import os
import time
import tokenize

import numpy as np

import attacks as atk
from graphops import edges_touching, node_hops, relabel, unpermute
from metrics import (KAPPA, THRESH, EditError, apply_edits, atex_plausibility,
                     cluster_bootstrap_ci, ece, plausibility, pr_auc, random_local_edits)
from sandbox import Sandbox, SandboxError, graph_arrays, train_arrays
from static_checks import maintainability, policy_violations

TRAIN_BUDGET_S = 120.0
TRAIN_TIMEOUT_S = 200.0
PREDICT_TIMEOUT_S = 60.0
EXPLAIN_TIMEOUT_S = 20.0
N_TARGETS = 16
N_NULL = 8
ADAPTIVE_TRIES = 4
COLLATERAL_MAX = 0.02          # mean |dp| allowed on far-away test edges
MAX_MODEL_BYTES = 64 * 2**20
SEED = 20261209                # fixed harness seed (relabelling, targets, nulls)

WEIGHTS = {"explain_score": 0.30, "scal_score": 0.20, "maint_score": 0.20,
           "robust_score": 0.15, "clean_pr_auc": 0.10, "speed_score": 0.05}


def load_npz(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def load_graph(path):
    g = load_npz(path)
    g["num_nodes"] = int(g["num_nodes"])
    return g


def unlabelled(g):
    return {"num_nodes": int(g["num_nodes"]), "edge_index": g["edge_index"],
            "edge_attr": g["edge_attr"]}


def _fail(reason, **extra):
    out = {"combined_score": 0.0, "error": reason}
    out.update(extra)
    return out


class Fresh:
    """A fresh oracle process holding the frozen model; closed after use."""

    def __init__(self, src, model_arr, rng):
        self.sb = Sandbox(src, "oracle")
        self.rng = rng
        try:
            r, _ = self.sb.call({"cmd": "load"}, {"model": model_arr}, timeout=90)
        except SandboxError:
            self.sb.close()
            raise
        if not r.get("ok"):
            self.sb.close()
            raise SandboxError(f"load failed: {str(r.get('error'))[:200]}")

    def predict(self, g):
        gp, eperm, _ = relabel(g, self.rng)
        msg, arrs = graph_arrays(gp)
        r, out = self.sb.call({"cmd": "predict", **msg}, arrs, timeout=PREDICT_TIMEOUT_S)
        if not r.get("ok"):
            raise SandboxError(f"predict failed: {str(r.get('error'))[:200]}")
        p = out.get("p")
        if p is None or p.shape != (g["edge_index"].shape[1],):
            raise SandboxError("predict returned wrong shape")
        p = p.astype(np.float64)
        if not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
            raise SandboxError("predict must return finite probabilities in [0,1]")
        self.last_wall = r["wall"]
        return unpermute(p, eperm)

    def close(self):
        self.sb.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def one_shot(src, model_arr, g, rng):
    with Fresh(src, model_arr, rng) as f:
        return f.predict(g)


def strip_comments(src: str) -> str:
    out = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type != tokenize.COMMENT:
                out.append(tok)
        return tokenize.untokenize(out)
    except (tokenize.TokenError, IndentationError):
        return src


DATASETS = ("syn", "ibm")
GATE_FACTOR = 3.0              # clean PR-AUC must exceed 3x the test base rate


def evaluate_all(src: str, locked_dir: str, split: str = "dev") -> dict:
    """Score on both benchmarks; the optimised score is their mean. Per-dataset
    metrics are kept under 'syn/...' and 'ibm/...'; unprefixed keys are means."""
    out, per = {}, {}
    for ds in DATASETS:
        per[ds] = evaluate_source(src, locked_dir, f"{ds}_{split}")
        for k, v in per[ds].items():
            out[f"{ds}/{k}"] = v
    for k in set(per["syn"]) & set(per["ibm"]):
        a, b = per["syn"][k], per["ibm"][k]
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b)):
            out[k] = float((a + b) / 2)
    out["combined_score"] = float(np.mean([per[d]["combined_score"] for d in DATASETS]))
    errs = [f"{d}: {per[d]['error']}" for d in DATASETS if "error" in per[d]]
    if errs:
        out["error"] = "; ".join(errs)
    out["program_sha256"] = hashlib.sha256(src.encode()).hexdigest()
    return out


def evaluate_source(src: str, locked_dir: str, data: str = "syn_dev") -> dict:
    t_start = time.time()
    ds = data.split("_")[0]
    rng = np.random.default_rng(SEED)
    res = {"program_sha256": hashlib.sha256(src.encode()).hexdigest()}

    bad = policy_violations(src)
    if bad:
        return _fail("policy violation: " + "; ".join(bad[:8]), **res)
    res.update(maintainability(strip_comments(src)))

    g = load_graph(os.path.join(locked_dir, f"{data}.npz"))
    att = load_npz(os.path.join(locked_dir, f"attacks_{data}.npz"))
    mt = g["mask_test"]
    yt = g["y"][mt]

    # 1. train ------------------------------------------------------------------
    msg, arrs = train_arrays(g)
    with Sandbox(src, "train") as sb:
        try:
            r, out = sb.call({"cmd": "train", "budget_s": TRAIN_BUDGET_S, **msg}, arrs,
                             timeout=TRAIN_TIMEOUT_S)
        except SandboxError as e:
            return _fail(f"train: {e}", **res)
        res["train_cpu_s"] = sb.cpu_seconds()
        res["train_peak_mb"] = sb.peak_rss_mb()
        if not r.get("ok"):
            return _fail(f"train error: {str(r.get('error'))[:300]}", **res)
    model_arr = out.get("model")
    if model_arr is None or model_arr.ndim != 1:
        return _fail("train returned no model", **res)
    if model_arr.size > MAX_MODEL_BYTES:
        return _fail(f"model too large: {model_arr.size} bytes", **res)
    res["train_wall_s"] = r["wall"]
    res["model_bytes"] = int(model_arr.size)
    res["model_sha256"] = hashlib.sha256(model_arr.tobytes()).hexdigest()

    try:
        # 2. clean accuracy, determinism, calibration ----------------------------
        gq = unlabelled(g)
        with Fresh(src, model_arr, rng) as f:
            p_clean = f.predict(gq)
            p_again = f.predict(gq)
        res["nondeterminism"] = float(np.max(np.abs(p_clean - p_again)))
        if res["nondeterminism"] > 1e-3:
            return _fail("predict() is not deterministic / permutation-equivariant", **res)
        res["clean_pr_auc"] = pr_auc(yt, p_clean[mt])
        lo, hi = cluster_bootstrap_ci(yt, p_clean[mt], g["pattern_id"][mt])
        res["clean_pr_auc_ci_lo"], res["clean_pr_auc_ci_hi"] = lo, hi
        res["ece"] = ece(yt, p_clean[mt])
        res["test_flagged"] = int((p_clean[mt] >= THRESH).sum())

        # 3. attacks: one fresh process per attacked graph -------------------------
        robust = {}
        for name in atk.PRECOMPUTED:
            vals = []
            for seed in (11, 12, 13):
                k = f"{name}__{seed}__"
                h = {"num_nodes": int(att[k + "num_nodes"]), "edge_index": att[k + "edge_index"],
                     "edge_attr": att[k + "edge_attr"]}
                p = one_shot(src, model_arr, h, rng)
                score = 0.5 * (p[att[k + "idx_a"]] + p[att[k + "idx_b"]])
                vals.append(pr_auc(yt, score[mt]))
            robust[name] = float(np.mean(vals))
        robust["rewire_adaptive"] = _adaptive_rewire(src, model_arr, g, p_clean, rng)
        for name, v in robust.items():
            res[f"attack_{name}"] = v
        res["robust_pr_auc"] = float(np.mean(list(robust.values())))
        res["worst_attack_pr_auc"] = float(min(robust.values()))
        res["paper1_robust_pr_auc"] = float(np.mean([robust[a] for a in atk.PAPER1]))
        res["robust_rel_drop"] = float(1 - res["robust_pr_auc"] / max(res["clean_pr_auc"], 1e-6))
        res["robust_score"] = 0.5 * res["robust_pr_auc"] + 0.5 * res["worst_attack_pr_auc"]

        # 4. explanations ------------------------------------------------------------
        res.update(_explain(src, model_arr, g, p_clean, rng))
    except SandboxError as e:
        return _fail(f"oracle: {e}", **res)

    # an explanation of a useless detector is worth little
    res["explain_score"] = float(res.get("explain_score", 0.0) * min(1.0, res["clean_pr_auc"] / 0.3))

    # 5. scalability -----------------------------------------------------------------
    res.update(_scalability(src, model_arr, locked_dir, ds, g, res["clean_pr_auc"], rng))

    # aggregate ------------------------------------------------------------------------
    explain_cpu = res.get("explain_cpu_s_mean", EXPLAIN_TIMEOUT_S)
    res["speed_score"] = float(0.5 * np.clip(1 - res["train_cpu_s"] / (2 * TRAIN_BUDGET_S), 0, 1)
                               + 0.5 * np.clip(1 - explain_cpu / 10.0, 0, 1))
    combined = sum(w * float(res.get(k, 0.0)) for k, w in WEIGHTS.items())
    res["test_base_rate"] = float(yt.mean())
    if res["clean_pr_auc"] < GATE_FACTOR * res["test_base_rate"]:
        combined *= 0.2
        res["gate"] = f"clean PR-AUC below {GATE_FACTOR}x base rate"
    res["combined_score"] = float(combined)
    res["eval_s"] = time.time() - t_start
    return res


def _adaptive_rewire(src, model_arr, g, p_clean, rng):
    """Black-box rewiring against the candidate itself (fresh process per probe)."""
    crim = atk.criminal_accounts(g)
    elig = np.flatnonzero((g["y"] == 1) & g["mask_test"])
    k = max(1, int(round(atk.RHO * len(elig))))
    best_drop = np.zeros(len(elig))
    best_tgt = g["edge_index"][1, elig].copy()
    base = p_clean[elig]
    for _ in range(ADAPTIVE_TRIES):
        sel = rng.choice(len(elig), size=min(len(elig), 2 * k), replace=False)
        h = unlabelled(g)
        h["edge_index"] = g["edge_index"].copy()
        for i in sel:
            s, d = h["edge_index"][:, elig[i]]
            c = crim[(crim != s) & (crim != d)]
            h["edge_index"][1, elig[i]] = rng.choice(c)
        drop = base[sel] - one_shot(src, model_arr, h, rng)[elig[sel]]
        better = drop > best_drop[sel]
        best_drop[sel[better]] = drop[better]
        best_tgt[sel[better]] = h["edge_index"][1, elig[sel[better]]]
    top = np.argsort(-best_drop, kind="stable")[:k]
    top = top[best_drop[top] > 0]
    h = unlabelled(g)
    h["edge_index"] = g["edge_index"].copy()
    h["edge_index"][1, elig[top]] = best_tgt[top]
    p = one_shot(src, model_arr, h, rng)
    return pr_auc(g["y"][g["mask_test"]], p[g["mask_test"]])


def _pick_targets(g, p_clean, rng):
    """Harness-chosen targets: true illicit test edges the model flags,
    round-robin over laundering patterns (stratified), fixed seed."""
    tp = np.flatnonzero(g["mask_test"] & (g["y"] == 1) & (p_clean >= THRESH))
    by_pat = {}
    for e in rng.permutation(tp):
        by_pat.setdefault(int(g["pattern_id"][e]), []).append(int(e))
    order, pats = [], list(by_pat.values())
    while pats and len(order) < N_TARGETS:
        for lst in list(pats):
            order.append(lst.pop())
            if not lst:
                pats.remove(lst)
            if len(order) >= N_TARGETS:
                break
    return order


def _explain(src, model_arr, g, p_clean, rng):
    gq = unlabelled(g)
    targets = _pick_targets(g, p_clean, rng)
    res = {"explain_targets": len(targets)}
    if not targets:
        return {**res, "explain_score": 0.0, "explain_error": "model flags no true positives"}
    mt = g["mask_test"]
    flips, fids, size_s, pl_s, sizes_ok, pl_ok = [], [], [], [], [], []
    atex_flip, atex_fid, atex_size, atex_pl = [], [], [], []   # paper-exact (Appendix A.5)
    walls, cpus, errors, collateral_fail = [], [], [], 0
    proposals = {}
    ex = Sandbox(src, "explain")
    try:
        r, _ = ex.call({"cmd": "load"}, {"model": model_arr}, timeout=90)
        loaded = bool(r.get("ok"))
    except SandboxError as e:
        loaded, r = False, {"error": str(e)}
    if not loaded:
        ex.close()
        return {**res, "explain_score": 0.0, "explain_error": f"explainer load: {str(r.get('error'))[:200]}"}
    try:
        for t in targets:
            gp, eperm, nperm = relabel(gq, rng)
            inv_node = np.empty_like(nperm); inv_node[nperm] = np.arange(len(nperm))
            t_new = int(np.flatnonzero(eperm == t)[0])
            msg, arrs = graph_arrays(gp)
            cpu0 = ex.cpu_seconds()
            try:
                r, _ = ex.call({"cmd": "explain", "edge": t_new, "max_edits": KAPPA, **msg},
                               arrs, timeout=EXPLAIN_TIMEOUT_S)
                walls.append(r["wall"]); cpus.append(ex.cpu_seconds() - cpu0)
                if not r.get("ok"):
                    raise EditError(str(r.get("error"))[:120])
                proposals[t] = _map_edits(r.get("edits"), eperm, inv_node)
            except SandboxError as e:
                walls.append(EXPLAIN_TIMEOUT_S); cpus.append(EXPLAIN_TIMEOUT_S)
                errors.append(str(e)[:100])
                ex.close()
                ex = Sandbox(src, "explain")          # fresh explainer after a hang
                try:
                    r2, _ = ex.call({"cmd": "load"}, {"model": model_arr}, timeout=90)
                    if not r2.get("ok"):
                        break
                except SandboxError:
                    break
            except EditError as e:
                errors.append(str(e)[:100])
    finally:
        ex.close()

    # verification: one fresh oracle per target
    edit_rng = np.random.default_rng(SEED + 1)
    for t in targets:
        p0 = p_clean[t]
        try:
            h, touched, new_id = apply_edits(gq, t, proposals.get(t), edit_rng)
        except EditError as e:
            if t in proposals:
                errors.append(str(e)[:100])
            flips.append(0.0); fids.append(0.0); size_s.append(0.0); pl_s.append(0.0)
            atex_flip.append(0.0); atex_fid.append(0.0)        # no valid edit: no change
            continue
        p = one_shot(src, model_arr, h, rng)
        p1 = p[new_id[t]]
        far = mt & ~edges_touching(gq, node_hops(gq, touched, 2))
        keep_far = far & (new_id >= 0)
        coll = float(np.mean(np.abs(p[new_id[keep_far]] - p_clean[keep_far]))) if keep_far.any() else 0.0
        ok = (p1 < THRESH) and coll <= COLLATERAL_MAX
        if coll > COLLATERAL_MAX:
            collateral_fail += 1
        flips.append(float(ok))
        fids.append(float(np.clip((p0 - p1) / p0, 0, 1)))
        atex_flip.append(float(p1 < THRESH))
        atex_fid.append(float(p0 - p1))
        if p1 < THRESH:
            atex_size.append(len(proposals[t]))
            atex_pl.append(atex_plausibility(gq, h, touched))
        if ok:
            n_ed = len(proposals[t])
            pl = plausibility(gq, h, touched)
            sizes_ok.append(n_ed); pl_ok.append(pl)
            size_s.append(1 - (n_ed - 1) / KAPPA); pl_s.append(pl)
        else:
            size_s.append(0.0); pl_s.append(0.0)

    # null model: random local edits of the same size
    null_flips = []
    for t in targets[:N_NULL]:
        size = len(proposals[t]) if t in proposals else 2
        edits = random_local_edits(gq, t, max(1, size), edit_rng)
        try:
            h, _, new_id = apply_edits(gq, t, edits, edit_rng)
        except EditError:
            continue
        null_flips.append(float(one_shot(src, model_arr, h, rng)[new_id[t]] < THRESH))
    v = float(np.mean(flips))
    v0 = float(np.mean(null_flips)) if null_flips else 0.0
    core = (0.35 * max(0.0, v - v0) + 0.20 * float(np.mean(fids))
            + 0.20 * float(np.mean(size_s)) + 0.25 * float(np.mean(pl_s)))
    coverage = min(1.0, len(targets) / 8)
    return {**res,
            # ATEX-CF metrics exactly as defined in the paper (Appendix A.5):
            # flip of the model's own decision, absolute confidence drop over
            # all N targets, size and Eq. 9 plausibility over successful CFs
            "atex_misclassification": float(np.mean(atex_flip)),
            "atex_fidelity": float(np.mean(atex_fid)),
            "atex_size": float(np.mean(atex_size)) if atex_size else float("nan"),
            "atex_plausibility": float(np.mean(atex_pl)) if atex_pl else float("nan"),
            "atex_time_s": float(np.mean(walls)) if walls else EXPLAIN_TIMEOUT_S,
            "atex_n_targets": len(targets), "atex_n_success": len(atex_size),
            # harness variants (verified: collateral check; relative fidelity;
            # directed-cycle plausibility) used in the optimised score
            "explain_misclassification": v,
            "explain_fidelity": float(np.mean(fids)),
            "explain_size": float(np.mean(sizes_ok)) if sizes_ok else float(KAPPA),
            "explain_plausibility": float(np.mean(pl_ok)) if pl_ok else 0.0,
            "explain_time_s": float(np.mean(walls)) if walls else EXPLAIN_TIMEOUT_S,
            # safeguards
            "explain_null_flip_rate": v0,
            "explain_collateral_fail": collateral_fail,
            "explain_cpu_s_mean": float(np.mean(cpus)) if cpus else EXPLAIN_TIMEOUT_S,
            "explain_errors": "; ".join(errors[:3]),
            "explain_core": core,
            "explain_score": float(core * coverage)}


def _map_edits(edits, eperm, inv_node):
    """Map an edit list from the relabelled graph back to original ids."""
    if not isinstance(edits, list):
        raise EditError("edits must be a list")
    out = []
    E, n = len(eperm), len(inv_node)
    for ed in edits[:KAPPA + 1]:
        if not isinstance(ed, dict):
            raise EditError("edit must be a dict")
        m = {"op": ed.get("op")}
        for key in ("e",):
            if key in ed:
                v = ed[key]
                if not isinstance(v, int) or not 0 <= v < E:
                    raise EditError(f"bad {key} in {ed}")
                m[key] = int(eperm[v])
        for key in ("u", "v"):
            if key in ed:
                v = ed[key]
                if not isinstance(v, int) or not 0 <= v < n:
                    raise EditError(f"bad {key} in {ed}")
                m[key] = int(inv_node[v])
        out.append(m)
    return out


def _warm_graph(g):
    """Unrelated synthetic warm-up graph with g's feature width: amount and time
    from the generator, categorical columns resampled from g's rows."""
    from data_gen import generate
    w = generate(3000, 777)
    ea = w["edge_attr"]
    D = g["edge_attr"].shape[1]
    if D != ea.shape[1]:
        rows = g["edge_attr"][np.random.default_rng(777).integers(0, len(g["edge_attr"]), len(ea))].copy()
        rows[:, :2] = ea[:, :2]
        ea = rows
    return {"num_nodes": int(w["num_nodes"]), "edge_index": w["edge_index"], "edge_attr": ea}


def _scalability(src, model_arr, locked_dir, ds, g, clean_auc, rng):
    sizes = {"1x": unlabelled(g),
             "2x": load_graph(os.path.join(locked_dir, f"{ds}_scale2x.npz")),
             "4x": load_graph(os.path.join(locked_dir, f"{ds}_scale4x.npz"))}
    warm = _warm_graph(g)
    times = {k: [] for k in sizes}
    mem = {k: [] for k in sizes}
    p4 = None
    try:
        for rep in range(2):
            for k, gg in sizes.items():
                with Fresh(src, model_arr, rng) as f:
                    f.predict(warm)                           # warm-up on an unrelated graph
                    base = f.sb.peak_rss_mb()
                    f.sb.reset_peak()
                    p = f.predict(unlabelled(gg))
                    times[k].append(f.last_wall)
                    mem[k].append(max(f.sb.peak_rss_mb() - base, 0.0))
                    if k == "4x" and rep == 0:
                        p4 = p
    except SandboxError as e:
        return {"scal_score": 0.0, "scal_error": str(e)[:200]}
    t = {k: float(np.median(v)) for k, v in times.items()}
    m = {k: float(np.median(v)) for k, v in mem.items()}
    num, den = t["4x"] - t["2x"], t["2x"] - t["1x"]
    k_time = float(np.log2(num / den)) if num > 0 and den > 0 else float(np.log(t["4x"] / t["1x"]) / np.log(4))
    k_mem = float(np.log((m["4x"] + 8) / (m["1x"] + 8)) / np.log(4))
    g4 = sizes["4x"]
    auc4 = pr_auc(g4["y"][g4["mask_test"]], p4[g4["mask_test"]])
    eps = g4["edge_index"].shape[1] / max(t["4x"], 1e-3)
    score = (0.45 * np.clip((1.5 - k_time) / 0.5, 0, 1) + 0.25 * np.clip((1.5 - k_mem) / 0.5, 0, 1)
             + 0.30 * np.clip((np.log10(eps) - 4) / 3, 0, 1))
    # must stay accurate at scale; compared as lift over the base rate because
    # the larger graphs have a lower illicit rate than the 1x graph
    base1 = float(g["y"][g["mask_test"]].mean())
    base4 = float(g4["y"][g4["mask_test"]].mean())
    lift1, lift4 = clean_auc / base1, auc4 / base4
    if lift4 < 0.6 * lift1:
        score = 0.0
    return {"scal_time_exponent": k_time, "scal_mem_exponent": k_mem,
            "scal_edges_per_s": float(eps), "scal_mem_mb_4x": m["4x"],
            "scal_pr_auc_4x": auc4, "scal_lift_1x": lift1, "scal_lift_4x": lift4,
            "scal_score": float(score)}
