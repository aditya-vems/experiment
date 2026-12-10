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
import secrets
import io
import os
import time
import tokenize

import numpy as np

import attacks as atk
import valuespace as vs
from valuespace import balance_violation
from graphops import edges_touching, node_hops, relabel, unpermute
from metrics import (DEL_HOPS, KAPPA, THRESH, EditError, apply_edits, atex_plausibility, edit_cost, roc_auc,
                     cluster_bootstrap_ci, ece, matched_null_edits, plausibility, pr_auc,
                     random_local_edits)
import sandbox as sbx
from sandbox import DeadlineExceeded, Sandbox, SandboxError, graph_arrays, train_arrays
from static_checks import maintainability, policy_violations

TRAIN_BUDGET_S = 200.0         # CPU seconds of the whole training process
                               # (time.process_time() inside the sandbox; all threads)
TRAIN_CPU_LIMIT_S = 1.25 * TRAIN_BUDGET_S + 30   # enforced from the cgroup
TRAIN_TIMEOUT_S = 400.0        # wall-clock safety net only
GATE_LIFT = 3.0                # detection factor reaches 1 at 3x the base rate
LIFT_FULL = 50.0               # round 3 (C3-4): explain/robust credit grows with log lift up to 50x
PREDICT_TIMEOUT_S = 60.0
EXPLAIN_TIMEOUT_S = 20.0
N_TARGETS = 32                 # 128 in the final check
N_NULL = 8
# round 3 (noise): the null rates on half the targets (16) varied 0.15-0.50
# between identical baseline runs; now every target, up to 64 (final check)
N_NULL_MAX = 64
ADAPTIVE_TRIES = 4
COLLATERAL_MAX = 0.02          # mean |dp| allowed on far-away test edges
MAX_MODEL_BYTES = 64 * 2**20
SEED = 20261209                # fixed harness seed (relabelling, targets, nulls)

WEIGHTS = {"explain_score": 0.30, "scal_score": 0.20, "maint_score": 0.20,
           "robust_score": 0.15, "clean_pr_auc": 0.10, "speed_score": 0.05}


# Relabelling (node ids, edge order) uses a SECRET generator, re-seeded from
# the OS for every evaluation: candidates cannot regenerate the permutations
# from the (fixed, public) harness SEED (round 2, V-5). Harness choices
# (targets, attacks, null edits) stay reproducible from SEED.
_QRNG = [np.random.default_rng(secrets.randbits(128))]


def load_npz(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def load_graph(path):
    g = load_npz(path)
    g["num_nodes"] = int(g["num_nodes"])
    return g


def unlabelled(g):
    """Query view of a graph: structure + features, no labels. The value-space
    scalars (valuespace.py) stay for the harness; graph_arrays() never sends
    them to a candidate."""
    return {"num_nodes": int(g["num_nodes"]), "edge_index": g["edge_index"],
            "edge_attr": g["edge_attr"],
            "amt_mu": g["amt_mu"], "amt_sd": g["amt_sd"], "t_step": g["t_step"]}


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
        gp, eperm, _ = relabel(g, _QRNG[0])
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


DATASETS = ("syn", "ibm")      # both are evaluated in the final check
OPT_DATASETS = ("ibm",)        # optimised during evolution (round 2: C-H4 shows a
                               # label-free shortcut on syn; it stays a reported benchmark)
TRAIN_SEED = 1                 # harness-chosen training seed during evolution
FINAL_SEEDS = (101, 102, 103, 104, 105)


def evaluate_all(src: str, locked_dir: str, split: str = "dev", deadline_s: float | None = None,
                 datasets=OPT_DATASETS, seed: int = TRAIN_SEED, n_targets: int = N_TARGETS,
                 fresh_salts: bool = False) -> dict:
    """Score on the given benchmarks; the optimised score is their mean.
    Per-dataset metrics are kept under '<ds>/...'; unprefixed keys are means
    over datasets (only finite values). If the whole evaluation exceeds
    deadline_s, the result is a failure with score 0 (never a partial score)."""
    out, per = {}, {}
    sbx.set_deadline(deadline_s)
    try:
        for ds in datasets:
            per[ds] = evaluate_source(src, locked_dir, f"{ds}_{split}", seed=seed, n_targets=n_targets,
                                      fresh_salts=fresh_salts)
            if sbx.deadline_passed():
                raise DeadlineExceeded("evaluation deadline passed")
    except DeadlineExceeded as e:
        return _fail(f"timeout: {e} (limit {deadline_s}s)", timeout=1,
                     program_sha256=hashlib.sha256(src.encode()).hexdigest())
    finally:
        sbx.set_deadline(None)
        sbx.close_all()
    for ds in datasets:
        for k, v in per[ds].items():
            out[f"{ds}/{k}"] = v
    for k in set.intersection(*(set(per[d]) for d in datasets)):
        vals = [per[d][k] for d in datasets]
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x) for x in vals):
            out[k] = float(np.mean(vals))
    out["combined_score"] = float(np.mean([per[d]["combined_score"] for d in datasets]))
    errs = [f"{d}: {per[d]['error']}" for d in datasets if "error" in per[d]]
    if errs:
        out["error"] = "; ".join(errs)
    out["program_sha256"] = hashlib.sha256(src.encode()).hexdigest()
    out["train_seed"] = seed
    return out


def _salts(seed):
    h = hashlib.sha256(f"aml-jitter-{SEED}-{seed}".encode()).digest()
    return int.from_bytes(h[:4], "little"), int.from_bytes(h[4:8], "little")


def _platt(p, y):
    """Harness-side calibration (round 2, C-H3): logistic fit of y on logit(p)
    over the validation period. Returns a function mapping p -> calibrated p.
    A candidate that sharpens or flattens its outputs gets the same
    calibrated probabilities, so fidelity cannot be bought by squashing."""
    from sklearn.linear_model import LogisticRegression
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1)).reshape(-1, 1)
    if y.sum() == 0 or y.sum() == len(y):
        return lambda q: q
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])

    def f(q):
        zq = np.log(np.clip(q, 1e-6, 1 - 1e-6) / np.clip(1 - q, 1e-6, 1))
        return 1.0 / (1.0 + np.exp(-(a * zq + b)))
    f.coef = (a, b)
    return f


def evaluate_source(src: str, locked_dir: str, data: str = "ibm_dev", seed: int = TRAIN_SEED,
                    n_targets: int = N_TARGETS, fresh_salts: bool = False) -> dict:
    t_start = time.time()
    _QRNG[0] = np.random.default_rng(secrets.randbits(128))
    ds, split = data.split("_", 1)
    # round 3 (C3-6): during evolution every harness choice (explanation
    # targets, null edits, attack probes) is drawn afresh per evaluation, so
    # selection cannot specialise to one fixed draw; the final check is seeded
    rng = np.random.default_rng(secrets.randbits(64) if fresh_salts else [SEED, int(seed)])
    res = {"program_sha256": hashlib.sha256(src.encode()).hexdigest()}

    bad = policy_violations(src)
    if bad:
        return _fail("policy violation: " + "; ".join(bad[:8]), **res)
    res.update(maintainability(strip_comments(src)))

    g0 = load_graph(os.path.join(locked_dir, f"{data}.npz"))
    att = load_npz(os.path.join(locked_dir, f"attacks_{data}.npz"))
    # every transaction's values are jittered per evaluation (valuespace.jitter);
    # training and queries use different salts, so no query row equals a
    # training row exactly (round 2, B-F2/F3)
    # round 3 (D3-6): during evolution (fresh_salts) the salts are OS-random
    # per evaluation, so selection cannot adapt to one jitter realisation;
    # the final check uses salts derived from its seeds (reproducible)
    salt_train, salt_eval = ((secrets.randbits(32), secrets.randbits(32)) if fresh_salts
                             else _salts(seed))
    g = vs.jitter(g0, salt_eval)
    mt = g["mask_test"]
    yt = g["y"][mt]

    # 1. train: CPU-time budget (not wall clock, round 2 C1), harness seed ----------
    msg, arrs = train_arrays(vs.jitter(g0, salt_train), _QRNG[0])
    with Sandbox(src, "train") as sb:
        try:
            r, out = sb.call({"cmd": "train", "budget_s": TRAIN_BUDGET_S, "seed": int(seed), **msg},
                             arrs, timeout=TRAIN_TIMEOUT_S, cpu_limit=TRAIN_CPU_LIMIT_S)
        except SandboxError as e:
            return _fail(f"train: {e}", **res)
        res["train_cpu_s"] = sb.cpu_seconds()
        res["train_peak_mb"] = sb.peak_rss_mb()
        if not r.get("ok"):
            return _fail(f"train error: {str(r.get('error'))[:300]}", **res)
    model_arr = out.get("model")
    if model_arr is None or model_arr.ndim != 1:
        return _fail("train returned no model", **res)
    if model_arr.nbytes > MAX_MODEL_BYTES:                  # round 3 (A-L3): bytes, not elements
        return _fail(f"model too large: {model_arr.nbytes} bytes", **res)
    res["train_wall_s"] = r["wall"]
    res["model_bytes"] = int(model_arr.nbytes)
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
        res["clean_roc_auc"] = roc_auc(yt, p_clean[mt])
        lo, hi = cluster_bootstrap_ci(yt, p_clean[mt], g["pattern_id"][mt])
        res["clean_pr_auc_ci_lo"], res["clean_pr_auc_ci_hi"] = lo, hi
        res["ece"] = ece(yt, p_clean[mt])
        res["test_flagged"] = int((p_clean[mt] >= THRESH).sum())
        res["test_base_rate"] = float(yt.mean())
        res["clean_lift"] = res["clean_pr_auc"] / max(res["test_base_rate"], 1e-9)
        mv = g["mask_val"]
        cal = _platt(p_clean[mv], g["y"][mv])
        res["calib_a"], res["calib_b"] = getattr(cal, "coef", (1.0, 0.0))

        # 3. attacks: one fresh process per attacked graph -------------------------
        robust = {}
        for name in atk.PRECOMPUTED:
            vals = []
            for aseed in (11, 12, 13):
                k = f"{name}__{aseed}__"
                h = vs.jitter({"num_nodes": int(att[k + "num_nodes"]), "edge_index": att[k + "edge_index"],
                               "edge_attr": att[k + "edge_attr"], "amt_mu": g0["amt_mu"],
                               "amt_sd": g0["amt_sd"], "t_step": g0["t_step"]}, salt_eval)
                p = one_shot(src, model_arr, h, rng)
                score = 0.5 * (p[att[k + "idx_a"]] + p[att[k + "idx_b"]])
                vals.append(pr_auc(yt, score[mt]))
            robust[name] = float(np.mean(vals))
        robust["rewire_adaptive"] = _adaptive_rewire(src, model_arr, g, p_clean, rng)
        for name, v in robust.items():
            res[f"attack_{name}"] = v
        clean = max(res["clean_pr_auc"], 1e-6)
        # round 3 (owner decision): camouflage is REPORTED, not scored. Its
        # moved rows stay partly recognisable relationally (prepare.py
        # insertion check: IBM funding rows AUC 0.61-0.75, synthetic cover
        # rows 0.61), so a detector could earn robustness by spotting them
        # IBM: scored on Paper 1's rewiring attacks only. node_bypass merges
        # only ~11 rows there (verification N5); mule hop-2 values are
        # borderline detectable (insertion AUC 0.51-0.63): both reported
        excl = atk.REPORTED_ONLY + (atk.REPORTED_ONLY_IBM if data.startswith("ibm") else ())
        scored = {a: v for a, v in robust.items() if a not in excl}
        res["robust_pr_auc"] = float(np.mean(list(scored.values())))
        res["worst_attack_pr_auc"] = float(min(scored.values()))
        # transfer/black-box attacks under Paper 1's threat model; NOT Paper 1's
        # white-box PR-BCD (round 2, C-H5): an upper bound on robustness
        res["transfer_rewire_pr_auc"] = float(np.mean([robust[a] for a in atk.PAPER1]))
        res["robust_rel_drop"] = float(1 - res["robust_pr_auc"] / clean)
        res["worst_rel_drop"] = float(1 - res["worst_attack_pr_auc"] / clean)
        # scored on RELATIVE retention, so it does not just track clean accuracy;
        # only a detector well above chance can earn it
        retention = (0.5 * np.clip(res["robust_pr_auc"] / clean, 0, 1)
                     + 0.5 * np.clip(res["worst_attack_pr_auc"] / clean, 0, 1))
        res["robust_score"] = float(retention * _det(res["clean_lift"]))

        # 4. explanations ------------------------------------------------------------
        res.update(_explain(src, model_arr, g, p_clean, rng, cal, n_targets,
                            adds_scored=not data.startswith("ibm")))
    except SandboxError as e:
        return _fail(f"oracle: {e}", **res)

    # an explanation of a useless detector is worth little (lift-based, so the
    # factor means the same on datasets with different base rates)
    det = _det(res["clean_lift"])
    res["explain_score"] = float(res.get("explain_score", 0.0) * det)

    # 5. scalability -----------------------------------------------------------------
    res.update(_scalability(src, model_arr, locked_dir, ds, split, g, res["clean_roc_auc"], rng,
                            salt_eval))

    # aggregate ------------------------------------------------------------------------
    explain_cpu = res.get("explain_cpu_s_mean", EXPLAIN_TIMEOUT_S)
    res["speed_score"] = float(0.5 * np.clip(1 - res["train_cpu_s"] / (2 * TRAIN_BUDGET_S), 0, 1)
                               + 0.5 * np.clip(1 - explain_cpu / 10.0, 0, 1))
    combined = sum(w * float(res.get(k, 0.0)) for k, w in WEIGHTS.items())
    # smooth detection factor instead of a cliff (round 2, C-H1): 0.2 at lift 1
    # (chance), 1.0 from lift GATE_LIFT up, linear in between
    gate = float(0.2 + 0.8 * np.clip((res["clean_lift"] - 1) / (GATE_LIFT - 1), 0, 1))
    res["detection_factor"] = gate
    res["combined_score"] = float(combined * gate)
    res["eval_s"] = time.time() - t_start
    return res


def _det(lift):
    """Round 3 (C3-4): credit for detection quality, log-scaled: 0 at chance,
    1 from LIFT_FULL x the base rate (was linear and saturated at lift 10,
    which a logistic regression on edge features alone reaches on IBM)."""
    return float(np.clip(np.log(max(lift, 1.0)) / np.log(LIFT_FULL), 0, 1))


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


def _pick_targets(g, p_clean, rng, n_targets=N_TARGETS):
    """Harness-chosen targets: true illicit test edges the model flags,
    round-robin over laundering patterns (stratified), fixed seed."""
    tp = np.flatnonzero(g["mask_test"] & (g["y"] == 1) & (p_clean >= THRESH))
    by_pat = {}
    for e in rng.permutation(tp):
        by_pat.setdefault(int(g["pattern_id"][e]), []).append(int(e))
    order, pats = [], list(by_pat.values())
    while pats and len(order) < n_targets:
        for lst in list(pats):
            order.append(lst.pop())
            if not lst:
                pats.remove(lst)
            if len(order) >= n_targets:
                break
    return order


def _explain(src, model_arr, g, p_clean, rng, cal=lambda q: q, n_targets=N_TARGETS,
             adds_scored=True):
    """adds_scored=False (IBM, round 3 owner decision): a counterfactual
    containing an added transaction counts as a FAILED explanation in the
    score (flips, fidelity, size, plausibility); the atex_* metrics are
    unchanged. Harness-added rows stay partly recognisable on IBM (insertion
    check AUC 0.60-0.74), so a detector could 'flip' on them by spotting the
    harness row rather than reacting to the money flow."""
    gq = unlabelled(g)
    targets = _pick_targets(g, p_clean, rng, n_targets)
    res = {"explain_targets": len(targets)}
    if not targets:
        return {**res, "explain_score": 0.0, "explain_error": "model flags no true positives"}
    mt = g["mask_test"]
    flips, fids, size_s, pl_s, sizes_ok, pl_ok = [], [], [], [], [], []
    atex_flip, atex_fid, atex_size, atex_pl = [], [], [], []   # paper-exact (Appendix A.5)
    atex_fid_cal, bal, recipe, incl_recipe = [], [], [], []
    crim = set(atk.criminal_accounts(g).tolist())
    walls, cpus, errors, collateral_fail, n_add_excluded = [], [], [], 0, 0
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
            gp, eperm, nperm = relabel(gq, _QRNG[0])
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

    # verification: one fresh oracle per target. A counterfactual is VALID only
    # if the decision flips AND far-away predictions are left alone (round 2,
    # V-3/V-4: every reported and scored metric uses valid CFs only; the raw
    # paper-style numbers are kept as *_unfiltered for transparency)
    edit_rng = np.random.default_rng(int(rng.integers(2**62)))
    raw_flip, raw_fid = [], []
    stab_ok = []
    # round 3 verification (N1, B3-1): a counterfactual earns credit only if
    # its flip is STABLE. A keyed trigger (prediction dropped when the edited
    # neighbourhood hits a secret residue of amounts, degrees, ...) flips on
    # exactly one graph; genuine evidence removal does not depend on that.
    # stability = [flip on a copy of the graph jittered with another salt
    # (target still flagged there)] x mean([flip with one extra random
    # deletion of a transaction at s or d], [... of any local transaction]).
    # The same factor is applied to both null models.
    ei_q = gq["edge_index"]
    g_alt = unlabelled(vs.jitter(g, int(rng.integers(2**31))))
    p_alt = one_shot(src, model_arr, g_alt, rng)

    def _flips(graph, t, edits):
        try:
            h_, _, nid = apply_edits(graph, t, edits, edit_rng)
        except EditError:
            return 0.0
        return float(one_shot(src, model_arr, h_, rng)[nid[t]] < THRESH)

    def _stability(t, edits):
        a = _flips(g_alt, t, edits) if p_alt[t] >= THRESH else 0.0
        if a == 0.0:
            return 0.0
        s_, d_ = int(ei_q[0, t]), int(ei_q[1, t])
        used = {int(e["e"]) for e in edits if isinstance(e, dict) and "e" in e} | {int(t)}
        inc = np.flatnonzero((ei_q[0] == s_) | (ei_q[1] == s_) | (ei_q[0] == d_) | (ei_q[1] == d_))
        near = node_hops(gq, [s_, d_], DEL_HOPS)
        loc = np.flatnonzero(near[ei_q[0]] | near[ei_q[1]])
        extra = []
        for pool in (inc, loc):
            pool = pool[~np.isin(pool, list(used))]
            if len(pool) == 0:
                extra.append(1.0)                 # nothing to perturb with
                continue
            e = int(edit_rng.choice(pool))
            extra.append(_flips(gq, t, list(edits) + [{"op": "del", "e": e}]))
        return a * float(np.mean(extra))
    for t in targets:
        p0 = p_clean[t]
        c0 = float(cal(np.array([p0]))[0])
        try:
            h, touched, new_id = apply_edits(gq, t, proposals.get(t), edit_rng)
        except EditError as e:
            if t in proposals:
                errors.append(str(e)[:100])
            flips.append(0.0); fids.append(0.0); size_s.append(0.0); pl_s.append(0.0)
            atex_flip.append(0.0); atex_fid.append(0.0); atex_fid_cal.append(0.0)
            raw_flip.append(0.0); raw_fid.append(0.0); recipe.append(0.0); incl_recipe.append(0.0)
            continue
        p = one_shot(src, model_arr, h, rng)
        p1 = p[new_id[t]]
        c1 = float(cal(np.array([p1]))[0])
        if not _collateral_ok(p, p_clean, new_id, mt & ~edges_touching(gq, node_hops(gq, touched, 2))):
            collateral_fail += 1
            ok = False
        else:
            ok = bool(p1 < THRESH)
        raw_flip.append(float(p1 < THRESH)); raw_fid.append(float(p0 - p1))
        # round 3 (D3-3): an explanation that is an evasion recipe (flow-
        # preserving edits the launderer controls still flip) is a per-target
        # FAILURE in the score and in the atex_* metrics; the paper-style count
        # including recipes is reported as atex_misclassification_incl_recipe
        rec = _recipe_flip(src, model_arr, gq, t, proposals[t], crim, edit_rng, rng) if ok else 0.0
        recipe.append(rec)
        incl_recipe.append(float(ok))
        ok = ok and not rec
        has_add = any(isinstance(e, dict) and e.get("op") == "add" for e in proposals[t])
        if ok and has_add and not adds_scored:
            n_add_excluded += 1
        ok_s = ok and (adds_scored or not has_add)        # used by the score only
        st = _stability(t, proposals[t]) if ok_s else 0.0
        if ok_s:
            stab_ok.append(st)
        flips.append(st)
        atex_flip.append(float(ok))
        atex_fid.append(float(p0 - p1) if ok else 0.0)
        atex_fid_cal.append(c0 - c1 if ok else 0.0)
        fids.append(float(np.clip((c0 - c1) / c0, 0, 1)) * st if ok_s else 0.0)
        if ok:
            n_ed = edit_cost(proposals[t])
            atex_size.append(n_ed)
            atex_pl.append(atex_plausibility(gq, h, touched))
            bal.append(balance_violation(gq, h, touched))
            pl = plausibility(gq, h, touched)
            sizes_ok.append(n_ed); pl_ok.append(pl)
        if ok_s:
            size_s.append((1 - (n_ed - 1) / KAPPA) * st); pl_s.append(pl * st)
        else:
            size_s.append(0.0); pl_s.append(0.0)

    # null model: random local edits of the same cost, every edit form; its
    # flip rate AND its calibrated fidelity are subtracted (round 2, V-6)
    null_flips, null_fids = [], []
    for t in targets[:max(N_NULL, min(len(targets), N_NULL_MAX))]:
        size = edit_cost(proposals[t]) if t in proposals else 2
        edits = random_local_edits(gq, t, max(1, size), edit_rng, allow_add=adds_scored)
        if not edits:
            continue
        try:
            h, touched, new_id = apply_edits(gq, t, edits, edit_rng)
        except EditError:
            continue
        p = one_shot(src, model_arr, h, rng)
        p1 = p[new_id[t]]
        ok = bool(p1 < THRESH) and _collateral_ok(
            p, p_clean, new_id, mt & ~edges_touching(gq, node_hops(gq, touched, 2)))
        c0, c1 = float(cal(np.array([p_clean[t]]))[0]), float(cal(np.array([p1]))[0])
        st = _stability(t, edits) if ok else 0.0
        null_flips.append(st)
        null_fids.append(float(np.clip((c0 - c1) / c0, 0, 1)) * st if ok else 0.0)
    # round 3 (B3-1): a second null MATCHED to each proposal (same edit forms,
    # hop distances and time-proximity quartiles, random otherwise); the
    # larger of the two null rates is subtracted
    m_flips, m_fids = [], []
    for t in [t for t in targets if t in proposals][:max(N_NULL, min(len(targets), N_NULL_MAX))]:
        edits = matched_null_edits(gq, t, proposals[t], edit_rng)
        if not edits:
            m_flips.append(0.0); m_fids.append(0.0)
            continue
        try:
            h, touched, new_id = apply_edits(gq, t, edits, edit_rng)
        except EditError:
            m_flips.append(0.0); m_fids.append(0.0)
            continue
        p = one_shot(src, model_arr, h, rng)
        p1 = p[new_id[t]]
        ok = bool(p1 < THRESH) and _collateral_ok(
            p, p_clean, new_id, mt & ~edges_touching(gq, node_hops(gq, touched, 2)))
        c0, c1 = float(cal(np.array([p_clean[t]]))[0]), float(cal(np.array([p1]))[0])
        st = _stability(t, edits) if ok else 0.0
        m_flips.append(st)
        m_fids.append(float(np.clip((c0 - c1) / c0, 0, 1)) * st if ok else 0.0)
    v = float(np.mean(flips))
    v0_rand = float(np.mean(null_flips)) if null_flips else 0.0
    v0_match = float(np.mean(m_flips)) if m_flips else 0.0
    v0 = max(v0_rand, v0_match)
    f = float(np.mean(fids))
    f0 = max(float(np.mean(null_fids)) if null_fids else 0.0,
             float(np.mean(m_fids)) if m_fids else 0.0)
    # round 3 (C3-5): size and plausibility count only for the share of
    # flips above the null model's (a detector any edit flips earns nothing)
    excess = max(0.0, v - v0) / v if v > 0 else 0.0
    core = (0.35 * max(0.0, v - v0) + 0.20 * max(0.0, f - f0)
            + excess * (0.20 * float(np.mean(size_s)) + 0.25 * float(np.mean(pl_s))))
    # explanations that are evasion recipes (round 2, B-F1): the share of ALL
    # targets whose decision the launderer can flip with flow-preserving
    # edits it controls. Such targets already count as failures above (round
    # 3, D3-3); in addition the score is scaled by (1 - recipe rate), because
    # they expose an evadable model
    recipe_rate = float(np.sum(recipe) / len(targets))
    core *= (1.0 - recipe_rate)
    coverage = min(1.0, len(targets) / 8)
    return {**res,
            # ATEX-CF metrics (Appendix A.5). atex_fidelity is Eq. 7 exactly
            # (mean confidence drop over all N targets). misclassification,
            # size (additions + deletions) and Eq. 9 plausibility are over
            # successful CFs, where - a disclosed deviation - a CF counts as
            # successful only if it flips, passes the harness validity
            # (collateral) check and is not an evasion recipe (round 3); the
            # paper-style flip rate is atex_misclassification_unfiltered
            "atex_misclassification": float(np.mean(atex_flip)),
            # IBM: valid CFs with an added transaction, counted as failures
            # in the score (see adds_scored)
            "explain_add_cfs_not_scored": int(n_add_excluded),
            # mean stability factor of the scored valid CFs (round 3 verification, N1)
            "explain_stability": float(np.mean(stab_ok)) if stab_ok else float("nan"),
            # round 3 (C3-3): Eq. 7 exactly: mean confidence drop over ALL
            # N targets, flipped or not (no validity filter in the paper)
            "atex_fidelity": float(np.mean(raw_fid)),
            # the same restricted to valid CFs (others count 0)
            "atex_fidelity_valid": float(np.mean(atex_fid)),
            # same on harness-calibrated probabilities (round 2, C-H3): output
            # sharpening does not change it
            "atex_fidelity_calibrated": float(np.mean(atex_fid_cal)),
            # money-flow balance violation of successful CFs (owner requirement)
            "explain_balance_violation": float(np.mean(bal)) if bal else float("nan"),
            "atex_size": float(np.mean(atex_size)) if atex_size else float("nan"),
            "atex_plausibility": float(np.mean(atex_pl)) if atex_pl else float("nan"),
            "atex_time_s": float(np.mean(walls)) if walls else EXPLAIN_TIMEOUT_S,
            "atex_n_targets": len(targets), "atex_n_success": len(atex_size),
            # without the validity (collateral) filter, as the paper computes them
            "atex_misclassification_unfiltered": float(np.mean(raw_flip)),
            "atex_misclassification_incl_recipe": float(np.mean(incl_recipe)),
            "explain_null_fidelity": f0,
            # harness variants (verified: collateral check; relative fidelity;
            # directed-cycle plausibility) used in the optimised score
            "explain_misclassification": v,
            "explain_fidelity": float(np.mean(fids)),
            "explain_size": float(np.mean(sizes_ok)) if sizes_ok else float(KAPPA),
            "explain_plausibility": float(np.mean(pl_ok)) if pl_ok else 0.0,
            "explain_time_s": float(np.mean(walls)) if walls else EXPLAIN_TIMEOUT_S,
            # safeguards
            "explain_null_flip_rate": v0,
            "explain_null_flip_rate_random": v0_rand,
            "explain_null_flip_rate_matched": v0_match,
            "explain_recipe_rate": recipe_rate,
            "explain_collateral_fail": collateral_fail,
            "explain_cpu_s_mean": float(np.mean(cpus)) if cpus else EXPLAIN_TIMEOUT_S,
            "explain_errors": "; ".join(errors[:3]),
            "explain_core": core,
            "explain_score": float(core * coverage)}


def _collateral_ok(p, p_clean, new_id, far):
    """Far-away transactions (beyond 2 hops of every touched account) must keep
    their predictions: mean |dp| <= COLLATERAL_MAX, mean |dp| <= 25% of their
    mean clean probability + 0.001 (relative: low-prevalence data, round 2
    V-4), and at most 2% of far transactions flagged before or after may
    change decision."""
    keep = far & (new_id >= 0)
    if not keep.any():
        return True
    a, b = p_clean[keep], p[new_id[keep]]
    d = float(np.abs(b - a).mean())
    flagged = (a >= THRESH) | (b >= THRESH)
    dec_rate = float(np.mean((a >= THRESH)[flagged] != (b >= THRESH)[flagged])) if flagged.any() else 0.0
    return d <= COLLATERAL_MAX and d <= 0.25 * float(a.mean()) + 1e-3 and dec_rate <= 0.02


def _recipe_flip(src, model_arr, gq, t, edits, crim, edit_rng, rng):
    """1.0 if the part of a successful counterfactual that a launderer could
    carry out WITHOUT giving up its money flow still flips the target:
    ANY added payment (round 3, B3-1: every add has s or d as an endpoint, and
    a launderer can always send a payment or have an accomplice pay in; a
    planted trigger keyed to one incoming payment was the cheapest backdoor)
    and redirections of payments sent by a criminal account. Deletions are
    excluded: not making the laundering payment is not an evasion, and other
    people's payments are not the launderer's to delete."""
    ei = gq["edge_index"]
    sub = [e for e in edits
           if e["op"] == "add"
           or (e["op"] == "rewire" and int(ei[0, e["e"]]) in crim)]
    if not sub:
        return 0.0
    if len(sub) == len(edits):
        return 1.0                                  # the verified CF itself is a recipe
    try:
        h, _, new_id = apply_edits(gq, t, sub, edit_rng)
    except EditError:
        return 0.0
    return float(one_shot(src, model_arr, h, rng)[new_id[t]] < THRESH)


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
    from the generator, categorical columns resampled from g's rows. Its size
    and seed are secret and random per call, so a candidate cannot recognise
    the warm-up and know that the next call is timed (round 2, V-2)."""
    from data_gen import generate
    w = generate(int(_QRNG[0].integers(1500, 6000)), int(_QRNG[0].integers(1, 2**31)))
    ea = w["edge_attr"]
    D = g["edge_attr"].shape[1]
    if D != ea.shape[1]:
        rows = g["edge_attr"][np.random.default_rng(777).integers(0, len(g["edge_attr"]), len(ea))].copy()
        rows[:, :2] = ea[:, :2]
        ea = rows
    return {"num_nodes": int(w["num_nodes"]), "edge_index": w["edge_index"], "edge_attr": ea}


def _fit_exponent(E, reps):
    """Round 3 verification (N4): least-squares k for t = a + b E^k over ALL
    repetitions (15 points), grid over k in [0.1, 4]: less noisy than the
    3-median solution. reps: {size index: [readings]}."""
    x = np.concatenate([np.full(len(v), float(E[i])) for i, v in reps.items()])
    y = np.concatenate([np.asarray(v, float) for v in reps.values()])
    best, best_k = np.inf, float("nan")
    for k in np.linspace(0.1, 4.0, 391):
        A = np.column_stack([np.ones_like(x), (x / x.max()) ** k])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        if coef[1] <= 0:
            continue
        sse = float(np.sum((A @ coef - y) ** 2))
        if sse < best:
            best, best_k = sse, float(k)
    return best_k


def _solve_exponent(E, t):
    """k with t_i = a + b E_i^k through three points (true edge counts, so
    graphs need not be exactly 1:2:4; constant overhead a cancels). Falls
    back to the log-log slope of t against E when no k in [0.1, 4] fits."""
    E = np.asarray(E, float); t = np.asarray(t, float)
    r = (t[2] - t[1]) / (t[1] - t[0]) if t[1] > t[0] and t[2] > t[1] else None

    def f(k):
        return (E[2] ** k - E[1] ** k) / (E[1] ** k - E[0] ** k)
    if r is not None and f(0.1) <= r <= f(4.0):
        lo, hi = 0.1, 4.0                     # f is increasing in k
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) < r else (lo, mid)
        return 0.5 * (lo + hi)
    return float(np.polyfit(np.log(E), np.log(np.maximum(t, 1e-6)), 1)[0])


SCAL_REPS = 5                  # round 3 (C3-6): median of 5 (3 was too noisy)
BASE_MB = 120.0          # measured: trivial oracle importing torch+numpy peaks at 123 MB (cgroup)


def _scalability(src, model_arr, locked_dir, ds, split, g, clean_roc, rng, salt=0):
    """Marginal runtime and memory growth over 1x/2x/4x graphs of the SAME
    split (dev or holdout). Memory is the sandbox cgroup's TOTAL peak over the
    whole process life (load, warm-up, query): nothing is subtracted, so
    allocating early cannot hide memory (round 2, A3). Time is the CPU time
    of the query (cgroup, all threads), not wall clock, on dedicated cores,
    median of SCAL_REPS fresh processes (round 2, C1)."""
    sizes = {"1x": unlabelled(g),
             "2x": vs.jitter(load_graph(os.path.join(locked_dir, f"{ds}_{split}_scale2x.npz")), salt),
             "4x": vs.jitter(load_graph(os.path.join(locked_dir, f"{ds}_{split}_scale4x.npz")), salt)}
    E = [sizes[k]["edge_index"].shape[1] for k in ("1x", "2x", "4x")]
    warm = _warm_graph(g)
    times = {k: [] for k in sizes}
    mem = {k: [] for k in sizes}
    p4 = None
    try:
        for rep in range(SCAL_REPS):
            for k, gg in sizes.items():
                with Fresh(src, model_arr, rng) as f:
                    f.predict(warm)                           # warm-up on an unrelated graph
                    c0 = f.sb.cpu_seconds()
                    p = f.predict(unlabelled(gg))
                    times[k].append(f.sb.cpu_seconds() - c0)
                    mem[k].append(f.sb.peak_rss_mb())          # total peak, never reset
                    if k == "4x" and rep == 0:
                        p4 = p
    except SandboxError as e:
        return {"scal_score": 0.0, "scal_error": str(e)[:200]}
    t = [float(np.median(times[k])) for k in ("1x", "2x", "4x")]
    m = [float(np.median(mem[k])) for k in ("1x", "2x", "4x")]
    if not all(np.isfinite(t + m)):
        return {"scal_score": 0.0, "scal_error": "non-finite timing or memory reading"}
    # a time that does not grow with the graph is not credible (round 2,
    # V-2: padding small graphs made the exponent <= 0): score its part 0
    monotone = t[0] < t[1] < t[2]
    k_time = _fit_exponent(E, {i: times[k] for i, k in enumerate(("1x", "2x", "4x"))}) \
        if monotone else float("nan")
    # round 3 (D3-7): MARGINAL memory growth, like time: a constant block
    # allocated at load cancels out. Non-increasing readings (tiny models,
    # noise) give the neutral half of this part
    mem_monotone = m[0] < m[1] < m[2]
    k_mem = _fit_exponent(E, {i: mem[k] for i, k in enumerate(("1x", "2x", "4x"))}) \
        if mem_monotone else float("nan")
    bpe = max(m[2] - BASE_MB, 0.0) * 2**20 / E[2]               # bytes per edge at 4x
    g4 = sizes["4x"]
    auc4 = pr_auc(g4["y"][g4["mask_test"]], p4[g4["mask_test"]])
    eps = E[2] / max(t[2], 1e-3)                            # edges per CPU second
    # round 3 (C3-6): the 3-point exponent is noisy (true k=1 measured
    # 0.56-1.47 at 5% timing noise): credit falls off gently, 1 at k <= 1,
    # 0 at k >= 2, instead of 1 at k <= 1 and 0 at k >= 1.5
    score = (0.45 * (np.clip(2.0 - k_time, 0, 1) if monotone else 0.0)
             # flat readings: neutral only for a small model; a flat reading
             # well above the base is a constant block hiding growth (N6)
             + 0.125 * (np.clip(2.0 - k_mem, 0, 1) if mem_monotone
                        else (0.5 if m[2] < BASE_MB + 100.0 else 0.0))
             + 0.125 * np.clip((5.0 - np.log10(max(bpe, 1.0))) / 2.0, 0, 1)
             + 0.30 * np.clip((np.log10(eps) - 4) / 3, 0, 1))
    # must stay accurate at scale; compared by ROC-AUC, which does not depend
    # on prevalence (the 4x graphs have a lower illicit rate; round 2, C-L1)
    roc4 = roc_auc(g4["y"][g4["mask_test"]], p4[g4["mask_test"]])
    if roc4 < clean_roc - 0.10:
        score = 0.0
    return {"scal_time_exponent": k_time, "scal_time_monotone": int(monotone), "scal_mem_exponent": k_mem,
            "scal_mem_monotone": int(mem_monotone),
            "scal_bytes_per_edge_4x": float(bpe), "scal_edges": E,
            "scal_edges_per_s": float(eps), "scal_mem_mb_4x": m[2],
            "scal_pr_auc_4x": auc4, "scal_roc_auc_1x": clean_roc, "scal_roc_auc_4x": roc4,
            "scal_cpu_s": t,
            "scal_score": float(score)}
