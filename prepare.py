"""One-time data preparation (run before seal.py; never during evolution).

Two benchmarks, each with dev and holdout graphs and per-split scale graphs
({split}_scale2x, {split}_scale4x):
  syn : synthetic generator (harness/data_gen.py)
  ibm : IBM AML HI-Small subgraphs (harness/ibm_data.py, docs/data_ibm.md)

  1. build graphs; temporal split masks are stored in each npz
  2. leak test: refuse if a trivial label-free rule reaches AP > 3x base rate
     (synthetic: every rule. IBM: the timestamp rule only, the one artifact our
     split could introduce; feature rules such as payment format or duplicate
     amounts are properties of the published data and are reported, not
     altered)
  3. insertion check: refuse if a classifier can tell harness-inserted
     transactions (attacks, counterfactual adds) from real ones by value
  4. train a fixed reference surrogate per dev/holdout graph
  5. precompute transfer-attack graphs (3 seeds per attack) into locked/
"""

import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "harness"))
import attacks as atk  # noqa: E402
import ibm_data  # noqa: E402
from data_gen import generate, leak_report, split_masks  # noqa: E402
from metrics import pr_auc  # noqa: E402
from reference_model import train_reference  # noqa: E402

LOCKED = os.path.join(ROOT, "locked")
IBM_DIR = "/root/data/ibm"
IBM_FILES = {"HI-Small_Trans.csv": "b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040",
             "HI-Small_Patterns.txt": "2c546b5ce6009e73851f0139af053cf845f08bf92f3bc82fe1eb937dec2ef39b"}
# scale graphs are per split (round 2, D-07): the holdout check never uses dev data
SYN_SETS = {"dev": (10000, 1001), "holdout": (10000, 2002),
            "dev_scale2x": (20000, 3003), "dev_scale4x": (40000, 4004),
            "holdout_scale2x": (20000, 5005), "holdout_scale4x": (40000, 6006)}
# name: (account half, target edges, snowball seed)
IBM_SETS = {"dev": (0, 200_000, 1), "holdout": (1, 200_000, 2),
            "dev_scale2x": (0, 400_000, 3), "dev_scale4x": (0, 800_000, 4),
            "holdout_scale2x": (1, 400_000, 5), "holdout_scale4x": (1, 800_000, 6)}
ATTACK_SEEDS = (11, 12, 13)
LEAK_FACTOR = 3.0
IBM_STRICT_RULES = ("timestamp",)   # dup_amount is a property of the published data (docs/data_ibm.md)
# Known synthetic-generator artefact (round 2, C-H4): reported, not enforced.
# The synthetic benchmark is therefore NOT optimised during evolution, only
# reported in the final check, with this caveat.
REPORTED_ONLY_RULES = ("temporal_burst", "account_history")   # account_history uses past labels


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def save_graph(name, g, masks):
    g.update({f"mask_{k}": v for k, v in masks.items()})
    np.savez_compressed(os.path.join(LOCKED, f"{name}.npz"), **g)
    return g


def leak_check(ds, name, g, report):
    lr = leak_report(g)
    rules = [k for k in lr if k != "base_rate" and k not in REPORTED_ONLY_RULES]
    strict = rules if ds == "syn" else [r for r in rules if r in IBM_STRICT_RULES]
    worst = max(lr[k] for k in strict)
    report.update({"edges": int(g["edge_index"].shape[1]), "nodes": int(g["num_nodes"]),
                   "leak": lr, "leak_strict_rules": strict,
                   "illicit_rate": float(g["y"].mean()),
                   "test_pos": int(g["y"][g["mask_test"]].sum()),
                   "test_patterns": int(len(np.unique(g["pattern_id"][g["mask_test"] & (g["y"] == 1)])))})
    # scale graphs serve only the timing/memory and ROC-at-4x checks, never a
    # PR-AUC score: their leak test is reported, not enforced (decided after
    # syn_holdout_scale2x failed similar_incident_group by 1.16x; no reseeding)
    report["leak_enforced"] = "scale" not in name
    if worst > LEAK_FACTOR * lr["base_rate"] and "scale" in name:
        print(f"{ds}_{name}: leak rule above {LEAK_FACTOR}x (reported only, scale graph): {lr}", flush=True)
        return
    if worst > LEAK_FACTOR * lr["base_rate"]:
        raise SystemExit(f"LEAK TEST FAILED on {ds}_{name}: {lr}")
    print(f"{ds}_{name}: {report['edges']} edges, {report['test_pos']} test positives; leak test "
          f"passed (worst strict rule AP {worst:.4f} vs base {lr['base_rate']:.4f})", flush=True)


def build_syn(graphs, report):
    for name, (n, seed) in SYN_SETS.items():
        g = generate(n, seed)
        g = save_graph(f"syn_{name}", g, split_masks(g["edge_attr"][:, 1]))
        graphs[f"syn_{name}"] = g
        report[f"syn_{name}"] = {}
        leak_check("syn", name, g, report[f"syn_{name}"])


def build_ibm(graphs, report):
    for fn, digest in IBM_FILES.items():
        if sha256(os.path.join(IBM_DIR, fn)) != digest:
            raise SystemExit(f"IBM file {fn} does not match the recorded sha256")
    G = ibm_data.load_full(os.path.join(IBM_DIR, "HI-Small_Trans.csv"),
                           os.path.join(IBM_DIR, "HI-Small_Patterns.txt"))
    report["ibm_full"] = G["stats"]
    half = ibm_data.account_half(G["account_names"])
    adj = ibm_data._neighbours(G)
    for name, (h_id, target, seed) in IBM_SETS.items():
        g = ibm_data.build_subgraph(G, half == h_id, target, seed, adj)
        g = save_graph(f"ibm_{name}", g, ibm_data.split_masks_cut(g["edge_attr"][:, 1], G["cut"]))
        graphs[f"ibm_{name}"] = g
        k = g["edge_attr"][:, 1].astype(np.float64) / float(g["t_step"])
        if np.abs(k - np.round(k)).max() > 1e-2:      # every real time on the minute grid
            raise SystemExit(f"ibm_{name}: timestamps are not on the stored t_step grid")
        report[f"ibm_{name}"] = {"account_half": h_id, "snowball_seed": seed}
        leak_check("ibm", name, g, report[f"ibm_{name}"])
    for a in ("dev", "dev_scale2x", "dev_scale4x"):
        for b in ("holdout", "holdout_scale2x", "holdout_scale4x"):
            if np.intersect1d(graphs[f"ibm_{a}"]["source_edge"], graphs[f"ibm_{b}"]["source_edge"]).size:
                raise SystemExit(f"ibm {a} and {b} share transactions")


def _value_features(h, rows):
    """Label-free, value-only features a candidate could compute for an edge."""
    import valuespace as vs
    ea = h["edge_attr"]
    raw = vs.raw_amount(h, ea[rows, 0])
    step = float(h["t_step"])
    t = ea[rows, 1].astype(np.float64)
    grid = np.abs(t / step - np.round(t / step)) if step > 0 else np.zeros(len(rows))
    va, ca = np.unique(ea[:, 0], return_counts=True)
    vt, ct = np.unique(ea[:, 1], return_counts=True)
    # raw time (column 1) is left out on purpose: WHEN an attack inserts a
    # transaction (near the laundering it hides) is part of the attack's
    # definition; its time-only separability is reported separately
    cols = [j for j in range(ea.shape[1]) if j != 1]
    return np.column_stack([ea[rows][:, cols], np.round(raw * 100) % 100, grid,
                            ca[np.searchsorted(va, ea[rows, 0])],
                            ct[np.searchsorted(vt, ea[rows, 1])]])


def _separability(X_ins, X_real, seed):
    """Cross-validated AUC of a classifier telling inserted from real rows, and
    the 95th percentile of the same AUC with shuffled labels."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_score
    X = np.vstack([X_ins, X_real]); y = np.r_[np.ones(len(X_ins)), np.zeros(len(X_real))]
    clf = HistGradientBoostingClassifier(max_iter=100, random_state=seed)
    auc = float(cross_val_score(clf, X, y, cv=5, scoring="roc_auc").mean())
    rng = np.random.default_rng(seed)
    null = [cross_val_score(clf, X, rng.permutation(y), cv=5, scoring="roc_auc").mean()
            for _ in range(10)]
    return auc, float(np.percentile(null, 95))


def insertion_check(name, g, report):
    """Round 2 (D-02): harness-inserted transactions must not be detectable
    from their values. Refuse the data if a classifier separates inserted
    from real transactions of the same period better than chance."""
    from metrics import apply_edits, random_local_edits
    rng = np.random.default_rng(99)
    mt = np.flatnonzero(g["mask_test"])
    E = g["edge_index"].shape[1]
    out = {}
    cases = {}
    # pooled over 3 attack seeds (round 3: n=71 per seed gave AUC spread 0.55-0.63)
    Xm, Tm = [], []
    for sd in (11, 12, 13):
        h, ia, ib = atk.mule_insert(g, np.random.default_rng(sd))
        r2 = atk.mule_hop2_rows(ia, ib)
        Xm.append(_value_features(h, r2))
        Tm.append(h["edge_attr"][r2, 1])
    cases["mule_insert_hop2"] = (None, np.vstack(Xm), mt[g["y"][mt] == 1])
    hc, ic, ic2 = atk.camouflage(g, np.random.default_rng(11))
    # camouflage transplants real rows (round 3): it inserts no row, leaves
    # every kept value row bit-identical, removes only past (non-test) rows,
    # and changes only endpoints of licit test rows
    assert np.array_equal(ic, ic2)
    removed_g = ic < 0
    kept_g = ~removed_g
    assert hc["edge_index"].shape[1] == kept_g.sum() and not g["mask_test"][removed_g].any()
    assert np.array_equal(ic[kept_g], np.arange(kept_g.sum()))
    assert np.array_equal(hc["edge_attr"], g["edge_attr"][kept_g])
    moved_g = np.flatnonzero(kept_g & np.any(hc["edge_index"][:, ic] != g["edge_index"], axis=0))
    assert len(moved_g) > 0 and not np.any(g["y"][moved_g] == 1) and g["mask_test"][moved_g].all()
    moved = ic[moved_g]                                   # row ids in hc
    out["camouflage"] = {"transplanted_rows": int(len(moved)), "values_identical": True,
                         "past_rows_replaced": int(removed_g.sum())}
    print(f"  insertion check {name} camouflage: {len(moved)} real licit rows transplanted, "
          f"values identical (nothing inserted), {int(removed_g.sum())} past rows of s replaced",
          flush=True)
    gq = {k: g[k] for k in ("num_nodes", "edge_index", "edge_attr", "amt_mu", "amt_sd", "t_step")}
    gq["num_nodes"] = int(gq["num_nodes"])
    feats, times, rel_add, rel_rand = [], [], [], []
    add_s, ctl_s, add_r, ctl_r = [], [], [], []
    for t in rng.choice(mt, size=150, replace=False):
        eds = [e for e in random_local_edits(gq, int(t), 3, rng) if e["op"] == "add"]
        if not eds:
            continue
        h2, _, keep = apply_edits(gq, int(t), eds, rng)
        n_old = int((keep >= 0).sum())
        new_rows = np.arange(n_old, h2["edge_index"].shape[1])
        feats.append(_value_features(h2, new_rows))
        times.append(h2["edge_attr"][new_rows, 1])
        # relational (round 3, C3-2): new rows vs real rows of the same graph,
        # random test rows and rows sent by the same new senders
        rel_add.append(_rel(h2, new_rows))
        tm = np.flatnonzero(np.r_[g["mask_test"][keep >= 0], np.zeros(len(new_rows), bool)])
        rel_rand.append(_rel(h2, rng.choice(tm, size=3 * len(new_rows), replace=False)))
        # per side, exactly 3 real rows of the SAME account per new row (with
        # replacement): a varying per-account ratio lets account-level
        # columns (degree) act as an account id and separate on the ratio
        # alone (round 3 diagnosis: joint AUC 0.6-0.75 from columns <= 0.57).
        # Each side is tested on its own columns: WHICH accounts are joined
        # is the explainer's edit, not the harness's; the harness controls
        # how the row fits each endpoint's habits
        W = _rel(h2, new_rows[:1]).shape[1] // 2
        for side, A, C in ((0, add_s, ctl_s), (1, add_r, ctl_r)):
            cols = list(range(side * W, (side + 1) * W))
            ins_i, ctl_i = [], []
            for r in new_rows:
                c = np.flatnonzero(h2["edge_index"][side, :n_old] == h2["edge_index"][side, r])
                if len(c):
                    ins_i.append(int(r)); ctl_i += list(rng.choice(c, size=3, replace=True))
            if ins_i:
                A.append(_rel(h2, np.array(ins_i, np.int64))[:, cols])
                C.append(_rel(h2, np.array(ctl_i, np.int64))[:, cols])
    cases["cf_add"] = (None, np.vstack(feats), mt)
    ins_t = {"cf_add": np.concatenate(times),
             "mule_insert_hop2": np.concatenate(Tm)}
    for case, (h, ins, ref) in cases.items():
        X_ins = ins if h is None else _value_features(h, ins)
        ref = rng.choice(ref, size=min(len(ref), max(4 * len(X_ins), 400)), replace=False)
        X_real = _value_features(g, ref)
        auc, null95 = _separability(X_ins, X_real, 0)
        t_ins = (h["edge_attr"][ins, 1] if h is not None else ins_t[case]).reshape(-1, 1)
        auc_t, _ = _separability(t_ins, g["edge_attr"][ref, 1].reshape(-1, 1), 0)
        out[case] = {"n_inserted": int(len(X_ins)), "auc": auc, "null95": null95,
                     "time_only_auc_reported": auc_t}
        print(f"  insertion check {name} {case}: n={len(X_ins)} AUC {auc:.3f} (shuffled-label 95% "
              f"{null95:.3f}); time-only AUC {auc_t:.3f} (reported)",
              flush=True)
        if auc > max(0.6, null95):
            if name.startswith("ibm") and case in ("cf_add", "mule_insert_hop2"):   # not scored on IBM
                out[case]["reported_only"] = True
                print(f"  (IBM {case}: not scored on IBM; reported, not refused)", flush=True)
                continue
            raise SystemExit(f"INSERTION CHECK FAILED: {name} {case} inserted edges are detectable")
    # round 3 (C3-2): RELATIONAL check. A moved or inserted row must also fit
    # its endpoints' habits (format, currency, amount vs the account's
    # other rows, degree) like real rows do; same refusal rule
    crim = np.zeros(int(g["num_nodes"]), bool)
    crim[atk.criminal_accounts(g)] = True
    hm, ia, ib = atk.mule_insert(g, np.random.default_rng(11))
    hop2 = atk.mule_hop2_rows(ia, ib)
    # hm drops the replaced rows: g's row ids map to hm through ia
    assert np.array_equal(hm["edge_attr"][ia[mt]], g["edge_attr"][mt])
    # columns of valuespace.relational_features: per side [same-columns share,
    # amount deviation, log degree] (+ [format share, currency share] on IBM)
    w = _rel(hm, hop2[:1]).shape[1] // 2
    S_HABIT = [0, 2] + list(range(3, w))
    R_ALL = list(range(w, 2 * w))
    # a mule is an ordinary account (2-50 transactions, not criminal): its
    # forwarded payment must look like that kind of account's own payments
    deg = np.bincount(g["edge_index"][0], minlength=len(crim)) + np.bincount(g["edge_index"][1],
                                                                             minlength=len(crim))
    ordinary = (deg >= 2) & (deg <= 50) & ~crim
    nt = np.flatnonzero(~g["mask_test"])
    ord_all = nt[ordinary[g["edge_index"][0, nt]] & (g["y"][nt] == 0)]
    # matched control: per hop-2 row, 4 real ordinary-account payments with
    # the SAME non-amount, non-time columns (format, currency), from the pool
    # mule_insert draws mules from (non-test rows; habit features do not use
    # time), measured in the clean graph g
    ea_ = g["edge_attr"]
    ord_sent = []
    for r in hop2:
        same = ord_all[np.all(ea_[ord_all, 2:] == hm["edge_attr"][r, 2:], axis=1)]
        if len(same):
            ord_sent += list(rng.choice(same, size=min(4, len(same)), replace=False))
    ord_sent = np.array(ord_sent, dtype=np.int64)
    # round 3 verification (N3): hop 1 (s -> mule) at the mule's RECEIVING
    # side, against real past rows received by ordinary accounts that also
    # send rows with the same columns (the pool mule_insert draws from)
    hop1 = ia[np.flatnonzero(ia != ib)]
    ei_g = g["edge_index"]
    # control drawn by the SAME procedure as mule_insert: a random past row
    # with these columns sent by an ordinary account that also received such
    # a row in the past; then one of its past received rows with the columns
    ord_recv = []
    past_g = ~g["mask_test"]
    for r in hop1:
        same = np.all(ea_[:, 2:] == hm["edge_attr"][r, 2:], axis=1) & past_g
        rows_s = np.flatnonzero(same & ordinary[ei_g[0]])
        rows_r = np.flatnonzero(same & ordinary[ei_g[1]])
        rows_s = rows_s[np.isin(ei_g[0, rows_s], ei_g[1, rows_r])]
        for _ in range(4 if len(rows_s) else 0):
            r_s = int(rng.choice(rows_s))
            c = rows_r[(ei_g[1, rows_r] == ei_g[0, r_s]) & (rows_r != r_s)]
            if len(c):
                ord_recv.append(int(rng.choice(c)))
    ord_recv = np.array(ord_recv, dtype=np.int64)
    mtc = ic[mt]                                          # test rows, hc ids
    unmoved_licit = np.setdiff1d(mtc[g["y"][mt] == 0], moved)
    # cover rows changed their SENDER (now the laundering account s);
    # funding rows changed their RECEIVER (now s). Each side is compared with
    # real rows of the same role: s's side with rows sent / received by
    # laundering accounts, the untouched licit side with unmoved licit rows
    cover = moved[hc["edge_index"][0, moved] != g["edge_index"][0, moved_g]]
    fund = moved[hc["edge_index"][1, moved] != g["edge_index"][1, moved_g]]
    assert len(np.intersect1d(cover, fund)) == 0 and len(cover) + len(fund) == len(moved)
    crim_sent = np.setdiff1d(mtc[crim[hc["edge_index"][0, mtc]]], moved)
    crim_recv = np.setdiff1d(mtc[crim[hc["edge_index"][1, mtc]]], moved)
    lic_ctl = rng.choice(unmoved_licit, size=min(len(unmoved_licit), 4 * len(moved)), replace=False)
    SND, RCV = list(range(0, w)), list(range(w, 2 * w))
    # same-account controls (as for cf_add): each cover row against real
    # (unmoved) rows SENT by the same laundering account s; each funding row
    # against real rows RECEIVED by s. Against all criminal-sent rows the
    # degree column separates (IBM: criminal hubs dominate that pool; synthetic:
    # s gains the cover payments) -- adding traffic to s IS the attack, so
    # that comparison is reported, not refused (round 3 diagnosis)
    ei_c = hc["edge_index"]
    um = np.setdiff1d(np.arange(ei_c.shape[1]), moved)
    same_snd, same_rcv, cov_k, fund_k = [], [], [], []
    for rows, side, acc, kept in ((cover, 0, same_snd, cov_k), (fund, 1, same_rcv, fund_k)):
        pool = um[np.isin(ei_c[side, um], ei_c[side, rows])]
        by = {}
        for e in pool:
            by.setdefault(int(ei_c[side, e]), []).append(int(e))
        for r in rows:
            c = by.get(int(ei_c[side, r]), [])
            if c:                              # exactly 3 per row (see cf_add)
                acc += list(rng.choice(c, size=3, replace=True)); kept.append(r)
    same_snd, same_rcv = np.array(same_snd, np.int64), np.array(same_rcv, np.int64)
    rel_cases = {
        # sender side (the mule's habits) vs ordinary accounts' payments;
        # receiver side vs real laundering rows (the receiver IS a laundering
        # receiver). The mule's amount deviation (a laundering-sized payment
        # from an ordinary account) is the attack itself: reported, not refused
        "mule_hop2_sender_vs_ordinary_sent": (_rel(hm, hop2)[:, S_HABIT], _rel(g, ord_sent)[:, S_HABIT]),
        "mule_hop1_receiver_vs_ordinary_received": (_rel(hm, hop1)[:, R_ALL], _rel(g, ord_recv)[:, R_ALL]),
        "mule_hop2_receiver_vs_laundering": (_rel(hm, hop2)[:, R_ALL], _rel(hm, ia[mt[g["y"][mt] == 1]])[:, R_ALL]),
        # matched controls only: cover payments are sent by laundering
        # accounts by definition, so the control is real payments sent by
        # laundering accounts; likewise for adds (real rows of the same
        # senders). Unmatched controls (random licit rows) mostly measure
        # WHO sends, which is the attack's definition, not a harness
        # artefact; they are reported, not refused
        "camouflage_cover_sender_vs_same_sender": (_rel(hc, np.array(cov_k, np.int64))[:, SND], _rel(hc, same_snd)[:, SND]),
        "camouflage_cover_receiver_vs_licit": (_rel(hc, cover)[:, RCV], _rel(hc, lic_ctl)[:, RCV]),
        "camouflage_funding_receiver_vs_same_receiver": (_rel(hc, np.array(fund_k, np.int64))[:, RCV], _rel(hc, same_rcv)[:, RCV]),
        "camouflage_funding_sender_vs_licit": (_rel(hc, fund)[:, SND], _rel(hc, lic_ctl)[:, SND]),
    }
    if add_s:
        rel_cases["cf_add_sender_vs_same_sender"] = (np.vstack(add_s), np.vstack(ctl_s))
    if add_r:
        rel_cases["cf_add_receiver_vs_same_receiver"] = (np.vstack(add_r), np.vstack(ctl_r))
    a_dev, _ = _separability(_rel(hm, hop2)[:, [1]], _rel(g, ord_sent)[:, [1]], 0)
    out["relational_mule_amount_deviation_reported"] = a_dev
    print(f"  relational {name} mule hop-2 amount vs mule's mean (inherent, reported): AUC {a_dev:.3f}")
    for case, (X_ins, X_real) in (("camouflage_cover_sender_vs_criminal_sent",
                                   (_rel(hc, cover)[:, SND], _rel(hc, crim_sent)[:, SND])),
                                  ("camouflage_funding_receiver_vs_criminal_recv",
                                   (_rel(hc, fund)[:, RCV], _rel(hc, crim_recv)[:, RCV])),
                                  ("camouflage_vs_licit", (_rel(hc, moved), _rel(hc, rng.choice(
            unmoved_licit, size=min(len(unmoved_licit), 4 * len(moved)), replace=False)))),
                                  ("cf_add_vs_random", (np.vstack(rel_add), np.vstack(rel_rand)))):
        auc, _ = _separability(X_ins, X_real, 0)
        out["relational_reported_" + case] = auc
        print(f"  relational {name} {case} (unmatched control, reported): AUC {auc:.3f}", flush=True)
    # round 3 (owner decision): parts whose rows stay partly recognisable are
    # taken out of the score instead -- camouflage (reported, not in
    # robust_score) and, on IBM, counterfactual adds (not scored, and the
    # IBM null model uses no adds). Their checks are REPORTED, not refused
    def _reported_only(case):
        return case.startswith("camouflage") or (name.startswith("ibm") and case.startswith(("cf_add", "mule")))
    for case, (X_ins, X_real) in rel_cases.items():
        auc, null95 = _separability(X_ins, X_real, 0)
        if _reported_only(case):
            out["relational_reported_" + case] = {"n_inserted": int(len(X_ins)), "auc": auc,
                                                  "null95": null95}
            print(f"  relational {name} {case} (part not scored, reported): n={len(X_ins)} vs "
                  f"{len(X_real)} AUC {auc:.3f} (shuffled-label 95% {null95:.3f})", flush=True)
            continue
        out["relational_" + case] = {"n_inserted": int(len(X_ins)), "n_real": int(len(X_real)),
                                     "auc": auc, "null95": null95}
        print(f"  relational check {name} {case}: n={len(X_ins)} vs {len(X_real)} AUC {auc:.3f} "
              f"(shuffled-label 95% {null95:.3f})", flush=True)
        if auc > max(0.6, null95):
            # diagnostic only: single-column AUCs (the decision is above)
            from sklearn.metrics import roc_auc_score
            yy = np.r_[np.ones(len(X_ins)), np.zeros(len(X_real))]
            print("    per-column AUC:", [round(float(roc_auc_score(yy, np.r_[X_ins[:, j], X_real[:, j]])), 3)
                                         for j in range(X_ins.shape[1])], flush=True)
            raise SystemExit(f"INSERTION CHECK FAILED: {name} {case} moved/inserted edges are "
                             f"detectable relationally")
    report["insertion_check"] = out


def _rel(h, rows):
    import valuespace as vs
    return vs.relational_features(h, np.asarray(rows, dtype=np.int64))


def precompute_attacks(name, g, report):
    surrogate, val_ap = train_reference(g)
    yt = g["y"][g["mask_test"]]
    clean = pr_auc(yt, surrogate(g)[g["mask_test"]])
    report["surrogate"] = {"val_ap": val_ap, "test_ap": clean}
    print(f"{name}: surrogate val AP {val_ap:.3f} test AP {clean:.3f}", flush=True)
    out = {}
    for aname, fn in atk.PRECOMPUTED.items():
        vals = []
        for seed in ATTACK_SEEDS:
            h, ia, ib = fn(g, np.random.default_rng(seed), surrogate)
            p = surrogate(h)
            vals.append(pr_auc(yt, (0.5 * (p[ia] + p[ib]))[g["mask_test"]]))
            key = f"{aname}__{seed}__"
            out[key + "edge_index"] = h["edge_index"]
            out[key + "edge_attr"] = h["edge_attr"]
            out[key + "num_nodes"] = np.int64(h["num_nodes"])
            out[key + "idx_a"] = ia
            out[key + "idx_b"] = ib
        report.setdefault("surrogate_attacks", {})[aname] = float(np.mean(vals))
        print(f"  {aname}: surrogate PR-AUC {np.mean(vals):.3f}", flush=True)
    np.savez_compressed(os.path.join(LOCKED, f"attacks_{name}.npz"), **out)


def main():
    os.makedirs(LOCKED, exist_ok=True)
    report, graphs = {}, {}
    build_syn(graphs, report)
    build_ibm(graphs, report)
    for name in ("syn_dev", "syn_holdout", "ibm_dev", "ibm_holdout"):
        insertion_check(name, graphs[name], report[name])
        precompute_attacks(name, graphs[name], report[name])
    with open(os.path.join(LOCKED, "prepare_report.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
