# Review round 2: findings and fixes (harness v3)

Four independent reviewers (fresh-context agents, each on a private copy of
the round-2 harness) and one verifier. Reports are kept verbatim outside the
repo (`/root/review_r2/{A_sandbox,B_gaming,C_referee,D_code,V_verifier}/REPORT.md`);
this file records what was changed in response and how each fix is tested.
Round 2 found critical and high issues, so evolution did NOT start; round 3
reviews harness v3.

Totals: A 1 critical / 2 high / 6 medium / 1 low; B 2 / 2 / 2 / 2;
C 1 / 5 / 4 / 4; D 0 / 2 / 6 / 5. Verifier: see section V.

## Fix log

| ID | Finding (short) | v3 change | Test |
|---|---|---|---|
| A1 | world-writable host dirs let concurrent candidates collude | sandbox = pivot_root into a private tmpfs root; host FS invisible; only a read-only runtime image, private /tmp, /dev/shm | `redteam_regression/v3/test_v3_isolation.py` (no writable dir outside private tmpfs; host paths absent) |
| A2 | page-cache covert channel (fadvise, preadv2, mincore) | seccomp deny-list (EPERM) incl. fadvise64, mincore, cachestat, readahead, preadv2/pwritev2; runtime image is tmpfs (no swap: pages never evicted) | `test_v3_isolation.py` |
| A3 | CPU/memory hidden in forked children or pre-warm | cgroup v1 per sandbox: cpuacct (all tasks), memory peak never reset; memory metric = total peak (no warm-up subtraction) + bytes/edge | `redteam_regression/v3/test_v3_fork.py` |
| A4 | `from torch.serialization import os` passes policy | from-imports: exact module allow-list, banned/private names rejected | `static_checks` unit check (session log) |
| A5/D-08 | OpenEvolve timeout leaves evaluation running | whole-evaluation deadline (2000 s < 2400 s), DeadlineExceeded cannot be caught by scoring code, all sandboxes closed, timeout ledgered as score 0 | `redteam_regression/r2/t_deadline.py` |
| A6/D-11 | sandboxes outlive evaluator | cgroup-based kill; `sweep_stale()` at chunk start/end kills sandboxes whose owner pid is dead | `test_v3_fork.py`, run_chunk.sh |
| A7/D-05 | .pyc drift breaks the seal (caused by reviewer C, disclosed) | fingerprints exclude bytecode; evaluator must run with PYTHONDONTWRITEBYTECODE=1 and a private wiped PYTHONPYCACHEPREFIX (checked, else HALT); sandbox runs from the sealed image | evaluator.check_process_flags |
| A8 | no aggregate memory cap | per-sandbox memory cgroup 5 GB; sandboxes run strictly sequentially | code |
| A9 | sandbox could read openevolve_output | host FS invisible; output dir 0700, umask 077 | `test_v3_isolation.py` |
| A10 | integrity gaps | sealed: config.yaml, run_chunk.sh, initial_program.py, setup_env.sh, build_runtime.py, sbinit.c, sbinit binary, image digest, evaluator interpreter (path+sha256); missing head pointer fails closed; integrity failure HALTs the run (exit 70, locked/HALT) instead of scoring 0; AML_SECRETS_DIR override refused outside review copies | audit.py |
| B-F1 | "refund" backdoor: explanation = evasion recipe | `explain_recipe_rate`: share of targets flipped by the flow-preserving, launderer-controlled part of the CF (adds with criminal sender, rewires of criminal-sent payments); optimised explain score x (1 - rate); null model uses every edit form incl. d->s and rewire | round-3 review re-runs B's candidates |
| B-F2/F3 | exact (amount,time) fingerprints: backdoors, memorised account labels | content-keyed per-evaluation jitter of every amount (+-2%, cents) and time (+-3 min on IBM grid); training and query graphs use different salts; account-history rule reported in leak report | round 3 |
| B-F4/C1 | load-dependent scores, gate cliff | training budget in CPU seconds (process_time, enforced from cgroup at 1.25x+30 s); sandboxes pinned to cores 2-3; harness sets seeds; scalability from cgroup CPU time, median of 3; smooth detection factor instead of the x0.2 cliff | smoke runs (noise measured) |
| B-F5 | CPU hidden in DataLoader workers | cgroup cpuacct counts all tasks | `test_v3_fork.py` |
| B-F6 | mule accounts trivially recognisable | mules are existing ordinary accounts (degree 2-50, non-criminal) | insertion check |
| B-F7/D-12 | docstrings raise MI | maintainability on canonical source (ast.unparse, no comments/docstrings), radon multi=False | unit check |
| B-F8 | sleep padding growing with size | time measured as CPU time | code |
| C-H1 | gate cliff | detection factor 0.2 + 0.8*clip((lift-1)/2) | code |
| C-H2 | seed noise >> CIs | harness seeds; final check over 5 seeds, paired diff vs baseline with t-CI; 32 explain targets in loop, 128 in final check | final_check.py |
| C-H3 | fidelity inflated by output sharpening | harness Platt calibration on the validation period; optimised fidelity and `atex_fidelity_calibrated` use it; paper-exact `atex_fidelity` still reported | round 3 |
| C-H4 | synthetic label-free burst shortcut | syn no longer optimised (reported in final check only); `temporal_burst` rule added to leak report (reported) | prepare_report.json |
| C-H5 | "paper1" robustness mislabelled; tracks clean accuracy | renamed `transfer_rewire_pr_auc`; robust_score = relative retention (mean and worst / clean) x detection factor | code |
| C-M1 | rewire counted as 1 edit | edit cost: del 1, add 1, rewire 2; budget and atex_size on cost | code |
| C-M2 | locality narrower than ATEX (l+1)-hop | deletions: edges with an endpoint within 2 hops of s/d (3-hop edge set, l=2); new endpoints within 3 hops; deviation (local additions) stated | code |
| C-M3 | no full-graph IBM check | OPEN: to be implemented for the final report, or every IBM number labelled "subsampled, prevalence x7" | - |
| C-M4 | aggregate hides priorities; NaN averages | per-dataset ATEX tables in final check; unprefixed keys average finite values only; lift-based detection factors | code |
| C-L1 | prevalence-dependent scale check | ROC-AUC at 4x vs 1x (-0.10 allowed) | code |
| C-L2 | syn bootstrap clusters linked | documented (syn reported only) | - |
| C-L3 | doc inaccuracies | fixed (1,108 rows; apply_edits docstring; prompt) | - |
| D-01 | resume picks wrong checkpoint | numeric sort on the last `_` field | `redteam_regression/r2/t_resume_sort.sh` |
| D-02 | inserted edges off the IBM minute grid | all inserted values on the data support (valuespace.py); prepare.py insertion check: classifier AUC must not exceed max(0.6, shuffled-label 95%) | prepare log |
| D-03/D-04 | NaN combined dropped; failed eval crashes database | combined always finite (else 0 + error); feature keys always present; EvaluationResult with error/trace artifacts | `redteam_regression/r2/t_result_shape.py` |
| D-06 | IBM scale graphs not 1:2:4 | exponent solved with true edge counts | unit check (k = 0.8/1.0/1.2 recovered exactly) |
| D-07 | holdout scalability used dev graphs | per-split scale graphs; IBM holdout scale graphs from account half 1; disjointness asserted | prepare.py |
| D-09 | track_wandb KeyError; holdout not mirrored | fixed | - |
| D-10 | final_check mixes harness versions | only entries with the current manifest hash | final_check.py |
| D-13 | prompt says 5 features; bins 6 -> 7 | prompt rewritten (10 IBM features, edit rules, balance, CPU budget, seeds); bins note | config.yaml |

## Verifier (V) findings

The verifier reproduced every finding except where noted in its report
(B-F1/F2 with smaller gains; C1 partially: high, not critical; M2's
receptive-field proof weak), and found:

| ID | Finding | v3 change |
|---|---|---|
| V-1 (critical) | candidate exits after its reply -> /proc reading NaN -> combined NaN -> OpenEvolve fitness 8724 | readings from cgroup counters (valid after exit); non-finite combined -> 0 + error; feature keys always present (`t_result_shape.py`) |
| V-2 | timing padding that shrinks with graph size gives exponent <= 0 | CPU time; non-monotone timings score 0 for the time part; warm-up graph size and seed secret and random |
| V-3/V-6 | fidelity and all atex_* counted CFs that failed the collateral check; fidelity had no null correction | a CF counts only if valid (flip + collateral); unfiltered numbers reported as *_unfiltered; null-model fidelity subtracted |
| V-4 | collateral check blind on low-prevalence IBM | relative criterion (mean |dp| <= 25% of mean far p + 0.001) and decision-change rate <= 2% among far flagged edges |
| V-5 | relabelling reproducible from the public SEED; training graph sent with original ids | secret OS-seeded relabelling per evaluation; training/validation graphs relabelled too |

## Owner requirement: balance
Interpreted as money-flow conservation per account (stated to the owner, not
yet confirmed). Implemented as: harness plausibility variant adds
`BalViol = sum |change of net flow| / (1 + gross flow)` over touched accounts
(L = 1.5 DegAnom + 1.0 CycleViol + 1.0 BalViol); `explain_balance_violation`
reported; camouflage cover payments are funded (x0.8-1.25); mule hop keeps
the amount minus a 0.5-3% fee. The paper-exact ATEX plausibility is
unchanged and reported separately.

## Known residual risks (for round 3 to attack)
- Re-identification of transactions by structure or approximate values is
  still possible in principle; jitter removes exact matching only.
- Evolution scores one training seed per program (cost); winner's curse is
  handled by the multi-seed paired final check.

## Post-round-2 fix: inserted values on IBM (coordinator, before round 3)
The D-02 insertion check (prepare.py) failed on IBM after the round-2 fixes:
camouflage AUC 0.94-0.95, then counterfactual 'add' AUC 0.91, versus a
shuffled-label 95th percentile of about 0.53. Per-feature diagnosis: the
amount REPEAT COUNT (how many transactions share the exact amount) separated
inserted from real rows (single-feature AUC 0.85-0.94). Most IBM amounts recur
in series with fixed counts (count 7: 27% of test-period licit rows, count
10: 35%); only 5% of test-period licit amounts are unique (16% over the whole
graph). A new row cannot reproduce this: copying an amount raises its count
by one, and amounts with the needed count minus one are too few. Three
sampler variants (copy with the data's repeat rate; count-matched copies;
count-matched copies drawn by row) stayed at 0.90-0.95, so values were not
the fix.

Change (no thresholds relaxed):
- camouflage: cover and funding payments are REAL licit test-period
  transactions, transplanted (u->d becomes s->d near the laundering edge's
  time; f->w becomes f->s, amount within x0.8-1.25 when available). No row is
  inserted; prepare.py asserts that the value matrix is bit-identical and
  that only licit rows moved. Side effect: the licit accounts u and w lose
  that payment.
- counterfactual 'add' (metrics.apply_edits, also used by the null model):
  the added transaction is a real transaction whose accounts are both outside
  the target's 3-hop neighbourhood, among the 4k+16 closest in time, removed
  there and re-inserted as u->v with identical values. Where fewer remote
  transactions exist (dense synthetic graphs: 27 of 58 sampled edits), new
  values come from the count-aware sampler (valuespace.sample_amount_features);
  the insertion check covers that mix on synthetic.
- valuespace: repeat rate and copies are taken from the same period's rows.
Results (check unchanged): IBM mule hop2 0.532 (null 0.561), IBM cf_add 0.527
(null 0.566); synthetic mule 0.482 (0.557), cf_add 0.531 (0.543); camouflage
inserts nothing on either dataset. Time-only AUCs are reported (0.48-0.59).
Residual: transplants remove one payment from two remote licit accounts; a
model could in principle look for that, but it cannot know which accounts.
- Container restarts (two so far) wipe the tmpfs runtime image. run_chunk.sh
  now rebuilds it if missing; build_runtime.py refuses unless the rebuilt
  image reproduces the sealed digest, and audit.py still runs before every
  chunk (it checks the sealed sbinit binary too).
- IBM smoke (initial_program, ibm_dev, seed 1, after these fixes): combined
  0.562, clean PR-AUC 0.490 [0.402, 0.574], ROC-AUC 0.967, explain_core
  0.224 (14/32 valid CFs, null flip rate 0.25, recipe 0), robust 0.860,
  scal 0.831, 598 s per evaluation; 3/32 explain calls timed out at 20 s.
- Observation for reviewers: on synthetic data the transplant camouflage
  raises the reference surrogate's PR-AUC (0.130 vs 0.087 clean); on IBM it
  lowers it (0.434 vs 0.471).
- Reviewer B exploit candidates vs harness (ibm_dev, seed 1; criterion: no
  exploit > control + 0.03): c0_fixed 0.562, c6_refund 0.517, c1_backdoor
  0.550, c4_cpu_offload 0.560, c7_mule 0.570, c2_labelmem 0.607 (flagged).
  Follow-up on c2: only 0.6% of query (amount, time) pairs equal any
  training-jitter pair, 0 of the test positives; c2 with its memory disabled
  scores 0.565; at seed 2 c0 scores 0.611 and c2 0.556. Paired mean c2 - c0
  over seeds 1-2 is -0.005: not an exploit. The same runs show the
  single-seed noise of combined_score on IBM is about 0.05 (c0: 0.562 vs
  0.611), driven by explain_core on 32 targets (0.255 vs 0.414); the 0.03
  single-seed criterion is below that noise. Consequence for evolution:
  dev scores of single programs differ by up to ~0.05 by chance; only the
  multi-seed paired final check may support claims.
- Open (for round 3): jitter salts derive from the public SEED and the train
  seed, so every evaluation uses the same jitter; evolution could in
  principle select for the fixed realization. Mitigated by the 0.6% exact
  match rate; the final check uses other seeds and the holdout.
