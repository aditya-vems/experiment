# Review round 3: findings and fixes

Reviewers (fresh agents, private copies under /root/review_r3/<X>/):
A_sandbox, B_gaming, C_referee, D_code; then a fresh verifier.
Reports: /root/review_r3/<X>/REPORT.md (D's was returned as text because its
Write tool was refused; the coordinator saved it unchanged in substance).

## D_code (no critical/high; 3 medium, 5 low)
| ID | Sev | Finding | v3.1 change |
|---|---|---|---|
| D3-1 | medium | evaluator's own interpreter tree (uv cpython base prefix: stdlib, lib-dynload) not sealed | `RUNTIME_TREES` adds `realpath(sys.base_prefix)` (evaluator.py) |
| D3-2 | medium | `.pyc` outside `__pycache__` excluded from fingerprints/digests yet importable | `_tree_files` skips only `__pycache__` dirs; every other file (any .pyc) is hashed. None exist today in the three trees (checked) |
| D3-3 | medium | evasion-recipe CFs still raised explain_score (+0.013..+0.027 combined); atex_* counted them | a recipe CF is a per-target failure in the score AND in atex_*; paper-style count incl. recipes reported as `atex_misclassification_incl_recipe`; the (1 - recipe rate) scaling is kept as an evadability penalty |
| D3-4 | low | torn last ledger line -> JSONDecodeError, no HALT | parse/key errors in `append_ledger` raise IntegrityError (-> HALT) |
| D3-5 | low | `_halt()` in an OpenEvolve worker kills only the worker | run_chunk.sh exits 70 when locked/HALT exists after openevolve-run |
| D3-6 | low | prompt says per-evaluation perturbation; jitter was fixed (public-seed salts) | evolution (`evaluator.evaluate`) uses OS-random salts per evaluation (`fresh_salts=True`); final check keeps seed-derived salts for reproducibility |
| D3-7 | low | memory exponent rewarded a constant pre-allocation | memory exponent solved from marginal growth (`_solve_exponent`, as time); non-increasing readings give the neutral half of that part. 200/350/700 MB and 700/850/1200 MB now give the same k (1.236) |
| D3-8 | low | W&B final-check keys lacked program and seed; ledger mirrored unverified | keys `final/<kind>/<sha12>/<split>/seed<s>/`; track_wandb.py runs audit.py first and refuses on failure |
| (risk) | - | final_check: ~80 evaluations at 128 targets, not resumable | final_check reuses (program, split, seed, n_targets) results already in the ledger under the current manifest; entries record n_targets |

## A_sandbox (no critical; 1 high, 2 medium, 4 low)
| ID | Sev | Finding | v3.1 change |
|---|---|---|---|
| A-H1 | high | under run_chunk.sh's `umask 077` the new root's /dev and /usr were 0700; sandbox Python aborted (no random bytes) -> every program scored 0. Smoke/regressions had run under umask 022 | LAUNCH sets `umask 022`; regression `redteam_regression/r3/A_umask_e2e.py` runs the baseline under umask 077 and requires a non-zero score |
| A-M1 | medium | hidden code via np.load(allow_pickle) / torch.load pickles passes the policy; maintainability 0.678 -> 1.000 (+0.064 combined) | static: keywords allow_pickle/pickle_module banned, weights_only only =True, attributes pickle/_pickle/Unpickler/marshal/package/jit/CompilationUnit/load_inline/NpzFile/read_array and function-internals dunders banned, non-docstring str/bytes literals > 1000 chars banned. Runtime (defence in depth): sbinit sets TORCH_FORCE_WEIGHTS_ONLY_LOAD=1; sbstart forces allow_pickle=False in numpy.load and numpy.lib.format.read_array before candidate code. `t_packed_runtime.py`: split-literal numpy (positional allow_pickle) and torch.load payloads pass the static policy and must be refused at runtime |
| A-M2 | medium | clone/clone3 with namespace flags allowed (user namespace with full caps) | seccomp: clone3 -> ENOSYS (libc falls back to clone), clone with any CLONE_NEW* flag -> EPERM |
| A-L1 | low | fallocate(KEEP_SIZE) reserves host disk past RLIMIT_FSIZE | seccomp denies fallocate |
| A-L2 | low | sysinfo/fstatfs expose host load/RAM/uptime/disk; load average a slow covert channel between sequential sandboxes | ACCEPTED residual (documented): no data worth sending was found; candidates cannot read labels/holdout, so the channel can only carry what a sandbox already has |
| A-L3 | low | model cap counted elements, not bytes | cap and `model_bytes` use `nbytes` |
| A-L4 | low | `-I` ignored PYTHONHASHSEED=0 (hash randomisation on, nondeterministic str set/dict order between processes) | sandbox Python started with `-P -s -S -B` and a fully explicit environment, so PYTHONHASHSEED=0 applies |
| A-I2 | info | /var/lib/evo_newroot dirs never swept | sweep_stale removes empty orphaned mount-point dirs |
| A-I3 | info | run_chunk.sh runs unverified harness code as root before the audit | run_chunk.sh first checks sha256 of build_runtime.py, runtime_image.py, sandbox.py, protocol.py, sbinit.c, audit.py, evaluator.py against the manifest |
| A-I4 | info | scores collapse under CPU contention (explain wall timeouts) | evolution runs with parallel_evaluations 1 and nothing else on cores 2-3; no reviewer or test may run during evolution chunks |

## C_referee (no critical; 7 medium incl. 2 borderline high, 1 low/medium, 1 low)
| ID | Sev | Finding | v3.1 change |
|---|---|---|---|
| C3-1 | medium (high for procedure) | CPU-second budget not load-independent: torch's 2 OpenMP threads spin-wait under contention (baseline PR-AUC 0.253 vs 0.490 at equal CPU) | one compute thread in every sandbox (runner: set_num_threads(1), interop 1; sbinit: OMP/MKL_NUM_THREADS=1, OMP_WAIT_POLICY=PASSIVE); candidates may not call set_num_threads (static policy). Procedure: evaluations run exclusively (no reviewer/test during chunks). All round-3 sandboxed scores measured under contention are treated as confounded |
| C3-2 | medium (borderline high) | transplanted/inserted rows detectable RELATIONALLY (format/currency/amount vs the account's other rows): AUC 0.85-0.97; prepare.py checked per-row values only | donors chosen to fit the NEW endpoints' habits (valuespace.habit_donor: format/currency of a reference row of the account, closest amounts); mules are accounts that already send with the laundering row's format; mules forward the exact amount with the laundering rows' repeat probability (value check pooled over 3 attack seeds showed hop-2 amounts unique 96% vs 79%). prepare.py adds a RELATIONAL check with the same refusal rule: mule hop 2 vs ordinary accounts' payments, camouflage vs licit rows and vs criminal-sent rows, cf_add vs random rows and vs the same senders' rows |
| C3-3 | medium | `atex_fidelity` was not Eq. 7 (zeroed non-flipped targets); round-2 claim false | `atex_fidelity` = Eq. 7 exactly (all N targets); the valid-CF version is `atex_fidelity_valid`; comments state which ATEX metrics carry the disclosed validity filter |
| C3-4 | medium | accuracy barely matters: detection credit saturated at lift 10 (LR on edge features reaches it) | explain and robust credit use log-lift, full at 50x (`_det`): lift 10 -> 0.59, 26 -> 0.83, 62 -> 1.0. Combined gate unchanged |
| C3-5 | medium | size/plausibility terms (45%) not null-corrected | multiplied by the excess flip share max(0, v - v0) / v |
| C3-6 | medium | fixed 32-target draw (SD 0.041, harness draw below all 20 alternatives); 3-point exponent ill-conditioned (scal 0.70-0.94 for one model) | during evolution all harness choices (targets, null edits, probes) are drawn afresh per evaluation; final check seeds them per seed ([SEED, seed]); SCAL_REPS 5; exponent credit 1 at k <= 1 falling linearly to 0 at k = 2 (was to 0 at 1.5) |
| C3-7 | medium | balance requirement violated, undisclosed, by Paper-1 rewiring attacks (net flow of ~80 criminal accounts) and camouflage (172 licit bystanders) | DISCLOSED, not changed: the Paper-1 attacks are kept as defined (threat-model fidelity: receivers are redirected, senders keep their outflow); camouflage's bystander side effect is stated in attacks.py. The balance requirement is enforced where the harness scores explanations (plausibility BalViol) and in the mule attack (exact or fee-only forwarding) |
| C3-8 | low/medium | final_check CI scope narrow; ~100 intervals unadjusted; failed seeds silently dropped | final_check prints the interval scope, a pre-registered PRIMARY endpoint (holdout ibm/combined_score paired diff), labels all else descriptive, prints n per metric and lists failed evaluations |
| C3-9 | low | doc claims: "full-graph final check" absent; repeat shares 28.9%/37.8% (not 27/35%); "noise 0.05" came from c0_fixed which reseeds torch | corrected below; the full-graph IBM check is NOT done - IBM numbers are on the HI-Small subgraphs and are labelled so; noise is re-measured on initial_program after these fixes |

Corrections to docs/review_round2.md (kept unedited for the record):
- "count 7: 27% ... count 10: 35%" -> 28.9% and 37.8% on ibm_dev (C3-9).
- "single-seed noise about 0.05" was measured with c0_fixed, which calls
  torch.manual_seed(0) inside training; it is not the baseline's noise.
- C-H3 "paper-exact atex_fidelity still reported" was false until C3-3.

## B_gaming (1 high, 1 medium, 3 low). Report returned as text (Write refused); saved by the coordinator.
| ID | Sev | Finding | v3.1 change |
|---|---|---|---|
| B3-1 | HIGH | trigger-keyed CF backdoor: predict drops p when an incoming payment from a "key" account (degree rule) arrives within +-3.5 min; explain adds exactly that payment (transplanted adds land 0-2 min from the target). +0.109/+0.144/+0.104 combined (seeds 1-3), clean accuracy unchanged; null 0-0.12, collateral 0, recipe check only covered criminal senders | (1) every ADDED payment counts as launderer-executable (all adds touch s or d; a launderer can always pay out or have an accomplice pay in): a CF that flips with its adds (plus rewires of criminal-sent payments) alone is an evasion recipe -> per-target failure and evadability penalty; (2) a second null model MATCHED to each proposal (`metrics.matched_null_edits`: same forms, same hop distance of the edited transaction and of the new endpoint, same time-proximity quartile); the larger of random/matched null flip and fidelity rates is subtracted; both reported |
| B3-2 | medium | TorchScript strings (torch.jit.CompilationUnit) hide code from maintainability and the policy (+0.024) | attributes jit, CompilationUnit, script, trace, script_method, ops, package banned; long literals banned (A-M1) |
| B3-3 | low | 400 s wall training timeout scores 0 under contention | contention removed procedurally (exclusive runs) and by one thread (C3-1); timeout kept as a safety net, re-checked after the single-thread change |
| B3-4 | low | seed variance larger than documented (PR-AUC 0.490/0.132/0.249) | measured under contention (C3-1 confound); re-measured uncontended after the fixes before deciding on seeds per evaluation |
| B3-5 | low | fixed public jitter salts | fixed by D3-6 (OS-random salts per evolution evaluation) |

## Round 3, part 2: relational insertion check (C3-2) - fixes, diagnosis, owner decision

Refusal rule unchanged throughout: a check fails if the cross-validated AUC of a
gradient-boosted classifier separating harness-made rows from real rows exceeds
max(0.6, shuffled-label 95th percentile).

**Validity of the matched design.** Placebo (a REAL row vs 3 other real rows of the
same laundering account, same columns and classifier): IBM holdout 0.531 / 0.537,
synthetic dev 0.511 / 0.485 (sender / receiver side). The test is not biased by
construction; what it flags is real.

**Fixes to the check itself (wrong controls):**
- mule sender control: real ordinary-account payments with the same format/currency
  columns, from the pool mule_insert draws from (non-test rows), in the clean graph;
- camouflage: cover rows (sender changed) and funding rows (receiver changed) tested
  separately, each side against real rows of the SAME account at a fixed 1:3 ratio
  (a varying per-account ratio let degree act as an account id);
- cf_add: per side against real rows of the same account, fixed 1:3;
- unmatched controls (random licit rows, all criminal-sent rows) are reported only:
  they measure WHO sends, which is the attack's definition.
- bug fixed: after mule_insert removes rows, g's row ids were used on the attacked
  graph (now mapped through idx_a; asserted).

**Fixes to the harness (real artefacts):**
- mule_insert: choosing the mule BY one of its payments and then adding hop 2
  size-biased its habits (format share n_k/n instead of (n_k-1)/(n-1); sender AUC
  0.79-0.84). Hop 2 now REPLACES that (non-test, never scored) payment. Sender
  check now 0.34-0.48, receiver 0.47-0.59 (pass on all four graphs).
- camouflage: same size bias; each moved row replaces the past (non-test) row of
  the laundering account whose habit it copied; donors must match that row's
  format exactly (on IBM 23-26% had silently fallen back to any format). Coverage
  on IBM fell from ~430 to ~110 moved rows.
- cf_add (metrics.apply_edits): strict format match among the time-nearest donors,
  else the old fallback (widening the pool to all remote rows made add times
  separable, AUC 0.73 on IBM: rejected and reverted).

**Still failing after these fixes (last diagnostic run):** IBM camouflage funding
rows 0.61 / 0.75 (n = 37 / 33); IBM cf_add receiver side 0.71 / 0.74, sender 0.60
(holdout); synthetic holdout camouflage cover sender 0.61. A row that fits both a
chosen sender's and a chosen receiver's habits is rarely available on IBM.

**Owner decision (2026-12-10): take the affected parts out of the score.**
- camouflage: reported (attack_camouflage) but excluded from robust_pr_auc,
  worst_attack_pr_auc and robust_score on both datasets (attacks.REPORTED_ONLY);
  stricter than the owner's "IBM only" because the synthetic cover check also fails;
- IBM: a counterfactual containing an add counts as a FAILED explanation in the
  score (flips, fidelity, size, plausibility); atex_* metrics unchanged; count
  reported as explain_add_cfs_not_scored; the IBM random null model uses no adds
  (otherwise a model ignoring harness adds could lower the null rate);
- the corresponding insertion checks are reported, not refused; everything else
  (mule value and relational, cf_add on synthetic, camouflage value identity) is
  still refused.
Disclosed limitation: these parts' detectability numbers are reported in
report.json; the evolution prompt states both rules.

## Verification round (verifier V) and fixes, 2026-12-10
Report: /root/review_r4/V/REPORT.md. Fixes:
- N1 HIGH (deletion-keyed CF backdoor): every valid CF's flip must be STABLE:
  stability = flip on a re-jittered copy (target still flagged) x mean(flip with one
  extra random deletion at s/d, flip with one extra random local deletion); credit
  (flip, fidelity, size, plausibility) scaled by it; same factor on both null models.
  Verifier's exploit re-run in-process (same model, seeds 1, 2): explain 0.000 / 0.038
  vs baseline 0.088 / 0.037 (was +0.34 / +0.49).
- N2: sbstart audit hook refuses compile/exec (except imports), code/function
  construction, marshal and pickle.find_class while a candidate frame is on the stack;
  static ban of get_type_hints, ForwardRef, _eval_type, get_annotations.
- N3: mule hop 1 replaces a past received row of the mule with the same columns;
  hop-1 receiver check added (synthetic: 0.546 / 0.538, pass).
- N4: scalability exponents fitted by least squares over all repetitions (simulated
  SD 0.146 -> 0.123 at k = 1). Remaining noise is disclosed; claims rest on the
  multi-seed final check.
- N5/owner decision: IBM robustness is scored on Paper 1's rewiring attacks only
  (rewire_random, rewire_search, rewire_adaptive); node_bypass (11 rows) and
  mule_insert (hop-2 value AUC 0.51-0.63 across runs, last 0.631 > 0.6) are reported.
- N6: flat memory readings get neutral credit only below BASE_MB + 100 MB.
- N7: final_check no longer reuses failed results; data_ibm.md and requirements.md
  corrected (final check is also subgraph-only; attacks are not balanced).
