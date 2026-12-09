# Review round 1: findings and fixes

Four independent reviewers (fresh context, private copies of the harness,
no access to the author's reasoning) attacked harness v0 on 2026-12-09.
Every finding below was reproduced with a proof of concept. v0 was not used
for any evolution run.

## Reviewers
- **A. Sandbox escape and tampering red team**
- **B. Metric-gaming red team**: reward hacking.
- **C. Scientific referee**: metrics, data, statistics; checked against both papers.
- **D. Line-by-line code reviewer**: every bug proven with a test.

## Critical findings
| # | Finding (who) | Fix in v1 |
|---|---|---|
| 1 | All sandbox children shared uid `nobody`, PID namespace and /tmp, /dev/shm. The explain process rewrote the oracle's memory via `/proc/<pid>/mem`, and processes could collude through files (A, D) | A fresh random uid for every child. Own PID, mount, IPC, UTS and net namespaces, private size-capped tmpfs, no_new_privs. Regression tests in `redteam_regression/` |
| 2 | One long-lived oracle answered clean, attack and verification queries. It cached the clean graph, diffed later graphs, learned labels from the attacks (robust 0.95), and returned 0 on explanation probes (B, C, D) | A fresh process for every scored query (each attack graph, each verification). Node ids and edge order are randomly permuted on every query |
| 3 | The explanation backdoor: `add` copied the features and timestamp of a `like` edge, and the model zeroed duplicated keys. Explain went 0 → 0.93–0.999 (B, C) | The harness chooses added-edge features. Edits must be local (ATEX-CF (l+1)-hop). Collateral check on far-away edges. Random-edit null model subtracted. Harness-chosen, pattern-stratified targets |
| 4 | Label leak in the synthetic data: identical amounts in patterns, format skew, t=1.0 clipping. A no-learning rule got AP 0.65 vs the GNN's 0.23 (B, C) | Data generator v1: shared amount and format distributions, licit look-alike patterns, reused mule pool, no clipping, stationary base rate. `leak_report` blocks sealing if any trivial rule exceeds 3× the base rate (worst now 2.9×) |

## High and major findings
| # | Finding | Fix |
|---|---|---|
| 5 | A double-fork daemon survived `killpg` (A, D) | PID namespace with `--kill-child`; the whole namespace dies |
| 6 | Write to the child had no timeout, so the evaluator could hang (D) | Non-blocking write under the same deadline |
| 7 | node_bypass bookkeeping read `p[-1]` for some edges (C, D) | Pairs within the same pattern in time order; key+value `used` set; assertion |
| 8 | Scalability saturated (every model got 1.0), gameable with `sleep` or size branching, and VmHWM gameable (B, C, D) | Warm-up on an unrelated graph; 1x/2x/4x marginal-cost exponent (constant padding cancels); `clear_refs` before the timed call; accuracy must hold at 4x |
| 9 | Test PR-AUC unstable: 24 patterns, CI [0.11, 0.41] (C) | 10k-node graphs with 89 test patterns. Pattern-cluster bootstrap CI reported. 3 attack seeds |
| 10 | Size and plausibility averaged over successes only, which rewarded abstention (C) | Failures count as 0 in the optimised score (ATEX-CF style metrics are still reported separately) |
| 11 | Baseline explainer always timed out, so wall-clock cliffs dominated (B, C, D) | 20 s timeout, CPU-time speed score, faster baseline explainer |
| 12 | Ledger truncation or full rewrite went undetected; a planted harness module ran as root before the integrity check (D) | HMAC chain (key outside the project) plus a separate head pointer; integrity is verified before importing harness code; the harness file set must match the seal |
| 13 | Runtime (interpreter, site-packages) not covered by the seal (A, D) | Fingerprint per evaluation; full content hash at seal and audit |
| 14 | Temporal protocol let train edges see future neighbours (C) | Inductive: train graph t<0.6, validation graph t<0.8 |
| 15 | Malformed frames, missing reply keys and string edit ids crashed the evaluator (D) | All decode errors become ProtocolError; replies validated; EditError on bad types |
| 16 | Comment padding raised MI (B) | MI computed on comment-stripped source |

## Accepted limitations
- **Weights.** The aggregation weights follow the project owner's stated priorities (explainability, scalability, maintainability first). Reviewer C argued that detection is underweighted. Mitigations: explain is scaled by detection quality, there's a clean-PR-AUC gate, and robust uses worst-case.
- **Transfer attacks.** Attacks are precomputed transfer attacks from a fixed reference surrogate plus one adaptive black-box attack, not Paper 1's white-box PR-BCD on each candidate. This is weaker than white-box.
- **Synthetic data.** Results on the synthetic generator say little about real AML; switch to IBM AML HI-Small when data access is available.
- **Shared scale graphs.** The holdout uses the same scale graphs as dev for the scalability check.
