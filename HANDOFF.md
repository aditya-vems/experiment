# Handoff: robust and explainable AML GNN search

You are taking over this project in a new Claude Code session. Read this
file, then `docs/review_round1.md`, before you change anything.

## Goal (from the project owner)
Find a graph neural network for anti-money-laundering (edge-level
illicit-transaction detection on directed transaction multigraphs) that is,
in priority order:
1. explainable
2. scalable
3. maintainable

and then accurate and fast. The search uses OpenEvolve, tracked in Weights &
Biases. Results must be honest: nothing evolved may touch the evaluator,
data or ledger, and every claim must be traceable to logged evidence.

Background papers:
- Heijmans et al., "Towards Adversarially Robust Multigraph Neural Networks
  for Financial Crime Analysis", LoG 2026 (arXiv 2610.31718). Code at
  github.com/denheijmans/robust_multignn.
- Zhang et al., "ATEX-CF: Attack-Informed Counterfactual Explanations for
  GNNs", ICLR 2026 (arXiv 2602.06240). Code at github.com/zhangyuo/ATEX_CF.

Their metrics are used here: PR-AUC; robustness under criminal-threat-model
rewiring; ATEX-CF misclassification rate, fidelity, size, plausibility and
time. The owner's professor asked specifically for the ATEX-CF metrics.

## Layout
| Path | What |
|---|---|
| `harness/` | Trusted scorer. `evaluate_core.py` is the pipeline. Also `sandbox.py`, `runner.py`, `protocol.py`, `attacks.py`, `metrics.py`, `graphops.py`, `data_gen.py`, `reference_model.py` and `static_checks.py` |
| `evaluator.py` | OpenEvolve entry point. Verifies integrity before importing harness code; appends to the HMAC-chained ledger |
| `prepare.py` | Builds data, runs the leak test (refuses on leaks), trains the reference surrogate, precomputes attack graphs into `locked/` |
| `seal.py` / `audit.py` | Hash and lock the trusted files / verify everything |
| `final_check.py` | Re-scores the top programs on the hidden holdout, plus a dev re-run to measure noise |
| `initial_program.py` | Baseline candidate. The contract is in its docstring |
| `config.yaml` | OpenEvolve config (Anthropic OpenAI-compatible endpoint) |
| `run_chunk.sh` | One resumable evolution chunk (stays under the 2 h job limit) |
| `track_wandb.py` | Mirrors the ledger into W&B (offline by default) |
| `redteam_regression/` | Round-1 exploit proofs of concept. They must all stay blocked |
| `setup_env.sh` | Recreates the environment (root needed) |

`locked/` and all secrets are deliberately NOT in git. The data is
regenerated deterministically by `prepare.py`. Secrets live in
`/root/.secrets/`:
- `anthropic_key`
- `kaggle_token`
- `ledger_hmac_key`
- `ledger_head.json`

## Status at handoff
- Harness v0 was broken by four independent reviewers. All findings, and the
  v1 fixes, are in `docs/review_round1.md`.
- Harness v1 is implemented. Data v1 passes the leak test. The reference
  surrogate reaches test AP 0.150 (base rate 0.029). Surrogate attack
  PR-AUCs:

  | Attack | PR-AUC |
  |---|---|
  | rewire_random | 0.139 |
  | rewire_search | 0.107 |
  | mule_insert | 0.070 |
  | node_bypass | 0.136 |
  | camouflage | 0.194 |

- The v1 smoke test of the baseline ran end to end in 273 s. Results are in
  `docs/smoke_v1_baseline.json`:
  - clean PR-AUC 0.079 (pattern-cluster CI 0.066–0.094), ECE 0.35
  - robust 0.070, worst attack 0.044 (mule_insert)
  - ATEX-CF misclassification 0.375, size 1.83, plausibility 0.81, null flip
    rate 0.0
  - scalability: time exponent 1.04, memory exponent 0.96
  - combined 0.072
  - determinism and collateral checks clean
- Two issues for review round 2:
  1. The clean-PR-AUC gate (0.15) is stricter than intended and gates even the
     baseline. It should only block near-chance models; consider about 2× the
     base rate (about 0.06).
  2. Baseline calibration is poor (it flags 4387 test edges). Flips may then
     be "threshold crossings" with tiny fidelity. Check that the explanation
     score handles this sensibly.
- **No evolution has run yet.** The owner's rule: evolution starts only after
  a fresh round of independent reviewers fails to break harness v1.

## Next steps (in order)
1. Run `./setup_env.sh` as root. Put new keys in `/root/.secrets/`. The owner
   should rotate the keys pasted into the old chat.
2. Allow the network domains `www.kaggle.com` and `storage.googleapis.com`
   (and `api.wandb.ai` if a live dashboard is wanted).
3. Run `python prepare.py`, `python seal.py "v1"`, `python audit.py`.
4. Run every `redteam_regression/` test against v1 and confirm each is
   blocked. Note: some test scripts call the old v0 candidate API, so adapt
   them.
5. **Review round 2.** Spawn fresh, independent agents, each on a private
   copy, told to break v1:
   - sandbox/tamper
   - metric gaming
   - scientific referee
   - code review

   Then a verifier agent that reproduces every claimed finding and lists
   what the reviewers missed. Fix, then repeat with new agents until a round
   finds nothing critical or high.
6. Then evolve: `./run_chunk.sh 20` repeatedly. Use scheduled wake-ups to chain
   chunks overnight. Mirror results with `python track_wandb.py`.
7. Run `python final_check.py 5` on the best programs, and report dev vs
   dev-rerun vs holdout. Do not claim improvements smaller than the
   pattern-cluster CI or the dev re-run noise.
8. Switch to the real IBM AML HI-Small data once Kaggle access works. That
   needs an adapter in `prepare.py`.

## Known limitations
See the end of `docs/review_round1.md`.
