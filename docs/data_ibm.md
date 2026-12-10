# IBM AML HI-Small benchmark: provenance and deviations

Source: Kaggle dataset `ealtman2019/ibm-transactions-for-anti-money-laundering-aml`
(Altman et al., NeurIPS 2023), downloaded 2026-12-09 with the official Kaggle CLI.
Stored root-only in `/root/data/ibm/` (not in git). `prepare.py` refuses to run
unless both files match these hashes:

| File | sha256 |
|---|---|
| HI-Small_Trans.csv (5,078,345 rows) | b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040 |
| HI-Small_Patterns.txt | 2c546b5ce6009e73851f0139af053cf845f08bf92f3bc82fe1eb937dec2ef39b |

Raw counts (checked against Paper 1, Table C.2: 515,088 accounts, 5,078,345
edges, 0.102% illicit): 5,078,345 transactions, 5,177 illicit (0.1019%), 515,088
accounts (bank + account id), 18 days (2022-09-01 to 2022-09-18).

## Decisions (approved by the project owner on 2026-12-09)

1. **Tail cut.** Transactions from 2022-09-11 on are dropped: 1,108 rows, 655
   of them illicit (59%). Under a temporal split they all fall in the test
   period, where the timestamp alone separates them. After the cut:
   5,077,237 transactions, 4,522 illicit, 515,078 accounts.
2. **Temporal split.** 64 / 19 / 17 % of the trimmed data by time (Paper 1 and
   Multi-GNN protocol). The cut times (t = 0.6000 and 0.7999 on the [0,1]
   time axis) are computed once on the full trimmed data and reused for every
   subgraph.
3. **Subgraphs in the evolution loop** (CPU-only machine; the full graph would
   allow ~20 iterations a night):
   - Accounts are split into two disjoint halves by a salted SHA-256 of the
     account name (label-free). Dev uses half A and holdout half B, so dev and
     holdout share no account and no transaction (asserted in `prepare.py`).
   - Each subgraph is a capped 2-hop snowball (at most 8 new neighbours per
     account per hop) from seed accounts, then the induced sub-multigraph
     over the full trimmed time span. Half of the seeds are laundering
     accounts and half are uniform random. For the larger scale graphs the
     laundering pool runs out and the remaining seeds are random.
   - **Consequence:** prevalence in the loop graphs is about 0.8% (vs 0.10%)
     and patterns cut at the half boundary are incomplete. **PR-AUC on these
     subgraphs is not comparable with Paper 1** (69.4 on full Small HI).
     The final check uses the same subgraphs (no full-graph run exists): all
     IBM numbers are subgraph results, not comparable with Paper 1 (round 3,
     C3-9).
4. **Pattern ids.** From `HI-Small_Patterns.txt`. All 2,554 annotated
   transactions before the cut match a transaction exactly (timestamp, both
   accounts, amount paid, format). The other 1,968 illicit transactions carry
   no annotation and are treated as singleton clusters in the pattern
   bootstrap and in target stratification.
5. **Leak test.** The synthetic data must pass every trivial rule (AP ≤ 3×
   base rate). For IBM, only the timestamp rule is a hard check, because it
   is the only artifact our split can introduce. Rules that use the data's own
   features are reported but not acted on, because they are properties of the
   published benchmark. Notably, `dup_amount` (how many transactions share an
   exact amount) reached AP 0.089 against a base rate of 0.0079 on ibm_dev
   (11×). See `locked/prepare_report.json`.

## Features (10 columns)
0 log1p(amount paid), z-scored on the full trimmed data · 1 timestamp in [0,1]
· 2–8 one-hot payment format (ACH, Bitcoin, Cash, Cheque, Credit Card,
Reinvestment, Wire) · 9 receiving currency ≠ payment currency.
Self-loops (reinvestments etc.) are kept as in the original data.
