# Owner requirements (running list, verbatim intent with date)

1. (2026-12-09) Results must be honest. Nothing evolved may touch the scorer, the data or the ledger. Every claim must be traceable to logged evidence and checked on the hidden holdout.
2. (2026-12-09) Evolution starts only after a fresh round of independent reviewers (sandbox, metric gaming, scientific referee, code review) plus a verifier fails to break the harness at critical or high severity.
3. (2026-12-09) Nothing may be claimed without explicit proof, including proof that neither the coordinator nor any agent made a mistake. Everything is documented.
4. (2026-12-09) No agent trusts any other (or itself); every result is validated by fresh, unbiased agents.
5. (2026-12-09) No changes to files mid-run, and no fitting tests to pass. Tests are written to make the harness fail. The coordinator builds only the evaluator and harness; algorithm development is OpenEvolve's job.
6. (2026-12-09) Strict, uncheatable checks everywhere before the loop begins.
7. (2026-12-09) Keep balance when adding or deleting transactions or accounts. Interpreted as money-flow conservation per account (pending the owner's confirmation). It applies to counterfactual edits (balance term in plausibility) and the LLM prompt. Attacks keep it only partly: mule routing forwards the amount (minus a fee or exactly), camouflage funding roughly matches cover payments, and the Paper-1 rewiring attacks and transplant bystanders are NOT balanced (disclosed, round 3 C3-7). The paper-exact ATEX-CF metrics stay unchanged, and balance is reported separately and used in the harness variant.
8. (2026-12-09) Report dev vs dev re-run vs holdout with confidence intervals, and claim no improvement smaller than the noise.
9. (2026-12-09) The professor requires the ATEX-CF metrics.
