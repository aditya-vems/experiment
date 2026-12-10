"""Mirror the tamper-evident ledger into Weights & Biases.

The ledger (locked/ledger.jsonl, hash-chained) is the source of truth;
this only copies it. Runs offline by default (this workspace cannot reach
api.wandb.ai); `wandb sync wandb/` uploads later. Each evaluation becomes
one step with all numeric metrics, its program hash, and the program
source as a versioned artifact.

    python track_wandb.py [--project robust-aml-gnn] [--online]
"""

import argparse
import json
import os
import subprocess
import sys

import wandb

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from evaluator import LEDGER  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="robust-aml-gnn")
    ap.add_argument("--online", action="store_true")
    args = ap.parse_args()
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    run = wandb.init(project=args.project, dir=ROOT,
                     mode="online" if args.online else "offline",
                     config={"harness_commit": commit})
    step = 0
    with open(LEDGER) as f:
        for line in f:
            e = json.loads(line)
            ev = e.get("event")
            if ev == "final_check":                       # mirror holdout / seed results
                m = e.get("metrics", {})
                pre = f"final/{e.get('kind')}/{e.get('split')}/"
                run.log({pre + k: v for k, v in m.items()
                         if isinstance(v, (int, float)) and not isinstance(v, bool)}, step=step)
                step += 1
                continue
            if ev or "source" not in e:                   # seal / halt / unreadable program
                run.log({f"event/{ev or 'no_source'}": 1}, step=step)
                step += 1
                continue
            m = e.get("metrics", {})
            nums = {k: v for k, v in m.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)}
            nums["failed"] = float("error" in m)
            run.log(nums, step=step)
            art = wandb.Artifact(f"program-{e['program_sha256'][:16]}", type="program",
                                 metadata={"sha256": e["program_sha256"],
                                           "entry_hash": e["entry_hash"],
                                           "manifest_sha256": e.get("manifest_sha256")})
            with art.new_file("program.py") as pf:
                pf.write(e["source"])
            run.log_artifact(art)
            step += 1
    run.finish()


if __name__ == "__main__":
    main()
