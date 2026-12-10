#!/bin/bash
# Recreate the evaluation environment on a fresh Linux machine (run as root).
#   /home/claude/venv  evaluator venv (OpenEvolve, scoring libraries)
#   /opt/py            standalone CPython the sandbox image is built from
#   /opt/sbenv         sandbox site-packages: CPU-only torch + numpy
#   /var/lib/evo_runtime  read-only tmpfs image every sandbox runs on
#                      (built by build_runtime.py; rebuilt after a restart)
# Requires: root, gcc with static libc, util-linux unshare, cgroup v1
# (memory, cpu, cpuacct, pids, freezer, cpuset), mount namespaces.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "must run as root"; exit 1; }
command -v uv >/dev/null || pip install -q uv --break-system-packages
uv python install 3.12
mkdir -p /home/claude
uv venv -p 3.12 /home/claude/venv
source /home/claude/venv/bin/activate
uv pip install torch==2.4.0 "numpy<2.1" scipy scikit-learn radon wandb openevolve==0.4.1 \
  pytest pandas pyarrow networkx
PYROOT=$(dirname "$(dirname "$(readlink -f /home/claude/venv/bin/python)")")
mkdir -p /opt/py
cp -a "$PYROOT" /opt/py/
chmod -R o+rX,go-w /opt/py
uv venv -p "/opt/py/$(basename "$PYROOT")/bin/python3.12" /opt/sbenv
VIRTUAL_ENV=/opt/sbenv uv pip install numpy==2.0.2
VIRTUAL_ENV=/opt/sbenv uv pip install torch==2.4.0+cpu --index-url https://download.pytorch.org/whl/cpu
chmod -R go-w /opt/sbenv
# nothing a sandbox could share may be world-writable (round 2, A1); the
# sandbox does not see the host file system at all, this is defence in depth
chmod o-w /home/claude/venv/.lock 2>/dev/null || true
mkdir -p /root/.secrets && chmod 700 /root/.secrets
[ -f /root/.secrets/ledger_hmac_key ] || (umask 077; head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > /root/.secrets/ledger_hmac_key)
echo "environment ready. Next: secrets in /root/.secrets (anthropic_key, kaggle_token), IBM data in
  /root/data/ibm, then: python prepare.py && python build_runtime.py && python seal.py v3 && python audit.py
  (after any container restart: python build_runtime.py, which must reproduce the sealed image digest)"
