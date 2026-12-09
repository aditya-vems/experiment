#!/bin/bash
# Recreate the evaluation environment on a fresh Linux machine (run as root).
# Mirrors the layout the sealed harness expects:
#   /home/claude/venv  - Python 3.12 venv with the pinned packages
#   /opt/py            - copy of the interpreter the sandbox runs (readable by
#                        unprivileged per-process uids) + /opt/py/sbpython wrapper
# Requires: root, util-linux (unshare, setpriv, prlimit), mount namespaces.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "must run as root (sandbox needs namespaces + setuid)"; exit 1; }
command -v uv >/dev/null || pip install -q uv --break-system-packages
uv python install 3.12
mkdir -p /home/claude
uv venv -p 3.12 /home/claude/venv
source /home/claude/venv/bin/activate
uv pip install torch==2.4.0 "numpy<2.1" scipy scikit-learn radon wandb openevolve==0.4.1 pytest
PY=$(readlink -f /home/claude/venv/bin/python)
PYROOT=$(dirname "$(dirname "$PY")")
mkdir -p /opt/py
cp -a "$PYROOT" /opt/py/
chmod -R o+rX /opt/py
PYNAME=$(basename "$PYROOT")
SP=/home/claude/venv/lib/python3.12/site-packages
cat > /opt/py/sbpython <<EOF
#!/bin/sh
export PYTHONPATH=$SP
export PYTHONNOUSERSITE=1
exec /opt/py/$PYNAME/bin/python3.12 -I -S -c "import sys; sys.path.append('$SP'); import runpy; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')" "\$@"
EOF
chmod 755 /opt/py/sbpython
python -m compileall -q -j 2 "$SP" "/opt/py/$PYNAME/lib/python3.12" >/dev/null 2>&1 || true
mkdir -p /root/.secrets && chmod 700 /root/.secrets
[ -f /root/.secrets/ledger_hmac_key ] || (umask 077; head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > /root/.secrets/ledger_hmac_key)
# sanity: an unprivileged, namespaced process can import torch but has no network
echo 'import torch; print("sandbox ok", torch.__version__)' > /tmp/_sbtest.py; chmod 644 /tmp/_sbtest.py
unshare --net --pid --mount --ipc --fork --kill-child --mount-proc -- \
  setpriv --reuid=231234 --regid=231234 --clear-groups --no-new-privs /opt/py/sbpython /tmp/_sbtest.py
echo "environment ready. Next: put secrets in /root/.secrets (anthropic_key, kaggle_token), then
  python prepare.py && python seal.py 'v1' && python audit.py"
