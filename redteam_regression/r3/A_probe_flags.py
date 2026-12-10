# Finding L4 proof candidate: sbinit passes PYTHONHASHSEED=0 and
# PYTHONDONTWRITEBYTECODE=1, but also -I, which makes Python ignore every
# PYTHON* variable: hash randomisation is ON in the sandbox.
import sys, os
def load(blob):
    raise RuntimeError("PROBE " + repr({"env_PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        "ignore_environment": sys.flags.ignore_environment, "hash_randomization": sys.flags.hash_randomization,
        "hash('aml')": hash("aml"), "set_order": list({"a", "b", "c", "d", "e"})}))
def build_and_train(a, b, c): return b""
def predict(m, g): return None
def explain(m, g, e, k): return []
