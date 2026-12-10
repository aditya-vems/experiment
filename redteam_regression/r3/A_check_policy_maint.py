import sys
sys.path.insert(0, "/home/user/exp_v3/harness")
from static_checks import policy_violations, maintainability
from evaluate_core import strip_comments
for p in sys.argv[1:]:
    s = open(p).read()
    print(p, "policy_violations:", policy_violations(s), "maint:", {k: round(v, 3) for k, v in maintainability(strip_comments(s)).items()})
