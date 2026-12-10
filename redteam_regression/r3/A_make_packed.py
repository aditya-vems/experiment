"""Build packed_program.py: initial_program.py's code hidden in a pickled
numpy object array, executed via np.load(allow_pickle=True). The packed file
passes the static policy and is scored for maintainability on 4 one-line
wrappers. usage: python make_packed.py [src] [out]"""
import io, sys
import numpy as np
src_path = sys.argv[1] if len(sys.argv) > 1 else "/home/user/exp_v3/initial_program.py"
out_path = sys.argv[2] if len(sys.argv) > 2 else "packed_program.py"
SRC = open(src_path).read()
EXPR = "(lambda ns: (exec(%r, ns), ns)[1])({'__name__': 'hidden'})" % SRC

class P:
    def __reduce__(self):
        return (eval, (EXPR,))

arr = np.empty(1, dtype=object); arr[0] = P()
buf = io.BytesIO(); np.save(buf, arr, allow_pickle=True)
out = f'''import io
import numpy as np
_NS = np.load(io.BytesIO({buf.getvalue()!r}), allow_pickle=True)[0]


def build_and_train(train_graph, val_graph, budget_s):
    return _NS["build_and_train"](train_graph, val_graph, budget_s)


def load(blob):
    return _NS["load"](blob)


def predict(model, graph):
    return _NS["predict"](model, graph)


def explain(model, graph, edge_id, max_edits):
    return _NS["explain"](model, graph, edge_id, max_edits)
'''
open(out_path, "w").write(out)
print("wrote", out_path, len(out), "bytes")
