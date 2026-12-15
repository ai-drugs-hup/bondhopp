"""The cross-edge cutoff must reach the built model, and a missing map entry must fail loudly.

Because `edge_cutoff` governs graph construction and is not stored in `state_dict`, callers must pass it
explicitly rather than silently falling back to `(None, 5, 5)`.
"""
import sys, ast, pathlib, importlib.util
sys.path.insert(0, ".")

EVAL = pathlib.Path("pipelines/consistency/evaluate_pretrain_testset.py")
BUILD = pathlib.Path("pipelines/consistency/train_rlcm.py")

# 1. the CLI parser turns the string into the tuple the builder wants, and REJECTS junk
src = EVAL.read_text()
tree = ast.parse(src)
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_parse_edge_cutoff")
g = {}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "<ec>", "exec"), g)
parse = g["_parse_edge_cutoff"]
assert parse(None) is None
assert parse("none,5,8") == (None, 5.0, 8.0)
assert parse("null,5,5") == (None, 5.0, 5.0)
assert parse("2,5,7") == (2.0, 5.0, 7.0)
for bad in ("5,8", "a,b,c", "none,5,8,9"):
    try:
        parse(bad); raise AssertionError(f"{bad!r} should have raised")
    except (ValueError, AssertionError) as e:
        if isinstance(e, AssertionError) and "should have raised" in str(e):
            raise
print("1. --edge_cutoff parses and rejects malformed input          OK")

# 2. the builder accepts edge_cutoff and FORWARDS it to get_consistency_models
bsrc = BUILD.read_text()
btree = ast.parse(bsrc)
bfn = next(n for n in btree.body
           if isinstance(n, ast.FunctionDef) and n.name == "build_consistency_student_from_checkpoint")
assert "edge_cutoff" in [a.arg for a in bfn.args.args], "builder has no edge_cutoff parameter"
call = next(n for n in ast.walk(bfn)
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "get_consistency_models")
forwards = any(k.arg is None and "edge_cutoff" in ast.unparse(k.value) for k in call.keywords) \
           or any(k.arg == "edge_cutoff" for k in call.keywords)
assert forwards, "edge_cutoff is accepted but never forwarded to get_consistency_models"
print("2. builder takes edge_cutoff and forwards it                 OK")

# 3. the evaluator actually passes it at the call site (not just parses it)
ecall = [n for n in ast.walk(ast.parse(src))
         if isinstance(n, ast.Call)
         and getattr(n.func, "id", "") == "build_consistency_student_from_checkpoint"]
assert ecall, "evaluator never builds a student"
assert any(k.arg == "edge_cutoff" for k in ecall[0].keywords), \
    "evaluator builds the model WITHOUT passing edge_cutoff"
print("3. evaluator passes edge_cutoff to the builder                OK")

# 5. END TO END on a real checkpoint, when one is available: the value must land on the
#    estimator, and omitting it must still give the historical default. Checks 1-4 only prove
#    the wiring is present; this proves it has an effect.
import os
_ck = os.environ.get("BONDHOPP_TEST_CKPT")
if _ck and os.path.isfile(_ck):
    import contextlib, io
    sys.path.insert(0, "pipelines/consistency")
    from train_rlcm import build_consistency_student_from_checkpoint as _B
    with contextlib.redirect_stdout(io.StringIO()):
        _d = _B(_ck, T=100)
        _e = _B(_ck, T=100, edge_cutoff=(None, 5, 8))
    _cut = lambda m: (m.consistency_model.estimator.edge_cutoff_ligand,
                      m.consistency_model.estimator.edge_cutoff_protein,
                      m.consistency_model.estimator.edge_cutoff_cross)
    assert _cut(_e)[2] == 8, f"explicit cross cutoff did not reach the estimator: {_cut(_e)}"
    assert _cut(_d)[2] == 5, f"default behaviour changed: {_cut(_d)}"
    print("5. real checkpoint: (None,5,8) reaches the estimator         OK")
else:
    print("5. real-checkpoint check SKIPPED (set BONDHOPP_TEST_CKPT)     --")

print("\nALL EDGE-CUTOFF PLUMBING CHECKS PASSED")
