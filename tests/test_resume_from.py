"""Does resume_from actually resume? Four checks, no GPU needed for the logic paths.

Check 3 EXTRACTS AND EXECUTES the real block out of run_training. It used to test a
hand-written mirror of that block instead, which is why it passed on a version that
raised `NameError: name 'logging' is not defined` on all four ranks one minute into
jobs 50031009-12 (all FAILED, exit 143). A mirror proves the mirror works.
"""
import sys, os, ast, types, tempfile, dataclasses
sys.path.insert(0, ".")
from pipelines.consistency.pretrain_consistency import TrainingConfig, get_callbacks

SRC_PATH = "pipelines/consistency/pretrain_consistency.py"

# 1. the field exists with the right default
f = {x.name: x for x in dataclasses.fields(TrainingConfig)}
assert "resume_from" in f, "resume_from missing from TrainingConfig"
assert f["resume_from"].default == "auto", f"default is {f['resume_from'].default!r}, expected 'auto'"
print("1. field present, default 'auto'                       OK")

# 2. save_last is set on the checkpoint callback
cb = get_callbacks("/tmp/nonexistent_ckpt_dir", every_n_epochs=20)[0]
assert cb.save_last is True, f"save_last is {cb.save_last!r}"
assert cb.save_top_k == -1
print("2. ModelCheckpoint save_last=True, save_top_k=-1        OK")

# 3. THE REAL BLOCK, executed. Sliced from `resume_path = None` up to `trainer.fit`.
src = open(SRC_PATH).read()
tree = ast.parse(src)
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_training")
body = fn.body
start = next(i for i, st in enumerate(body)
             if isinstance(st, ast.Assign) and getattr(st.targets[0], "id", None) == "resume_path")
end = next(i for i in range(start, len(body)) if "trainer.fit" in ast.unparse(body[i]))
block = compile(ast.Module(body=body[start:end], type_ignores=[]), "<resume-block>", "exec")

def resolve(resume, ckdir):
    """Runs the ACTUAL statements from run_training -- not a copy of them.

    The globals dict is deliberately minimal: anything the block references that is
    not passed here is an unbound name at runtime, which is precisely the defect
    this check exists to catch.
    """
    g = {"os": os, "print": print,
         "config": types.SimpleNamespace(resume_from=resume, checkpoints_dir=ckdir)}
    exec(block, g)
    return g["resume_path"]

with tempfile.TemporaryDirectory() as d:
    assert resolve("auto", d) is None
    last = os.path.join(d, "last.ckpt")
    open(last, "w").close()
    assert resolve("auto", d) == last
    assert resolve(last, d) == last
    assert resolve(None, d) is None
    assert resolve("", d) is None
    try:
        resolve(os.path.join(d, "definitely_not_here.ckpt"), d)
        raise AssertionError("an explicit missing resume path must raise, not restart from zero")
    except FileNotFoundError:
        pass
print("3. real block executes: auto/explicit/disabled          OK")

# 4. the source really calls fit with ckpt_path, and the YAML loader wires it through
assert "ckpt_path=resume_path" in src, "trainer.fit is not passing ckpt_path"
assert "resume_from=yaml_config.get('resume_from', 'auto')" in src, "loader does not pass resume_from"
print("4. trainer.fit(ckpt_path=...) and YAML wiring present   OK")
print("\nALL RESUME CHECKS PASSED")
