"""The discretisation curriculum denominator must be configurable and default to budget-coupled pacing.

`lit_cm_config.curriculum_total_steps` decouples the schedule horizon from `max_steps`; 0 (default)
preserves the budget-coupled schedule used by the released checkpoints.
"""
import ast
import math
import pathlib
import sys

sys.path.insert(0, ".")

PRETRAIN = pathlib.Path("pipelines/consistency/pretrain_consistency.py")
MODELS = pathlib.Path("consistency/models_consistency.py")

pre_tree = ast.parse(PRETRAIN.read_text())
mod_tree = ast.parse(MODELS.read_text())


def _exec_function(tree, name, globals_dict):
    """Pull one top-level or method-level function out of a module and run it in isolation."""
    node = next(n for n in ast.walk(tree)
                if isinstance(n, (ast.FunctionDef,)) and n.name == name)
    node = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(node, f"<{name}>", "exec"), globals_dict)
    return globals_dict[name]


# 1. the config carries the knob, and its default is the budget-coupled behaviour
cls = next(n for n in ast.walk(pre_tree)
           if isinstance(n, ast.ClassDef) and n.name == "LitConsistencyModelConfig")
defaults = {t.target.id: t.value for t in cls.body
            if isinstance(t, ast.AnnAssign) and isinstance(t.target, ast.Name) and t.value is not None}
assert "curriculum_total_steps" in defaults, \
    "LitConsistencyModelConfig has no curriculum_total_steps field"
assert ast.literal_eval(defaults["curriculum_total_steps"]) == 0, \
    "curriculum_total_steps must default to 0 (= follow the run budget), or every existing run's pacing changes"
print("1. LitConsistencyModelConfig.curriculum_total_steps defaults to 0   OK")

# 2. the resolver: 0 falls back to the trainer budget, a positive value overrides it
resolve = _exec_function(pre_tree, "_curriculum_total_steps", {"math": math})


class _Trainer:
    def __init__(self, max_steps):
        self.max_steps = max_steps


class _Cfg:
    def __init__(self, value):
        self.curriculum_total_steps = value


class _Lit:
    def __init__(self, configured, max_steps):
        self.config = _Cfg(configured)
        self.trainer = _Trainer(max_steps)


assert resolve(_Lit(0, 47_600)) == 47_600, "0 must fall back to trainer.max_steps"
assert resolve(_Lit(1_000_000, 47_600)) == 1_000_000, "a positive value must override the budget"
assert resolve(_Lit(0, 1_000_000)) == 1_000_000
print("2. resolver: 0 -> trainer.max_steps, positive -> override            OK")

# 3. both call sites go through the resolver, not trainer.max_steps directly
for method in ("training_step", "validation_step"):
    fn = next(n for n in ast.walk(pre_tree) if isinstance(n, ast.FunctionDef) and n.name == method)
    calls = [n for n in ast.walk(fn)
             if isinstance(n, ast.Call) and "consistency_training" in ast.unparse(n.func)]
    assert calls, f"{method} never calls consistency_training"
    passed = ast.unparse(calls[0])
    assert "_curriculum_total_steps" in passed, \
        f"{method} still passes the raw budget to the curriculum: {passed}"
print("3. training_step and validation_step use the resolver                OK")

# 4. the YAML loader threads the key through to the dataclass
ctor = next(n for n in ast.walk(pre_tree)
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "LitConsistencyModelConfig")
kw = next((k for k in ctor.keywords if k.arg == "curriculum_total_steps"), None)
assert kw is not None, "LitConsistencyModelConfig is built without curriculum_total_steps"
assert "lit_cm_config" in ast.unparse(kw.value), \
    "curriculum_total_steps must be read from the YAML's lit_cm_config block"
assert "0" in ast.unparse(kw.value), "the loader must default the key to 0 when the YAML omits it"
print("4. the YAML loader reads lit_cm_config.curriculum_total_steps        OK")

# 5. the numbers the rerun depends on, through the REAL schedule function
schedule = _exec_function(mod_tree, "timesteps_schedule", {"math": math})
S0, S1 = 10, 100          # our configs; TurboHopp uses s0=2, which lands within one level of this
BUDGET, TURBOHOPP = 47_600, 1_000_000

coupled = {s: schedule(s, BUDGET, S0, S1) for s in (23_800, 44_200, 47_600)}
decoupled = {s: schedule(s, TURBOHOPP, S0, S1) for s in (23_800, 44_200, 47_600)}
assert coupled == {23_800: 72, 44_200: 98, 47_600: 101}, coupled
assert decoupled == {23_800: 19, 44_200: 24, 47_600: 25}, decoupled
assert coupled[23_800] == 72, "the coupled pacing no longer matches N=72 at step 23,800"
print(f"5. N at 44,200: {coupled[44_200]} coupled -> {decoupled[44_200]} decoupled           OK")

print("\nall curriculum-denominator checks passed")
