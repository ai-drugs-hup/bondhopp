"""iter_items must reach the test split on BOTH datamodule families.

The consistency PDBBind datamodule loads train, val and test inside ``setup("fit")`` and raises on any
other stage name. The CrossDocked datamodule loads test only in ``setup("test")``. A version of
iter_items that always called ``setup("test")`` broke every PDBBind-shaped set (including the 5CAV
EGFR build) with ``ValueError: Unknown stage: test``; the committed version, which only called
``setup("fit")``, silently skipped the CrossDocked test split. One of each is faked here.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipelines.consistency.build_allatom_pocket_store import iter_items


class FitLoadsEverything:
    """The consistency PDBBind datamodule: setup('fit') fills all three, other stages raise."""
    train_dataset = val_dataset = test_dataset = None

    def setup(self, stage):
        if stage != "fit":
            raise ValueError(f"Unknown stage: {stage}")
        self.train_dataset, self.val_dataset, self.test_dataset = ["t1", "t2"], ["v1"], ["x1", "x2", "x3"]


class TestNeedsItsOwnStage:
    """The CrossDocked datamodule: fit fills train and val, test needs setup('test')."""
    train_dataset = val_dataset = test_dataset = None
    __test__ = False                                   # not a pytest class, despite the name

    def setup(self, stage):
        if stage == "fit":
            self.train_dataset, self.val_dataset = ["t1", "t2"], ["v1"]
        elif stage == "test":
            self.test_dataset = ["x1", "x2", "x3"]
        else:
            raise ValueError(f"Unknown stage: {stage}")


def _counts(dm):
    out = {}
    for split, _ in iter_items(dm):
        out[split] = out.get(split, 0) + 1
    return out


def test_pdbbind_style_datamodule_yields_all_three_splits():
    assert _counts(FitLoadsEverything()) == {"train": 2, "val": 1, "test": 3}


def test_crossdocked_style_datamodule_yields_all_three_splits():
    assert _counts(TestNeedsItsOwnStage()) == {"train": 2, "val": 1, "test": 3}


def test_items_come_out_in_split_order():
    assert [s for s, _ in iter_items(FitLoadsEverything())] == ["train"] * 2 + ["val"] + ["test"] * 3
