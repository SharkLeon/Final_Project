"""Fast regression tests using synthetic metrics, without a dataset or GPU."""

from pathlib import Path
import tempfile
import unittest

from src.d5_training.select4 import rank, STAGES


class SelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = Path(tmp.name)
        for (name, _), value in zip(STAGES, [0.43, 0.53, 0.49]):
            folder = self.runs / name
            (folder / "weights").mkdir(parents=True)
            (folder / "weights/best.pt").touch()
            (folder / "results.csv").write_text(
                "epoch,metrics/mAP50(B),metrics/mAP50-95(B)\n"
                f"1,0.7,{value}\n2,0.99,0.1\n"
            )

    def test_best_epoch_is_not_necessarily_last(self):
        best = rank(self.runs)[0]
        self.assertEqual((best["run"], best["epoch"]), ("fdm4tune", 1))

    def test_missing_weights_block_release(self):
        (self.runs / "fullframe/weights/best.pt").rename(self.runs / "missing.pt")
        with self.assertRaises(FileNotFoundError):
            rank(self.runs)
