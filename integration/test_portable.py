"""Synthetic portability tests. No checkpoints, patient data, CUDA or network required."""
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import nibabel as nib
import numpy as np

from ct_pipeline.detect import Profile, detect, filter_slices, scan, windows
from ct_pipeline.volume import Scan, refine, save_surface, score
from ct_pipeline.__main__ import aggregate, run_case

ROOT = Path(__file__).resolve().parents[1]
V14 = Profile(**json.loads((ROOT/"configs/renal_yolo11.json").read_bytes()))
MONO = Profile(**json.loads((ROOT/"configs/kits_yolov8.json").read_bytes()))


class FakeDetector:
    def __init__(self, rows=()):
        self.rows = rows
        self.batches = []

    def predict(self, batch):
        self.batches.append(batch)
        return [list(self.rows) for _ in batch]


class TestPipeline(unittest.TestCase):
    def test_bad_profile(self):
        for kw in [{"window": [2, 2]}, {"stride": 301}, {"class_id": -1},
                   {"channels": "unknown"}, {"image_size": 511}, {"max_gap": -1}]:
            with self.assertRaises(ValueError):
                replace(V14, **kw)

    def test_grid_covers_odd_dimensions(self):
        base, extra = (windows((512, 512), V14, v) for v in (False, True))
        self.assertEqual((len(base), len(extra)), (9, 16))
        self.assertFalse(set(base) & set(extra))
        mask = np.zeros((381, 609), bool)
        for x, y, edge in windows(mask.shape, V14):
            mask[y:y+edge, x:x+edge] = True
        self.assertTrue(mask.all())

    def test_non_square_padding_and_flip(self):
        cfg = replace(MONO, image_size=64)
        image = np.zeros((16, 32, 3), np.uint8)
        for flipped, row in [(False, [4, 18, 16, 32, .9]), (True, [48, 18, 60, 32, .9])]:
            result = scan(image, windows(image.shape, cfg), 64, flipped, FakeDetector([row]), cfg)
            self.assertEqual(result, [[2., 1., 8., 8., .9]])

    def test_channels_and_slice_edges(self):
        vol = np.broadcast_to(np.array([-200., 50., 300.]), (32, 32, 3))
        for mode, expected in [("neighbors", [0, 0, 128]), ("repeat", [0, 0, 0])]:
            fake = FakeDetector()
            cfg = replace(MONO, channels=mode, image_size=32, window=[-200, 300])
            stages, active = detect(vol, fake, cfg)
            np.testing.assert_allclose(fake.batches[0][0, :, 0, 0]*255, expected, atol=.001)
            self.assertEqual(stages["final"], [[], [], []])
            self.assertEqual(active, [])

    def test_tta_only_for_low_scores(self):
        cfg = replace(MONO, tta_gate=.5, image_size=32, tta_size=32)
        for score_value, expected in [(.5, []), (.4, [0])]:
            fake = FakeDetector([[2, 3, 8, 9, score_value]])
            stages, active = detect(np.zeros((32, 32, 1)), fake, cfg)
            self.assertEqual(active, expected)
            self.assertEqual(len(stages["final"][0]), 1 + len(expected))

    def test_no_fixed_slice_count_or_score_threshold(self):
        b = [0, 0, 44, 44, .19]
        cfg = replace(V14, confidence=.15, min_track=4)
        first = [[b], [b], [], [b], [b]]
        _, chosen = filter_slices(first, first, cfg)
        self.assertEqual(chosen, first)
        _, removed = filter_slices(first, first, replace(cfg, min_track=5))
        self.assertFalse(any(removed))

    def test_geometry_round_trip_and_reference(self):
        data = np.arange(4*5*6, dtype=np.int16).reshape(4, 5, 6)
        affine = np.array([[0, 0, -2., 5.], [-1., 0, 0, 3.], [0, 3., 0, 7.], [0, 0, 0, 1.]])
        with tempfile.TemporaryDirectory() as tmp:
            ct, out = Path(tmp)/"ct.nii.gz", Path(tmp)/"mask.nii.gz"
            nib.save(nib.Nifti1Image(data, affine), ct)
            for layout in ("native", "ras_xy"):
                obj = Scan(ct, layout)
                np.testing.assert_array_equal(obj.restore(obj.data), data)
                obj.save(out, obj.data == 42)
                saved = nib.load(out)
                np.testing.assert_array_equal(np.asarray(saved.dataobj), data == 42)
                np.testing.assert_allclose(saved.affine, affine)
                np.testing.assert_array_equal(obj.reference(out, 1), obj.data == 42)
                world = obj.working_affine @ np.append(np.argwhere(obj.data == 42)[0], 1)
                np.testing.assert_allclose(world, affine @ np.append(np.argwhere(data == 42)[0], 1))

    def test_support_and_mesh(self):
        vol = np.zeros((9, 10, 3), bool)
        vol[3, 2, :] = True
        vol[4, 2, 1] = vol[3, 4, 1] = True
        cleaned = refine(vol, np.diag([3., 1., 2.]), 2.)
        self.assertFalse(cleaned[4, 2, 1])
        self.assertTrue(cleaned[3, 4, 1])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"example.stl"
            self.assertEqual(save_surface(path, vol & False, np.eye(4)), 0)
            self.assertFalse(path.exists())
            n = save_surface(path, cleaned, np.eye(4))
            self.assertEqual(path.stat().st_size, 84+50*n)

    def test_inference_needs_no_label_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            ct, out = Path(tmp)/"ct.nii.gz", Path(tmp)/"result"
            nib.save(nib.Nifti1Image(np.zeros((32, 32, 4), "f"), np.eye(4)), ct)
            args = (ct, None, out, MONO, FakeDetector(), None)
            result = run_case(*args)
            self.assertNotIn("metrics", result)
            self.assertEqual(result["boxes"]["final"], 0)
            with self.assertRaises(FileExistsError):
                run_case(*args)

    def test_metrics_and_empty_cases(self):
        truth = np.zeros((12, 12, 2), bool)
        truth[1:6, 3:7, 0] = True
        boxes = [[3, 1, 7, 6, .9], [3, 1, 7, 6, .8]]
        item = score(truth, {"final": [boxes, []]}, {"raw": truth})
        empty = score(truth & False, {"final": [[], []]}, {"raw": truth & False})
        result = aggregate([item, empty])
        self.assertEqual(result["detection"]["final"]["precision"], .5)
        self.assertEqual(result["segmentation"]["raw"]["defined_volumes"], 1)
        self.assertEqual(result["segmentation"]["raw"]["pooled"], 1.)


if __name__ == "__main__":
    unittest.main()
