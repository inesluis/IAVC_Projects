import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from eval_perception import evaluate, iou_matrix  # noqa: E402


def test_rotated_iou():
    a = [[0, 0, 40, 20, 0]]
    np.testing.assert_allclose(iou_matrix(a, [[0, 0, 40, 20, np.pi], [0, 0, 20, 40, np.pi / 2], [20, 0, 40, 20, 0],
                                              [0, 0, 40, 20, np.pi / 2], [500, 0, 40, 20, 0]]),
                               [[1, 1, 1 / 3, 1 / 3, 0]], atol=1e-3)


def test_counts():
    gt = np.array([[1, 50, 50, 40, 20, 0], [1, 200, 50, 40, 20, 0], [2, 50, 50, 40, 20, 0], [3, 50, 50, 40, 20, 0]])
    pred = np.array([[1, 50, 50, 40, 20, 0, 0.9],    # hit
                     [1, 51, 50, 40, 20, 0, 0.8],    # duplicate: false positive
                     [2, 50, 50, 40, 20, 0, 0.1],    # hit below the threshold
                     [3, 300, 300, 40, 20, 0, 0.7]]) # nothing there
    r = evaluate(gt, pred, conf=0.25)
    assert (r["TP"], r["FP"], r["FN"]) == (1, 2, 3)
    np.testing.assert_allclose(r["AP50"], 0.25 * 1 + 0.25 * 0.5)
