import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from prepare_finetune import visible_polygon  # noqa: E402

def test_inside_box_keeps_its_corners():
    p = visible_polygon([50, 50, 40, 20, 0], 100, 100)
    assert len(p) == 4 and np.allclose([p.min(0), p.max(0)], [[0.3, 0.4], [0.7, 0.6]])

def test_box_over_the_border_is_cut():
    p = visible_polygon([5, 50, 40, 20, np.pi / 6], 100, 100)
    assert p.min() >= 0 and p.max() <= 1 and np.isclose(p[:, 0].min(), 0)

def test_box_outside_is_dropped():
    assert visible_polygon([-50, 50, 40, 20, 0], 100, 100) is None
