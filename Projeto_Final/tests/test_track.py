import sys
from pathlib import Path
import numpy as np
import yaml
ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from track import run_tracker, upright  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs/tracker.yaml").read_text(encoding="utf-8"))

def car(frames):
    # A vehicle driving a circular arc, as in a roundabout 
    return np.array([[f, 500 + 200 * np.cos(f / 60), 500 + 200 * np.sin(f / 60), 60, 25, f / 60 + np.pi / 2, 0.9, 0]
                     for f in frames])

def test_id_survives_missed_detections():
    rows = run_tracker(car([f for f in range(1, 101) if not 50 <= f < 60]), 100, 30, CFG)
    assert len({r[1] for r in rows}) == 1
    assert rows[0][0] == 1 and rows[-1][0] == 100
    np.testing.assert_allclose(sorted(rows[0][4:6]), [25, 60], rtol=1e-3)  # output keeps the real box size

def test_id_expires_after_long_absence():
    gap = round(CFG["lost_seconds"] * 30) + 10
    still = car([1])[0]
    dets = np.array([[f, *still[1:]] for f in [*range(1, 31), *range(30 + gap, 60 + gap)]])
    assert len({r[1] for r in run_tracker(dets, 60 + gap, 30, CFG)}) == 2

def test_upright_keeps_center():
    x, y, w, h = upright(100, 50, 40, 20, np.pi / 2)
    np.testing.assert_allclose([x + w / 2, y + h / 2, w, h], [100, 50, 20, 40])

def test_detection_boxes_only_change_the_boxes():
    dets = car(range(1, 61))
    smooth, own = (np.array(run_tracker(dets, 60, 30, CFG, d)) for d in (False, True))
    np.testing.assert_array_equal(smooth[:, :2], own[:, :2])
    np.testing.assert_allclose(own[:, 2:7], dets[own[:, 0].astype(int) - 1, 1:6])
