import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from cvat_tool import tracks_to_xml, xml_to_tracks  # noqa: E402


def test_round_trip(tmp_path):
    # Two cars in original frames 101-160; the second leaves early and crosses the 0/360 degree boundary
    rows = np.array([[f, i, 300 + 100 * np.cos(f / 40 + i), 300 + 100 * np.sin(f / 40 + i), 60, 25, f / 40 - 3 + i]
                     for i in (1, 2) for f in range(101, 161 if i == 1 else 141)])
    tree, n_keys = tracks_to_xml(rows, start=101, n_frames=60)
    tree.write(tmp_path / "a.xml")
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.write(tmp_path / "a.xml", "annotations.xml")
    back = np.array(xml_to_tracks(tmp_path / "a.xml", start=101, n_frames=60))
    np.testing.assert_array_equal(back, xml_to_tracks(tmp_path / "a.zip", start=101, n_frames=60))
    back = back[np.lexsort((back[:, 0], back[:, 1]))]
    assert n_keys < len(rows) / 3
    np.testing.assert_array_equal(back[:, :2], rows[:, :2])
    assert np.abs(back[:, 2:6] - rows[:, 2:6]).max() < 3.1
    turn = back[:, 6] - rows[:, 6]
    assert np.abs(np.sin(turn)).max() < 0.1
