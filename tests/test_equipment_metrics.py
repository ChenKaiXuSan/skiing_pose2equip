import numpy as np
from pathlib import Path

from pose2equip.metrics.equipment import save_evaluation_report, to_flat_n83


def test_save_evaluation_report_labels_coordinate_units(tmp_path: Path):
    metrics = {
        "mpjpe": 0.12,
        "pa_mpjpe": 0.10,
        "mpjpe_left_ski": 0.11,
        "mpjpe_right_ski": 0.13,
        "mpjpe_left_pole": 0.09,
        "mpjpe_right_pole": 0.15,
    }

    paths = save_evaluation_report(metrics, total_samples=4, output_dir=tmp_path)

    text = paths["txt"].read_text(encoding="utf-8")
    payload = paths["json"].read_text(encoding="utf-8")
    assert "coordinate units" in text
    assert " mm" not in text
    assert '"units": "dataset_coordinate_units"' in payload


def test_to_flat_n83_preserves_ski_then_pole_order():
    points = np.arange(4 * 2 * 3, dtype=np.float32).reshape(4, 2, 3)

    flat = to_flat_n83(points)

    assert flat.shape == (1, 8, 3)
    assert flat[0, 0].tolist() == [0.0, 1.0, 2.0]
    assert flat[0, 1].tolist() == [6.0, 7.0, 8.0]
    assert flat[0, 4].tolist() == [3.0, 4.0, 5.0]
    assert flat[0, -1].tolist() == [21.0, 22.0, 23.0]
