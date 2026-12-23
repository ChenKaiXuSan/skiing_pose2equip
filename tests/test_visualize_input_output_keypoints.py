import numpy as np
import torch

from pose2equip.visualization.visualize_input_output_keypoints import (
    _frame_chw_to_rgb,
    _flatten_equipment_points,
    _draw_keypoint_panels,
    _project_points,
    _select_time_index,
    _xz_limits,
)


def test_frame_chw_to_rgb_denormalizes_imagenet_frame():
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    frame = (torch.full((3, 2, 2), 0.5) - mean) / std

    rgb = _frame_chw_to_rgb(frame)

    assert rgb.shape == (2, 2, 3)
    assert rgb.dtype == np.uint8
    assert np.allclose(rgb, 128, atol=1)


def test_frame_chw_to_rgb_handles_0_255_tensor():
    frame = torch.tensor(
        [
            [[0, 255], [128, 64]],
            [[10, 20], [30, 40]],
            [[250, 240], [230, 220]],
        ],
        dtype=torch.float32,
    )

    rgb = _frame_chw_to_rgb(frame)

    assert rgb.shape == (2, 2, 3)
    assert rgb[0, 1].tolist() == [255, 20, 240]


def test_flatten_equipment_points_accepts_segment_layout():
    points = np.arange(4 * 2 * 3, dtype=np.float32).reshape(4, 2, 3)

    flat = _flatten_equipment_points(points)

    assert flat.shape == (8, 3)
    assert flat[0].tolist() == [0.0, 1.0, 2.0]
    assert flat[1].tolist() == [6.0, 7.0, 8.0]
    assert flat[4].tolist() == [3.0, 4.0, 5.0]
    assert flat[-1].tolist() == [21.0, 22.0, 23.0]


def test_select_time_index_rejects_out_of_range_value():
    assert _select_time_index(time_index=-1, sequence_len=4) == 3
    assert _select_time_index(time_index=2, sequence_len=4) == 2


def test_xz_limits_use_equal_scale_for_projection():
    points = np.array([[0.0, 10.0, 0.0], [2.0, -5.0, 1.0]], dtype=np.float32)

    x_lim, z_lim = _xz_limits(points, margin=0.0)

    assert x_lim == (0.0, 2.0)
    assert z_lim == (-0.5, 1.5)


def test_project_points_supports_projection_and_flips():
    points = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)

    projected = _project_points(points, projection="xy", flip_horizontal=True)

    assert projected.tolist() == [[-1.0, 2.0]]
    assert _project_points(points, projection="yz", flip_vertical=True).tolist() == [[2.0, -3.0]]


def test_draw_keypoint_panels_adds_three_axes_per_row():
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(6, 4))
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    human = np.zeros((15, 3), dtype=np.float32)
    equip = np.zeros((8, 3), dtype=np.float32)

    _draw_keypoint_panels(fig, 0, 3, frame, human, equip, projection="xy")

    assert len(fig.axes) == 3
    plt.close(fig)


def test_draw_keypoint_panels_can_overlay_gt_equipment():
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(6, 4))
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    human = np.zeros((15, 3), dtype=np.float32)
    pred = np.zeros((8, 3), dtype=np.float32)
    gt = np.ones((8, 3), dtype=np.float32)

    _draw_keypoint_panels(fig, 0, 1, frame, human, pred, projection="xy", gt_equipment=gt)

    assert len(fig.axes) == 3
    legend_labels = [text.get_text() for text in fig.axes[-1].get_legend().get_texts()]
    assert any("GT" in label for label in legend_labels)
    plt.close(fig)
