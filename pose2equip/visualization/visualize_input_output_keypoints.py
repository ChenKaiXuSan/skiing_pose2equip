#!/usr/bin/env python3
"""Visualize one frame, input human keypoints, and model output keypoints."""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

from pose2equip.data_index import load_fold_dataset_idx_from_fold_json
from pose2equip.dataloader.data_loader import UnityDataModule
from pose2equip.map_config import FILTER_SKELETON_CONNECTIONS, OBJ_MAPPING


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


def _register_omegaconf_resolvers() -> None:
    OmegaConf.register_new_resolver(
        "now", lambda fmt: datetime.now().strftime(fmt), replace=True
    )


def _extract_float_token(token: str | None) -> float | None:
    if token is None:
        return None
    try:
        return float(token)
    except ValueError:
        return None


def _parse_ckpt_name(name: str) -> Tuple[int, float] | None:
    match = re.match(r"^(\d+)-([^\-]+)(?:-([^\-]+))?\.ckpt$", name)
    if match is None:
        return None
    epoch = int(match.group(1))
    metric = _extract_float_token(match.group(3)) or _extract_float_token(match.group(2))
    if metric is None:
        return None
    return epoch, metric


def _select_best_ckpt(root: Path) -> Path:
    if root.is_file():
        return root
    ckpt_dir = root / "checkpoints" if (root / "checkpoints").exists() else root
    all_ckpts = sorted(ckpt_dir.rglob("*.ckpt"))
    if not all_ckpts:
        raise FileNotFoundError(f"No checkpoint found under {root}")

    candidates = [p for p in all_ckpts if not p.name.startswith("last")]
    parsed: List[Tuple[Path, int, float]] = []
    for ckpt in candidates:
        rec = _parse_ckpt_name(ckpt.name)
        if rec is not None:
            epoch, metric = rec
            parsed.append((ckpt, epoch, metric))
    if parsed:
        parsed.sort(key=lambda item: (item[2], -item[1]))
        return parsed[0][0]

    for name in ("last.ckpt", "last-v1.ckpt"):
        matches = [p for p in all_ckpts if p.name == name]
        if matches:
            return max(matches, key=lambda p: p.stat().st_mtime)
    return max(all_ckpts, key=lambda p: p.stat().st_mtime)


def _trainer_class_for_backbone(backbone: str):
    if backbone == "pose2equip":
        from pose2equip.trainer.train_pose2equip import Pose2EquipTrainer

        return Pose2EquipTrainer
    if backbone == "stgcn":
        from pose2equip.trainer.train_stgcn import Pose2Equip_STGCN_Trainer

        return Pose2Equip_STGCN_Trainer
    if backbone in {"mlp", "normalized_anchor_mlp", "local_mlp", "normalized_mlp", "tcn", "skeleton_transformer", "stgcn_query"}:
        from pose2equip.trainer.train_skeleton_backbone import SkeletonBackboneTrainer

        return SkeletonBackboneTrainer
    raise ValueError(
        f"Unsupported model.backbone={backbone!r}; expected pose2equip, stgcn, "
        "mlp, normalized_anchor_mlp, tcn, skeleton_transformer, or stgcn_query."
    )


def _load_lit_module(cfg: Any, ckpt_path: Path, device: torch.device):
    trainer_cls = _trainer_class_for_backbone(str(cfg.model.backbone))
    lit_module = trainer_cls(cfg)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt)
    lit_module.load_state_dict(state_dict, strict=True)
    lit_module.eval()
    lit_module.to(device)
    return lit_module


def _load_config(config_path: Path, overrides: Iterable[str]) -> Any:
    _register_omegaconf_resolvers()
    cfg = OmegaConf.load(config_path)
    override_cfg = OmegaConf.from_dotlist(list(overrides))
    cfg = OmegaConf.merge(cfg, override_cfg)
    cfg.data.load_frames = True
    cfg.data.load_3d_kpt = True
    cfg.data.load_2d_kpt = bool(getattr(cfg.data, "load_2d_kpt", False))
    cfg.data.num_workers = 0
    cfg.data.batch_size = 1
    return cfg


def _dataloader_for_split(data_module: UnityDataModule, split: str):
    if split == "train":
        return data_module.train_dataloader()
    if split == "val":
        return data_module.val_dataloader()
    if split == "test":
        return data_module.test_dataloader()
    raise ValueError(f"Unknown split={split!r}; expected train, val, or test.")


def _move_batch_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _move_batch_to_device(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [_move_batch_to_device(v, device) for v in value]
    return value


def _batch_at(loader, sample_index: int) -> Dict[str, Any]:
    if sample_index < 0:
        raise ValueError("--sample-index must be >= 0")
    for idx, batch in enumerate(loader):
        if idx == sample_index:
            return batch
    raise IndexError(f"sample-index {sample_index} is out of range for this split.")


def _select_time_index(time_index: int, sequence_len: int) -> int:
    if sequence_len <= 0:
        raise ValueError("sequence_len must be positive")
    resolved = sequence_len + time_index if time_index < 0 else time_index
    if resolved < 0 or resolved >= sequence_len:
        raise IndexError(
            f"time-index {time_index} resolved to {resolved}, but sequence length is {sequence_len}"
        )
    return resolved


def _frame_chw_to_rgb(frame_chw: torch.Tensor) -> np.ndarray:
    frame = frame_chw.detach().cpu().float()
    if frame.ndim != 3 or frame.shape[0] != 3:
        raise ValueError(f"Expected frame shape [3,H,W], got {tuple(frame.shape)}")

    if float(frame.min()) < -0.05 or float(frame.max()) <= 5.0:
        frame = frame * IMAGENET_STD + IMAGENET_MEAN
        frame = frame.clamp(0.0, 1.0) * 255.0
    else:
        frame = frame.clamp(0.0, 255.0)
    return frame.byte().permute(1, 2, 0).numpy()


def _flatten_equipment_points(points: np.ndarray | torch.Tensor) -> np.ndarray:
    arr = points.detach().cpu().numpy() if isinstance(points, torch.Tensor) else np.asarray(points)
    arr = arr.astype(np.float32, copy=False)
    if arr.shape == (4, 2, 3):
        # Trainer target layout is [4 point-slots, 2 modalities(ski,pole), 3 xyz].
        # Visualization expects [4 ski points, 4 pole points, 3 xyz].
        arr = np.concatenate([arr[:, 0, :], arr[:, 1, :]], axis=0)
    elif arr.ndim == 3 and arr.shape[-2:] == (2, 3):
        arr = np.concatenate([arr[:, 0, :], arr[:, 1, :]], axis=0)
    if arr.shape != (8, 3):
        raise ValueError(f"Expected equipment points shape [8,3] or [4,2,3], got {arr.shape}")
    return arr


PROJECTION_AXES = {
    "xy": (0, 1, "X", "Y"),
    "xz": (0, 2, "X", "Z"),
    "yz": (1, 2, "Y", "Z"),
}


def _projection_axes(projection: str) -> Tuple[int, int, str, str]:
    try:
        return PROJECTION_AXES[projection]
    except KeyError as exc:
        raise ValueError(f"Unknown projection={projection!r}; expected one of {sorted(PROJECTION_AXES)}") from exc


def _project_points(
    points: np.ndarray,
    projection: str = "xy",
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected points shape [N,3], got {arr.shape}")
    dim_x, dim_y, _, _ = _projection_axes(projection)
    projected = arr[:, [dim_x, dim_y]].copy()
    if flip_horizontal:
        projected[:, 0] *= -1.0
    if flip_vertical:
        projected[:, 1] *= -1.0
    return projected


def _projection_limits(
    points: np.ndarray,
    projection: str = "xy",
    margin: float = 0.12,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    projected = _project_points(points, projection, flip_horizontal, flip_vertical)
    x_min, x_max = float(projected[:, 0].min()), float(projected[:, 0].max())
    y_min, y_max = float(projected[:, 1].min()), float(projected[:, 1].max())
    span = max(x_max - x_min, y_max - y_min)
    if span <= 0:
        span = 1.0
    pad = span * margin
    x_center = (x_min + x_max) * 0.5
    y_center = (y_min + y_max) * 0.5
    half = span * 0.5 + pad
    return (x_center - half, x_center + half), (y_center - half, y_center + half)


def _xz_limits(points: np.ndarray, margin: float = 0.12) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    return _projection_limits(points, projection="xz", margin=margin)


def _set_equal_projection_axes(
    ax,
    points: np.ndarray,
    projection: str,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
) -> None:
    x_lim, y_lim = _projection_limits(
        points,
        projection=projection,
        flip_horizontal=flip_horizontal,
        flip_vertical=flip_vertical,
    )
    ax.set_xlim(*x_lim)
    ax.set_ylim(*y_lim)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="0.9", linewidth=0.8)


def _draw_human_keypoints_projection(
    ax,
    human_3d: np.ndarray,
    projection: str,
    color: str = "tab:blue",
    alpha: float = 1.0,
    label_indices: bool = True,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
) -> None:
    pts = _project_points(human_3d, projection, flip_horizontal, flip_vertical)
    ax.scatter(pts[:, 0], pts[:, 1], s=22, c=color, alpha=alpha)
    for i, j in FILTER_SKELETON_CONNECTIONS:
        if i < pts.shape[0] and j < pts.shape[0]:
            ax.plot(
                [pts[i, 0], pts[j, 0]],
                [pts[i, 1], pts[j, 1]],
                color=color,
                linewidth=1.4,
                alpha=alpha,
            )
    if not label_indices:
        return
    for idx, point in enumerate(pts):
        ax.text(float(point[0]), float(point[1]), str(idx), fontsize=7, color=color, alpha=alpha)


def _draw_equipment_keypoints_projection(
    ax,
    equip_3d: np.ndarray,
    projection: str,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
    label_prefix: str = "pred",
    ski_color: str = "crimson",
    pole_color: str = "goldenrod",
    marker: str = "o",
    linestyle: str = "-",
    alpha: float = 1.0,
    label_points: bool = True,
) -> None:
    pts = _project_points(equip_3d, projection, flip_horizontal, flip_vertical)
    ski = pts[:4]
    pole = pts[4:]
    ax.scatter(
        ski[:, 0],
        ski[:, 1],
        s=32,
        c=ski_color,
        marker=marker,
        alpha=alpha,
        label=f"{label_prefix} ski",
    )
    ax.scatter(
        pole[:, 0],
        pole[:, 1],
        s=32,
        c=pole_color,
        marker=marker,
        alpha=alpha,
        label=f"{label_prefix} pole",
    )
    for start, end, color in ((0, 1, ski_color), (2, 3, ski_color), (4, 5, pole_color), (6, 7, pole_color)):
        ax.plot(
            [pts[start, 0], pts[end, 0]],
            [pts[start, 1], pts[end, 1]],
            color=color,
            linewidth=2.0,
            linestyle=linestyle,
            alpha=alpha,
        )
    if label_points:
        for idx, point in enumerate(pts):
            name = OBJ_MAPPING.get(idx, f"pt{idx}")
            ax.text(
                float(point[0]),
                float(point[1]),
                f"{idx}:{name}",
                fontsize=7,
                color=ski_color if idx < 4 else pole_color,
                alpha=alpha,
            )
    ax.legend(loc="upper right")


def _draw_keypoint_panels(
    fig,
    row: int,
    nrows: int,
    frame_rgb: np.ndarray,
    input_human: np.ndarray,
    pred_equipment: np.ndarray,
    projection: str,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
    gt_equipment: np.ndarray | None = None,
) -> None:
    ref_parts = [input_human, pred_equipment]
    if gt_equipment is not None:
        ref_parts.append(gt_equipment)
    xyz_ref = np.concatenate(ref_parts, axis=0)
    _, _, x_label, y_label = _projection_axes(projection)

    ax_frame = fig.add_subplot(nrows, 3, row * 3 + 1)
    ax_frame.imshow(frame_rgb)
    ax_frame.set_title("frame" if row == 0 else "")
    ax_frame.axis("off")

    ax_input = fig.add_subplot(nrows, 3, row * 3 + 2)
    _draw_human_keypoints_projection(
        ax_input,
        input_human,
        projection=projection,
        flip_horizontal=flip_horizontal,
        flip_vertical=flip_vertical,
    )
    _set_equal_projection_axes(
        ax_input,
        xyz_ref,
        projection=projection,
        flip_horizontal=flip_horizontal,
        flip_vertical=flip_vertical,
    )
    ax_input.set_title(f"input human kpt ({projection.upper()})")
    ax_input.set_xlabel(x_label)
    ax_input.set_ylabel(y_label)

    ax_pred = fig.add_subplot(nrows, 3, row * 3 + 3)
    _draw_human_keypoints_projection(
        ax_pred,
        input_human,
        projection=projection,
        color="0.65",
        alpha=0.45,
        label_indices=False,
        flip_horizontal=flip_horizontal,
        flip_vertical=flip_vertical,
    )
    if gt_equipment is not None:
        _draw_equipment_keypoints_projection(
            ax_pred,
            gt_equipment,
            projection=projection,
            flip_horizontal=flip_horizontal,
            flip_vertical=flip_vertical,
            label_prefix="GT",
            ski_color="royalblue",
            pole_color="seagreen",
            marker="x",
            linestyle="--",
            alpha=0.85,
            label_points=False,
        )
    _draw_equipment_keypoints_projection(
        ax_pred,
        pred_equipment,
        projection=projection,
        flip_horizontal=flip_horizontal,
        flip_vertical=flip_vertical,
        label_prefix="pred",
    )
    _set_equal_projection_axes(
        ax_pred,
        xyz_ref,
        projection=projection,
        flip_horizontal=flip_horizontal,
        flip_vertical=flip_vertical,
    )
    title = "pred vs GT equipment kpt" if gt_equipment is not None else "model output equipment kpt"
    ax_pred.set_title(f"{title} ({projection.upper()})")
    ax_pred.set_xlabel(x_label)
    ax_pred.set_ylabel(y_label)


def _render_triptych(
    frame_rgb: np.ndarray,
    input_human: np.ndarray,
    pred_equipment: np.ndarray,
    title: str,
    out_path: Path,
    projection: str = "xy",
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
    gt_equipment: np.ndarray | None = None,
) -> None:
    fig = plt.figure(figsize=(18, 6))
    _draw_keypoint_panels(
        fig,
        row=0,
        nrows=1,
        frame_rgb=frame_rgb,
        input_human=input_human,
        pred_equipment=pred_equipment,
        projection=projection,
        flip_horizontal=flip_horizontal,
        flip_vertical=flip_vertical,
        gt_equipment=gt_equipment,
    )
    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _render_three_views(
    frame_rgb: np.ndarray,
    input_human: np.ndarray,
    pred_equipment: np.ndarray,
    title: str,
    out_path: Path,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
    gt_equipment: np.ndarray | None = None,
) -> None:
    projections = ("xy", "xz", "yz")
    fig = plt.figure(figsize=(18, 15))
    for row, projection in enumerate(projections):
        _draw_keypoint_panels(
            fig,
            row=row,
            nrows=len(projections),
            frame_rgb=frame_rgb,
            input_human=input_human,
            pred_equipment=pred_equipment,
            projection=projection,
            flip_horizontal=flip_horizontal,
            flip_vertical=flip_vertical,
            gt_equipment=gt_equipment,
        )
    fig.suptitle(f"{title} | three views")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _default_output_path(args: argparse.Namespace, cfg: Any, ckpt_path: Path) -> Path:
    if args.output is not None:
        return args.output
    base = args.run_dir if args.run_dir is not None else ckpt_path.parent.parent.parent
    stem = f"{args.split}_sample{args.sample_index:04d}_t{args.time_index}"
    return Path(base) / "visualizations" / f"{stem}_frame_input_pred.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Save a 3-panel visualization: left RGB frame, middle input human 3D "
            "keypoints, right model-predicted equipment keypoints."
        )
    )
    parser.add_argument("--config", type=Path, default=Path("configs/pose2equip.yaml"))
    parser.add_argument("--ckpt", type=Path, default=None, help="Checkpoint file.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Training run directory; the best checkpoint is selected automatically.",
    )
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--time-index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--projection",
        choices=sorted(PROJECTION_AXES),
        default="xy",
        help="2D projection for keypoint panels. xy is usually the most readable front view.",
    )
    parser.add_argument("--flip-horizontal", action="store_true")
    parser.add_argument("--flip-vertical", action="store_true")
    parser.add_argument(
        "--three-views",
        action="store_true",
        help="Also save an XY/XZ/YZ three-view keypoint figure next to the main output.",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="OmegaConf dotlist overrides, e.g. model.backbone=pose2equip data.human_3d_source=sam3d",
    )
    args = parser.parse_args()
    if args.ckpt is None and args.run_dir is None:
        parser.error("one of --ckpt or --run-dir is required")
    return args


def main() -> None:
    args = parse_args()
    cfg = _load_config(args.config, args.overrides)
    if args.fold is not None:
        cfg.train.fold = args.fold
    fold = int(cfg.train.fold)

    ckpt_path = _select_best_ckpt(args.ckpt or args.run_dir)
    dataset_idx = load_fold_dataset_idx_from_fold_json(cfg, fold=fold)
    data_module = UnityDataModule(cfg, dataset_idx)
    data_module.setup("fit")
    batch_cpu = _batch_at(_dataloader_for_split(data_module, args.split), args.sample_index)

    device = torch.device(args.device)
    lit_module = _load_lit_module(cfg, ckpt_path, device)
    batch = _move_batch_to_device(batch_cpu, device)

    with torch.no_grad():
        human_frame = lit_module._extract_human_frame(batch)
        human_3d = lit_module._select_human_3d(batch)
        out = lit_module.forward_model(human_3d=human_3d, human_frame=human_frame)
        pred_obj = lit_module._restore_anchor_offsets(out["object_3d"], human_3d)
        gt = batch["kpt3d_gt"]
        object_gt = lit_module._build_object_gt(
            pole_gt=gt["pole"].float(),
            ski_gt=gt["ski"].float(),
        )

    seq_len = int(human_3d.shape[1])
    t = _select_time_index(args.time_index, seq_len)
    frame_rgb = _frame_chw_to_rgb(batch_cpu["frames"]["cam1"][0, :, t])
    input_human = human_3d[0, t].detach().cpu().numpy().astype(np.float32)
    pred_equipment = _flatten_equipment_points(pred_obj[0, t])
    gt_equipment = _flatten_equipment_points(object_gt[0, t])

    meta = batch_cpu.get("meta", {})
    person = meta.get("person_id", ["unknown"])[0] if isinstance(meta, dict) else "unknown"
    action = meta.get("action_id", ["unknown"])[0] if isinstance(meta, dict) else "unknown"
    frame_indices = batch_cpu.get("frame_indices")
    raw_frame_idx = int(frame_indices[0, t]) if isinstance(frame_indices, torch.Tensor) else t
    title = (
        f"{Path(ckpt_path).name} | {args.split} sample={args.sample_index} "
        f"t={t} frame={raw_frame_idx} | {person}/{action}"
    )

    out_path = _default_output_path(args, cfg, ckpt_path)
    _render_triptych(
        frame_rgb,
        input_human,
        pred_equipment,
        title,
        out_path,
        projection=args.projection,
        flip_horizontal=args.flip_horizontal,
        flip_vertical=args.flip_vertical,
        gt_equipment=gt_equipment,
    )
    print(f"Saved visualization: {out_path}")
    if args.three_views:
        three_view_path = out_path.with_name(f"{out_path.stem}_three_views{out_path.suffix}")
        _render_three_views(
            frame_rgb,
            input_human,
            pred_equipment,
            title,
            three_view_path,
            flip_horizontal=args.flip_horizontal,
            flip_vertical=args.flip_vertical,
            gt_equipment=gt_equipment,
        )
        print(f"Saved three-view visualization: {three_view_path}")


if __name__ == "__main__":
    main()
