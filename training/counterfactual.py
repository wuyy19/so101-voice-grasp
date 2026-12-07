"""同一干净首帧的目标框对照，以及按轨迹等权的动作误差评估。均在 CPU 上运行。"""

from collections import defaultdict
from math import isfinite

import numpy as np

from so101_grasp.conditioning import pixel_box, ref_with_box


def _box(coords, size):
    try:
        return pixel_box(coords, size)
    except (ValueError, TypeError):
        return None


def _bounds_overlap(a, b):
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def make_counterfactual(
    front0,
    bbox_xyxy,
    *,
    target_color=None,
    other_boxes=None,
    coord_size=None,
    line_width=3,
):
    """从同一场景已定位的其它物体中选一个，画出正确/替换框。

    other_boxes 是 {其它实物ID或颜色: xyxy}，来自同帧检测或人工标注。
    所有坐标都是原图闭区间像素。只接受互不重叠的目标，缺少其它实物时返回 None。
    """
    if not other_boxes:
        return None
    rgb = np.asarray(front0)
    size = tuple(coord_size) if coord_size is not None else (rgb.shape[1], rgb.shape[0])
    original = _box(bbox_xyxy, size)
    if original is None:
        return None
    x0, y0, x1, y1 = original
    candidates = []
    for name, coords in other_boxes.items():
        alt = _box(coords, size)
        if name == target_color or alt is None or _bounds_overlap(original, alt):
            continue
        # 同一帧不同侧的物体更容易区分动作。距离相同时按名称确定顺序。
        distance = ((alt[0] + alt[2] - x0 - x1) / size[0]) ** 2
        distance += ((alt[1] + alt[3] - y0 - y1) / size[1]) ** 2
        candidates.append((distance, str(name), alt))
    if not candidates:
        return None
    _, chosen, alt = max(candidates)
    return {
        "image": ref_with_box(rgb, alt, coord_size=size, line_width=line_width),
        "correct_image": ref_with_box(
            rgb, original, coord_size=size, line_width=line_width
        ),
        "bbox_xyxy": list(alt),
        "color": chosen,
        "original_color": target_color,
    }


def _as_array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _window_stats(record):
    """只评价真实未来排定的动作，并显式验证每个域使用的关节尺度。"""
    target = _as_array(record["target"])
    pred = _as_array(record["prediction"])
    scale = _as_array(record["scale"])
    if target.ndim != 2 or target.shape[1] != 6 or target.shape != pred.shape:
        raise ValueError("target 和 prediction 均应为 [T,6]。")
    if scale.shape != (6,) or not (np.isfinite(scale) & (scale > 0)).all():
        raise ValueError("scale 必须是与该来源原始单位对应的六个正数。")
    mask = np.asarray(record.get("valid", np.ones(len(target), dtype=bool)))
    if mask.shape != (len(target),) or mask.dtype != np.bool_ or not mask.any():
        raise ValueError("valid 必须为非空的逐步布尔掩码。")
    target, pred = target[mask], pred[mask]
    if not np.isfinite(target).all() or not np.isfinite(pred).all():
        raise ValueError("目标或预测中含非有限数据。")
    error = np.abs(target - pred) / scale
    stats = {
        "mae": float(error.mean()),
        "first_step_mae": float(error[0].mean()),
        "per_joint_mae": error.mean(axis=0),
    }
    wrong = record.get("wrong_prediction")
    if wrong is not None:
        wrong = _as_array(wrong)
        if wrong.shape != (len(mask), 6) or not np.isfinite(wrong[mask]).all():
            raise ValueError("替换框预测与原始动作维度不匹配或含非有限数。")
        wrong = wrong[mask]
        wrong_err = (np.abs(wrong - target) / scale).mean()
        delta = float(wrong_err - error.mean())
        stats.update(
            paired_correct_mae=stats["mae"],
            paired_wrong_mae=float(wrong_err),
            paired_delta=delta,
            paired_change=float((np.abs(wrong - pred) / scale).mean()),
            paired_win=float(delta > 0),
            paired_tie=float(delta == 0),
        )
    return stats


def _average(entries, key):
    values = [entry[key] for entry in entries if key in entry]
    if not values:
        return None
    arr = np.asarray(values).mean(axis=0)
    return arr.tolist() if arr.ndim else float(arr)


def _summarize(episodes):
    keys = (
        "mae",
        "first_step_mae",
        "per_joint_mae",
        "paired_correct_mae",
        "paired_wrong_mae",
        "paired_delta",
        "paired_change",
        "paired_win",
        "paired_tie",
    )
    means = []
    for anchors in episodes:
        means.append(
            {
                key: result
                for key in keys
                if (result := _average(anchors, key)) is not None
            }
        )
    deltas = [m["paired_delta"] for m in means if "paired_delta" in m]
    summary = {key: _average(means, key) for key in keys}
    summary.update(
        episodes=len(means),
        windows=sum(len(e) for e in episodes),
        paired_episodes=len(deltas),
        paired_windows=sum("paired_delta" in row for e in episodes for row in e),
        paired_episode_win=float(np.mean(np.asarray(deltas) > 0)) if deltas else None,
    )
    if len(deltas) >= 2:
        rng = np.random.default_rng(0)
        resampled = rng.choice(deltas, (2000, len(deltas)), replace=True).mean(axis=1)
        summary["paired_delta_episode_bootstrap_95"] = np.quantile(
            resampled, [0.025, 0.975]
        ).tolist()
    else:
        summary["paired_delta_episode_bootstrap_95"] = None
    return summary


def evaluate_predictions(records):
    """聚合固定噪声、同观测、仅更换参考框的离线预测。

    每条 record 包含 source, episode, frame, target[T,6], prediction[T,6], scale[6]；
    可带 valid[T] 和 wrong_prediction[T,6]。未配对样本只计入普通动作误差。
    每来源每轨迹等权；all 汇总按轨迹等权，检查不同域差异应看 by_source。
    paired_delta = 替换框误差 - 正确框误差，越大表示正确框更符合已录实际动作。
    """
    grouped = defaultdict(dict)
    seen = set()
    for record in records:
        source, episode, frame = (
            str(record["source"]),
            str(record["episode"]),
            int(record["frame"]),
        )
        anchor = (source, episode, frame)
        if anchor in seen:
            raise ValueError(f"评估锚点重复：{anchor}")
        seen.add(anchor)
        grouped[source].setdefault(episode, []).append(_window_stats(record))
    if not grouped:
        raise ValueError("没有评估样本。")
    by_source = {
        domain: _summarize(list(episodes.values()))
        for domain, episodes in sorted(grouped.items())
    }
    combined = _summarize([v for domain in grouped.values() for v in domain.values()])
    assert isfinite(combined["mae"])
    return {"all": combined, "by_source": by_source}
