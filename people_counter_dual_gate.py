import argparse
import csv
import json
import os
import queue
from contextlib import redirect_stdout
from datetime import datetime
import math
import platform
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.ops import nms
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import ImageTk

MAX_OCCLUSION_GAP_FRAMES = 180
RECENT_CROSSING_WINDOW_FRAMES = 5
PENDING_CROSSING_TIMEOUT_SECONDS = 10
STATIONARY_ALARM_SECONDS = 30
STATIONARY_TRACK_GAP_SECONDS = 3
STATIONARY_MOVEMENT_TOLERANCE = 30
LINE_DRAG_MARGIN = 30
LINE_OUTLINE_WIDTH = 8
LINE_WIDTH = 4
MIN_LINE_GAP = 30
MIN_GATE_LENGTH = 20
ZONE_CONFIRM_FRAMES = 3


def bundled_resource_path(filename):
    bundle_dir = getattr(sys, "_MEIPASS", None)
    base_dir = Path(bundle_dir) if bundle_dir else Path(__file__).resolve().parent
    return base_dir / filename


def gate_assist_crop(frame, left_line, right_line):
    margin = max(128, round((right_line - left_line) * 1.1))
    left = max(0, left_line - margin)
    right = min(frame.shape[1], right_line + margin)
    return frame[:, left:right], left


def region_assist_crop(frame, region, padding=0.5):
    xs = [point[0] for point in region]
    ys = [point[1] for point in region]
    if not xs or not ys:
        raise ValueError("区域为空，无法执行区域辅助识别")
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    margin_x = max(96, round(width * padding))
    margin_y = max(96, round(height * padding))
    left = max(0, min(xs) - margin_x)
    right = min(frame.shape[1], max(xs) + margin_x)
    top = max(0, min(ys) - margin_y)
    bottom = min(frame.shape[0], max(ys) + margin_y)
    return frame[top:bottom, left:right], left, top


def merge_gate_assist_detections(result, crop_result, left, crop_width, iou):
    full_boxes = result.boxes.data
    crop_boxes = crop_result.boxes.data.clone().to(full_boxes.device)
    if len(crop_boxes):
        valid = (
            ((crop_boxes[:, 0] > 4) | (left == 0))
            & (
                (crop_boxes[:, 2] < crop_width - 4)
                | (left + crop_width == result.orig_shape[1])
            )
        )
        crop_boxes = crop_boxes[valid]
        crop_boxes[:, (0, 2)] += left
    combined = torch.cat((full_boxes, crop_boxes), dim=0)
    if len(combined):
        combined = combined[nms(combined[:, :4], combined[:, 4], iou)]
    result.update(boxes=combined)


def add_gate_assist(model, assist_model, source, conf, iou, imgsz):
    def merge_before_tracking(predictor):
        if source.left_line is None or source.right_line is None:
            raise RuntimeError(f"{source.name}: 门线未设置，无法启用区域辅助识别")
        for result in predictor.results:
            crop, left = gate_assist_crop(
                result.orig_img, source.left_line, source.right_line
            )
            crop_results = assist_model.predict(
                crop, classes=[0], conf=conf, iou=iou, imgsz=imgsz,
                device=predictor.args.device, verbose=False,
            )
            if len(crop_results) != 1 or crop_results[0].boxes is None:
                raise RuntimeError(f"{source.name}: 区域辅助识别未返回检测结果")
            merge_gate_assist_detections(
                result, crop_results[0], left, crop.shape[1], iou
            )

    model.add_callback("on_predict_postprocess_end", merge_before_tracking)


@dataclass
class SourceState:
    name: str
    window_name: str
    capture: cv2.VideoCapture
    boat_name: str = "未命名船只"
    model: YOLO | None = None
    byte_tracker: BYTETracker | None = None
    imgsz: int = 1280
    detail_assist: bool = False
    left_line: int | None = None
    right_line: int | None = None
    fps: float = 50.0
    frame_width: int | None = None
    frame_height: int | None = None
    dragging_line: str | None = None
    setup_message: str = ""
    window_created: bool = False
    video_files: list = field(default_factory=list)
    video_index: int = 0
    last_center_x: dict = field(default_factory=dict)
    last_track_boxes: dict = field(default_factory=dict)
    track_history: dict = field(default_factory=dict)
    pending_directions: dict = field(default_factory=dict)
    counted_track_directions: set = field(default_factory=set)
    recent_crossings: list = field(default_factory=list)
    recent_gate_starts: list = field(default_factory=list)
    nested_track_pairs: dict = field(default_factory=dict)
    separated_track_pairs: dict = field(default_factory=dict)
    visible_track_boxes: dict = field(default_factory=dict)
    visible_tracks_frame: int = -1
    stationary_tracks: dict = field(default_factory=dict)
    stationary_alerted_ids: set = field(default_factory=set)
    left_gate_y: tuple[int, int] | None = None
    right_gate_y: tuple[int, int] | None = None
    gate_setup_target: str | None = None
    gate_click_points: dict = field(
        default_factory=lambda: {"left": [], "right": []}
    )
    frame_index: int = 0
    debug_frame_context: str = ""
    entry_direction: str = "left-to-right"
    count_in: int = 0
    count_out: int = 0
    counting_mode: str = "gates"
    region: list[tuple[int, int]] = field(default_factory=list)
    region_click_points: list[tuple[int, int]] = field(default_factory=list)
    region_states: dict[int, bool] = field(default_factory=dict)
    region_eligible_tracks: set[int] = field(default_factory=set)
    region_counted_tracks: set[int] = field(default_factory=set)
    region_candidates: dict[int, list] = field(default_factory=dict)
    region_recent_events: list = field(default_factory=list)
    region_track_history: dict[int, list[tuple[int, int]]] = field(
        default_factory=dict
    )
    zone_last_seen: dict[int, int] = field(default_factory=dict)
    source_config: dict = field(default_factory=dict)
    weights_path: Path | None = None
    visible: bool = True
    active: bool = True
    last_reconnect_at: float = 0.0


def seconds_to_frames(source, seconds):
    return max(1, round(source.fps * seconds))


def boxes_represent_same_person(first, second):
    fx1, fy1, fx2, fy2 = first
    sx1, sy1, sx2, sy2 = second
    first_area = max(0, fx2 - fx1) * max(0, fy2 - fy1)
    second_area = max(0, sx2 - sx1) * max(0, sy2 - sy1)
    if first_area <= 0 or second_area <= 0:
        return False
    intersection = max(
        0, min(fx2, sx2) - max(fx1, sx1)
    ) * max(0, min(fy2, sy2) - max(fy1, sy1))
    if intersection / min(first_area, second_area) >= 0.35:
        return True
    first_center = ((fx1 + fx2) / 2, (fy1 + fy2) / 2)
    second_center = ((sx1 + sx2) / 2, (sy1 + sy2) / 2)
    horizontal_limit = max(
        45, min(fx2 - fx1, sx2 - sx1) * 0.45
    )
    vertical_limit = max(
        45, min(fy2 - fy1, sy2 - sy1) * 0.25
    )
    return (
        abs(first_center[0] - second_center[0]) <= horizontal_limit
        and abs(first_center[1] - second_center[1]) <= vertical_limit
    )


def boxes_overlap_sufficiently(first, second):
    fx1, fy1, fx2, fy2 = first
    sx1, sy1, sx2, sy2 = second
    first_area = max(0, fx2 - fx1) * max(0, fy2 - fy1)
    second_area = max(0, sx2 - sx1) * max(0, sy2 - sy1)
    if first_area <= 0 or second_area <= 0:
        return False
    intersection = max(
        0, min(fx2, sx2) - max(fx1, sx1)
    ) * max(0, min(fy2, sy2) - max(fy1, sy1))
    return intersection / min(first_area, second_area) >= 0.35


def make_debug_frame_context(source):
    wall_time = datetime.now().astimezone().isoformat(timespec="milliseconds")
    if not source.video_files:
        return f"处理时间={wall_time} 帧={source.frame_index} 视频位置=不适用（实时源）"

    video_name = source.video_files[source.video_index].name
    frame_position = source.capture.get(cv2.CAP_PROP_POS_FRAMES)
    if math.isfinite(frame_position) and frame_position >= 1:
        video_frame = str(int(frame_position) - 1)
    else:
        video_frame = "不可用"

    position_ms = source.capture.get(cv2.CAP_PROP_POS_MSEC)
    if math.isfinite(position_ms) and position_ms >= 0:
        milliseconds = round(position_ms)
        hours, milliseconds = divmod(milliseconds, 3_600_000)
        minutes, milliseconds = divmod(milliseconds, 60_000)
        seconds, milliseconds = divmod(milliseconds, 1_000)
        video_position = f"{hours:02}:{minutes:02}:{seconds:02}.{milliseconds:03}"
    else:
        video_position = "不可用"

    return (
        f"处理时间={wall_time} 视频文件={video_name} "
        f"文件帧号（从0开始）={video_frame} "
        f"解码器报告视频位置={video_position} 帧={source.frame_index}"
    )


def log_debug_track_boxes(source, ids, coordinates):
    tracks = []
    for track_id, box in zip(ids, coordinates):
        x1, y1, x2, y2 = map(int, box)
        tracks.append(f"ID:{track_id}框=({x1},{y1},{x2},{y2})")
    if tracks:
        print(
            f"\n[逐帧跟踪] {source.name} {source.debug_frame_context} "
            + " ".join(tracks)
        )


def update_nested_track_pairs(source, ids, coordinates):
    tracks = [(track_id, tuple(map(int, box))) for track_id, box in zip(ids, coordinates)]
    source.visible_track_boxes = dict(tracks)
    source.visible_tracks_frame = source.frame_index
    previous_pairs = source.nested_track_pairs
    visible_ids = {track_id for track_id, _ in tracks}
    pending_timeout = seconds_to_frames(source, PENDING_CROSSING_TIMEOUT_SECONDS)
    source.separated_track_pairs = {
        pair: last_frame
        for pair, last_frame in source.separated_track_pairs.items()
        if source.frame_index - last_frame <= pending_timeout
        and any(track_id in source.pending_directions for track_id in pair)
    }
    current_pairs = {
        pair: (count, last_frame)
        for pair, (count, last_frame) in previous_pairs.items()
        if count >= 3
        and source.frame_index - last_frame
        <= (
            pending_timeout
            if any(track_id in source.pending_directions for track_id in pair)
            else 10
        )
        and not all(track_id in visible_ids for track_id in pair)
    }
    for index, (first_id, first_box) in enumerate(tracks):
        for second_id, second_box in tracks[index + 1:]:
            if first_id in source.pending_directions or second_id in source.pending_directions:
                padding = max(
                    20,
                    min(first_box[2] - first_box[0], second_box[2] - second_box[0]) * 0.15,
                )
                if (
                    first_box[2] + padding < second_box[0]
                    or second_box[2] + padding < first_box[0]
                ):
                    source.separated_track_pairs[tuple(sorted((first_id, second_id)))] = (
                        source.frame_index
                    )
            first_width = first_box[2] - first_box[0]
            first_height = first_box[3] - first_box[1]
            second_width = second_box[2] - second_box[0]
            second_height = second_box[3] - second_box[1]
            first_area = first_width * first_height
            second_area = second_width * second_height
            if min(first_width, first_height, second_width, second_height) <= 0:
                continue
            if first_area <= second_area:
                small, large = first_box, second_box
                small_area, large_area = first_area, second_area
            else:
                small, large = second_box, first_box
                small_area, large_area = second_area, first_area
            intersection = max(0, min(small[2], large[2]) - max(small[0], large[0])) * max(
                0, min(small[3], large[3]) - max(small[1], large[1])
            )
            if (
                intersection / small_area < 0.9
                or small_area / large_area > 0.6
                or abs(small[1] - large[1]) > (large[3] - large[1]) * 0.2
                or (small[2] - small[0]) < (large[2] - large[0]) * 0.3
            ):
                continue
            pair = tuple(sorted((first_id, second_id)))
            count, previous_frame = previous_pairs.get(pair, (0, -1))
            current_pairs[pair] = (
                count + 1
                if previous_frame == source.frame_index - 1
                or (count >= 3 and source.frame_index - previous_frame <= 10)
                else 1,
                source.frame_index,
            )
    source.nested_track_pairs = current_pairs


def video_frame_rate(capture):
    fps = capture.get(cv2.CAP_PROP_FPS)
    return fps if fps > 0 else 50.0


def is_inside_channel(source, center_x, foot_y, left_line_x, right_line_x):
    if not left_line_x < center_x < right_line_x:
        return False
    if source.left_gate_y is None or source.right_gate_y is None:
        return True

    progress = (center_x - left_line_x) / (right_line_x - left_line_x)
    upper_y = source.left_gate_y[0] + progress * (
        source.right_gate_y[0] - source.left_gate_y[0]
    )
    lower_y = source.left_gate_y[1] + progress * (
        source.right_gate_y[1] - source.left_gate_y[1]
    )
    return upper_y <= foot_y <= lower_y


def point_in_region(region, point):
    if len(region) < 3:
        return False
    vertices = np.asarray(region, dtype=np.int32)
    return cv2.pointPolygonTest(vertices, point, False) >= 0


def update_zone_crossing(source, track_id, box, debug_counting=False):
    foot_point = (int((box[0] + box[2]) / 2), int(box[3]))
    source.zone_last_seen[track_id] = source.frame_index
    history = source.region_track_history.setdefault(track_id, [])
    history.append(foot_point)
    source.region_track_history[track_id] = history[-30:]
    timeout = seconds_to_frames(source, PENDING_CROSSING_TIMEOUT_SECONDS)

    expired_ids = [
        tracked_id
        for tracked_id, last_seen in source.zone_last_seen.items()
        if source.frame_index - last_seen > timeout
    ]
    for expired_id in expired_ids:
        source.zone_last_seen.pop(expired_id, None)
        source.region_states.pop(expired_id, None)
        source.region_eligible_tracks.discard(expired_id)
        source.region_counted_tracks.discard(expired_id)
        source.region_candidates.pop(expired_id, None)
        source.region_track_history.pop(expired_id, None)

    inside = point_in_region(source.region, foot_point)
    candidate = source.region_candidates.get(track_id)
    if candidate is None or candidate[0] != inside:
        source.region_candidates[track_id] = [inside, 1]
        return None
    candidate[1] += 1
    if candidate[1] < ZONE_CONFIRM_FRAMES:
        return None

    source.region_candidates.pop(track_id, None)
    previous_inside = source.region_states.get(track_id)
    source.region_states[track_id] = inside
    if previous_inside == inside:
        return None
    if previous_inside is None:
        if not inside:
            source.region_eligible_tracks.add(track_id)
            return None
        if debug_counting:
            print(
                f"\n[区域诊断] {source.name} ID:{track_id} "
                f"脚点={foot_point} 首次检测即在区域内，"
                "等待该轨迹离开区域后计为离开"
            )
        return None
    if track_id not in source.region_eligible_tracks:
        if not (previous_inside and not inside):
            if debug_counting:
                print(
                    f"\n[区域诊断] {source.name} ID:{track_id} "
                    "轨迹状态转换不符合进入/离开条件，忽略"
                )
            return None
    if track_id in source.region_counted_tracks:
        if debug_counting:
            print(
                f"\n[区域诊断] {source.name} ID:{track_id} "
                "该连续轨迹已计数，忽略同次通行的反向状态变化"
            )
        return None

    movement_points = source.region_track_history.get(track_id, [])
    if len(movement_points) < 2:
        return None
    delta_x = movement_points[-1][0] - movement_points[0][0]
    delta_y = movement_points[-1][1] - movement_points[0][1]
    if abs(delta_x) >= abs(delta_y):
        direction = "left-to-right" if delta_x >= 0 else "right-to-left"
    else:
        direction = "top-to-bottom" if delta_y >= 0 else "bottom-to-top"
    movement_axis = "horizontal" if direction in (
        "left-to-right",
        "right-to-left",
    ) else "vertical"
    configured_axis = "horizontal" if source.entry_direction in (
        "left-to-right",
        "right-to-left",
    ) else "vertical"
    if movement_axis != configured_axis:
        if debug_counting:
            print(
                f"\n[区域诊断] {source.name} ID:{track_id} "
                f"轨迹主方向={direction}，与入口方向"
                f" {source.entry_direction} 的轴向不一致，忽略"
            )
        return None
    recent_window = max(
        RECENT_CROSSING_WINDOW_FRAMES,
        seconds_to_frames(source, 2) if source.imgsz <= 960 else RECENT_CROSSING_WINDOW_FRAMES,
    )
    source.region_recent_events = [
        event
        for event in source.region_recent_events
        if source.frame_index - event[0] <= recent_window
    ]
    duplicate_ids = set()
    for pair, (consecutive_frames, last_frame) in source.nested_track_pairs.items():
        if (
            consecutive_frames >= 3
            and source.frame_index - last_frame <= recent_window
            and track_id in pair
        ):
            duplicate_ids.update(pair)
    duplicate_event = next(
        (
            event
            for event in reversed(source.region_recent_events)
            if event[1] in duplicate_ids
            and event[1] != track_id
            and event[2] == direction
        ),
        None,
    )
    spatial_duplicate = next(
        (
            event
            for event in reversed(source.region_recent_events)
            if event[1] != track_id
            and event[2] == direction
            and boxes_represent_same_person(event[3], box)
        ),
        None,
    )
    if duplicate_event is not None or spatial_duplicate is not None:
        duplicate_match = duplicate_event or spatial_duplicate
        if duplicate_match is None:
            return None
        duplicate_id = duplicate_match[1]
        source.region_counted_tracks.add(track_id)
        if debug_counting:
            print(
                f"\n[区域诊断] {source.name} ID:{track_id} "
                f"与 ID:{duplicate_id} 为同一轨迹，"
                f"忽略重复{direction}"
            )
        return None

    if debug_counting:
        state_label = "区域内" if inside else "区域外"
        print(
            f"\n[区域诊断] {source.name} ID:{track_id} "
            f"脚点={foot_point} 已稳定确认{state_label}，事件={direction}"
        )

    is_entry = direction == source.entry_direction
    if is_entry:
        source.count_in += 1
    else:
        source.count_out += 1
    source.region_counted_tracks.add(track_id)
    source.region_recent_events.append(
        (source.frame_index, track_id, direction, tuple(box))
    )
    return [(direction, [track_id])]


def update_stationary_alarm(source, track_id, box, left_line_x, right_line_x):
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2
    foot_y = y2
    stale_after = seconds_to_frames(source, STATIONARY_TRACK_GAP_SECONDS)
    expired_ids = [
        tracked_id
        for tracked_id, state in source.stationary_tracks.items()
        if source.frame_index - state[3] > stale_after
    ]
    for expired_id in expired_ids:
        source.stationary_tracks.pop(expired_id, None)
        source.stationary_alerted_ids.discard(expired_id)

    if not is_inside_channel(source, center_x, foot_y, left_line_x, right_line_x):
        source.stationary_tracks.pop(track_id, None)
        source.stationary_alerted_ids.discard(track_id)
        return False

    movement_tolerance = max(
        STATIONARY_MOVEMENT_TOLERANCE, (y2 - y1) * 0.15
    )
    state = source.stationary_tracks.get(track_id)
    if state is None or (
        source.frame_index - state[3] > stale_after
        or np.hypot(center_x - state[1], foot_y - state[2]) > movement_tolerance
    ):
        source.stationary_tracks[track_id] = (
            source.frame_index,
            center_x,
            foot_y,
            source.frame_index,
        )
        source.stationary_alerted_ids.discard(track_id)
        return False

    source.stationary_tracks[track_id] = (
        state[0],
        state[1],
        state[2],
        source.frame_index,
    )
    if (
        track_id not in source.stationary_alerted_ids
        and source.frame_index - state[0] >= seconds_to_frames(
            source, STATIONARY_ALARM_SECONDS
        )
    ):
        source.stationary_alerted_ids.add(track_id)
        print(
            f"\n[异常滞留报警] {source.name} ID:{track_id} "
            f"在两道计数线之间约 {STATIONARY_ALARM_SECONDS} 秒位置变化较小，"
            "请人工核查（仅为滞留提示，不代表已确认摔倒或昏厥）"
        )
        return True
    return False


def crossing_y_at_line(previous_x, previous_y, current_x, current_y, line_x):
    delta_x = current_x - previous_x
    if delta_x == 0:
        return None
    ratio = (line_x - previous_x) / delta_x
    if not 0 <= ratio <= 1:
        return None
    return previous_y + ratio * (current_y - previous_y)


def crosses_finite_gate(previous_x, current_x, previous_y, current_y, line_x, gate_y):
    if gate_y is None:
        return True
    if previous_y is None or current_y is None:
        return False
    crossing_y = crossing_y_at_line(
        previous_x, previous_y, current_x, current_y, line_x
    )
    return crossing_y is not None and gate_y[0] <= crossing_y <= gate_y[1]


def gate_transition(
    previous_center_x,
    current_center_x,
    left_line_x,
    right_line_x,
    previous_foot_y=None,
    current_foot_y=None,
    left_gate_y=None,
    right_gate_y=None,
):
    left_crossing_valid = crosses_finite_gate(
        previous_center_x,
        current_center_x,
        previous_foot_y,
        current_foot_y,
        left_line_x,
        left_gate_y,
    )
    right_crossing_valid = crosses_finite_gate(
        previous_center_x,
        current_center_x,
        previous_foot_y,
        current_foot_y,
        right_line_x,
        right_gate_y,
    )
    if previous_center_x < left_line_x:
        if current_center_x >= right_line_x:
            if left_crossing_valid and right_crossing_valid:
                return "through", "left-to-right"
            return None
        if current_center_x >= left_line_x:
            if left_crossing_valid:
                return "start", "left-to-right"
    elif previous_center_x > right_line_x:
        if current_center_x <= left_line_x:
            if left_crossing_valid and right_crossing_valid:
                return "through", "right-to-left"
            return None
        if current_center_x <= right_line_x:
            if right_crossing_valid:
                return "start", "right-to-left"
    elif left_line_x <= previous_center_x <= right_line_x:
        if current_center_x > right_line_x:
            if right_crossing_valid:
                return "complete", "left-to-right"
        if current_center_x < left_line_x:
            if left_crossing_valid:
                return "complete", "right-to-left"
    return None


def pending_tracks_in_box(
    box, frame_index, pending_directions, last_track_boxes, direction, current_track_id,
    separated_track_pairs,
):
    x1, y1, x2, y2 = box
    padding_x = max(20, (x2 - x1) * 0.15)
    padding_y = max(20, (y2 - y1) * 0.1)
    overlapping_ids = []
    for track_id, pending_direction in pending_directions.items():
        if pending_direction != direction:
            continue
        if track_id == current_track_id:
            overlapping_ids.append(track_id)
            continue
        if tuple(sorted((track_id, current_track_id))) in separated_track_pairs:
            continue
        previous_box = last_track_boxes.get(track_id)
        if previous_box is None:
            continue
        px1, py1, px2, py2, last_seen = previous_box
        if frame_index - last_seen > MAX_OCCLUSION_GAP_FRAMES:
            continue
        center_x = (px1 + px2) / 2
        center_y = (py1 + py2) / 2
        if (
            x1 - padding_x <= center_x <= x2 + padding_x
            and y1 - padding_y <= center_y <= y2 + padding_y
        ):
            overlapping_ids.append(track_id)
    return overlapping_ids


def motion_conflicts_with_direction(
    previous_center_x, current_center_x, direction, history, frame_index, box_height
):
    if previous_center_x is None:
        return False
    displacement = current_center_x - previous_center_x
    if direction == "left-to-right":
        if displacement < -2:
            return True
    elif displacement > 2:
        return True

    recent = [sample for sample in history if frame_index - sample[2] <= 12]
    if len(recent) < 3:
        return False
    displacement = current_center_x - recent[0][0]
    tolerance = max(8, box_height * 0.05)
    if direction == "left-to-right":
        return displacement < -tolerance
    return displacement > tolerance


def recent_overlapping_motion_conflicts(source, track_id, box, direction):
    x1, y1, x2, y2 = box
    area = (x2 - x1) * (y2 - y1)
    if area <= 0:
        return False
    visible_ids = (
        source.visible_track_boxes
        if source.visible_tracks_frame == source.frame_index
        else {}
    )
    for other_id, previous_box in source.last_track_boxes.items():
        if (
            other_id == track_id
            or other_id in source.pending_directions
            or other_id in visible_ids
            or tuple(sorted((track_id, other_id))) in source.separated_track_pairs
        ):
            continue
        px1, py1, px2, py2, last_seen = previous_box
        if not 0 < source.frame_index - last_seen <= 10:
            continue
        previous_area = (px2 - px1) * (py2 - py1)
        if previous_area <= 0:
            continue
        overlap = max(0, min(x2, px2) - max(x1, px1)) * max(
            0, min(y2, py2) - max(y1, py1)
        )
        if overlap < min(area, previous_area) * 0.5:
            continue
        history = source.track_history.get(other_id, [])
        recent = [sample for sample in history if source.frame_index - sample[2] <= 12]
        if len(recent) >= 3 and motion_conflicts_with_direction(
            recent[-2][0], recent[-1][0], direction, recent, source.frame_index,
            py2 - py1,
        ):
            return True
    return False


def pending_tracks_across_gate(
    source,
    box,
    current_center_x,
    left_line_x,
    right_line_x,
    direction,
    current_track_id,
    debug_counting=False,
):
    _, y1, _, y2 = box
    current_center_y = (y1 + y2) / 2
    current_height = y2 - y1
    current_foot_y = y2
    candidates = []

    for track_id, pending_direction in source.pending_directions.items():
        if track_id == current_track_id or pending_direction != direction:
            continue
        previous_box = source.last_track_boxes.get(track_id)
        previous_center_x = source.last_center_x.get(track_id)
        if previous_box is None or previous_center_x is None:
            continue

        _, py1, _, py2, last_seen = previous_box
        frame_gap = source.frame_index - last_seen
        if frame_gap <= 0 or frame_gap > MAX_OCCLUSION_GAP_FRAMES:
            continue
        pair_key = tuple(sorted((track_id, current_track_id)))
        nested_evidence = source.nested_track_pairs.get(pair_key)
        nested_switch = (
            nested_evidence is not None
            and nested_evidence[0] >= 3
            and source.frame_index - nested_evidence[1] <= seconds_to_frames(
                source, PENDING_CROSSING_TIMEOUT_SECONDS
            )
        )
        recent_boxes_overlap = boxes_overlap_sufficiently(
            previous_box[:4], box
        )
        if (
            pair_key in source.separated_track_pairs
            and not nested_switch
            and not recent_boxes_overlap
        ):
            if debug_counting:
                print(
                    f"\n[计数诊断] {source.name} ID:{current_track_id} "
                    f"跨ID候选ID:{track_id}关联拒绝：两条轨迹曾同帧分离"
                )
            continue
        visible_box = (
            source.visible_track_boxes.get(track_id)
            if source.visible_tracks_frame == source.frame_index
            else None
        )
        if (
            visible_box is not None
            and not nested_switch
            and not recent_boxes_overlap
        ):
            padding = max(20, (box[2] - box[0]) * 0.15)
            if visible_box[2] < box[0] - padding or visible_box[0] > box[2] + padding:
                if debug_counting:
                    print(
                        f"\n[计数诊断] {source.name} ID:{current_track_id} "
                        f"跨ID候选ID:{track_id}关联拒绝：两条轨迹同帧可见且位置分离"
                    )
                continue
        previous_height = py2 - py1
        max_displacement = max(120, previous_height, current_height) + frame_gap * max(
            5, max(previous_height, current_height) * 0.08
        )
        horizontal_distance = abs(current_center_x - previous_center_x)
        if horizontal_distance > max_displacement:
            if debug_counting:
                print(
                    f"\n[计数诊断] {source.name} ID:{current_track_id} "
                    f"跨ID候选ID:{track_id}关联拒绝：相隔{frame_gap}帧"
                    f"水平位移{horizontal_distance:.1f}px超过"
                    f"允许范围{max_displacement:.1f}px"
                )
            continue
        exit_line_x = (
            right_line_x if direction == "left-to-right" else left_line_x
        )
        max_exit_overshoot = max(120, current_height * 1.5)
        if abs(current_center_x - exit_line_x) > max_exit_overshoot:
            if debug_counting:
                print(
                    f"\n[计数诊断] {source.name} ID:{current_track_id} "
                    f"跨ID候选ID:{track_id}关联拒绝：新轨迹位置"
                    f"x={current_center_x:.1f}超出目标门线"
                    f"x={exit_line_x}允许范围"
                    f"{max_exit_overshoot:.1f}px"
                )
            continue
        transition = gate_transition(
            previous_center_x,
            current_center_x,
            left_line_x,
            right_line_x,
            previous_box[3],
            current_foot_y,
            source.left_gate_y,
            source.right_gate_y,
        )
        if (
            transition is None
            or transition[0] not in ("complete", "through")
            or transition[1] != direction
        ):
            continue

        previous_center_y = (py1 + py2) / 2
        vertical_distance = abs(previous_center_y - current_center_y)
        vertical_tolerance = max(40, ((py2 - py1) + current_height) * 0.75)
        if vertical_distance <= vertical_tolerance:
            candidates.append((vertical_distance, track_id))

    if not candidates:
        return []
    candidates.sort()
    if len(candidates) > 1:
        candidate_ids = [candidate_id for _, candidate_id in candidates]
        all_nested = all(
            (
                pair := source.nested_track_pairs.get(tuple(sorted(pair_ids)))
            )
            is not None
            and pair[0] >= 3
            for index, first_id in enumerate(candidate_ids)
            for pair_ids in ((first_id, second_id) for second_id in candidate_ids[index + 1:])
        )
        if all_nested:
            return [candidates[0][1]]
        separation_margin = max(20, current_height * 0.25)
        if candidates[1][0] - candidates[0][0] < separation_margin:
            return []
    return [candidates[0][1]]


def pending_tracks_between_gates(
    source, direction, current_center_x, left_line_x, right_line_x, current_track_id
):
    pending_timeout = seconds_to_frames(source, PENDING_CROSSING_TIMEOUT_SECONDS)
    candidates = []
    for track_id, pending_direction in source.pending_directions.items():
        if pending_direction != direction:
            continue
        if tuple(sorted((track_id, current_track_id))) in source.separated_track_pairs:
            continue
        previous_center_x = source.last_center_x.get(track_id)
        previous_box = source.last_track_boxes.get(track_id)
        if previous_center_x is None or previous_box is None:
            continue
        if source.frame_index - previous_box[4] > pending_timeout:
            continue
        if not left_line_x <= previous_center_x <= right_line_x:
            continue
        if direction == "left-to-right" and previous_center_x < current_center_x:
            candidates.append(track_id)
        elif direction == "right-to-left" and previous_center_x > current_center_x:
            candidates.append(track_id)
    return candidates


def estimate_path_y_at_x(history, target_x):
    if len(history) < 2:
        return None
    xs = [sample[0] for sample in history]
    ys = [sample[1] for sample in history]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    variance_x = sum((x - mean_x) ** 2 for x in xs)
    if variance_x < 25:
        return None
    slope = sum(
        (x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)
    ) / variance_x
    return mean_y + slope * (target_x - mean_x)


def recent_gate_start_matches_track(source, direction, track_id, exit_y, box):
    if exit_y is None:
        return None
    current_height = box[3] - box[1]
    pending_timeout = seconds_to_frames(source, PENDING_CROSSING_TIMEOUT_SECONDS)
    matches = []
    for (
        start_frame,
        start_direction,
        start_track_id,
        _start_y,
        start_height,
        expected_exit_y,
    ) in source.recent_gate_starts:
        if (
            start_direction != direction
            or start_track_id == track_id
            or tuple(sorted((start_track_id, track_id))) in source.separated_track_pairs
            or expected_exit_y is None
            or source.frame_index - start_frame > pending_timeout
        ):
            continue
        tolerance = max(80, (start_height + current_height) * 0.5)
        distance = abs(exit_y - expected_exit_y)
        if distance <= tolerance:
            matches.append((distance, start_frame, start_track_id))
    if not matches:
        return None
    matches.sort()
    if len(matches) > 1 and matches[1][0] - matches[0][0] < max(
        20, current_height * 0.2
    ):
        return None
    return matches[0][2]


def is_recent_duplicate_crossing(
    source,
    direction,
    box,
    window_frames=RECENT_CROSSING_WINDOW_FRAMES,
    start_frame=None,
    start_y=None,
    exit_y=None,
    person_height=None,
):
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    width = x2 - x1
    height = y2 - y1
    source.recent_crossings = [
        crossing
        for crossing in source.recent_crossings
        if source.frame_index - crossing[0] <= MAX_OCCLUSION_GAP_FRAMES
    ]

    for crossing in source.recent_crossings:
        (
            crossing_frame,
            previous_direction,
            previous_box,
            previous_start_frame,
            previous_start_y,
            previous_exit_y,
            previous_height,
        ) = crossing
        if previous_direction != direction:
            continue
        px1, py1, px2, py2 = previous_box
        previous_center_x = (px1 + px2) / 2
        previous_center_y = (py1 + py2) / 2
        horizontal_tolerance = max(60, ((px2 - px1) + width) * 0.75)
        vertical_tolerance = max(60, ((py2 - py1) + height) * 0.75)
        same_recent_box = (
            source.frame_index - crossing_frame <= window_frames
            and (
                boxes_represent_same_person(previous_box, (x1, y1, x2, y2))
                or (
                    abs(previous_center_x - center_x) <= horizontal_tolerance
                    and abs(previous_center_y - center_y) <= vertical_tolerance
                )
            )
        )
        path_tolerance = max(30, ((previous_height or height) + (person_height or height)) * 0.4)
        same_recent_path = (
            start_frame is not None
            and previous_start_frame is not None
            and abs(start_frame - previous_start_frame)
            <= RECENT_CROSSING_WINDOW_FRAMES
            and start_y is not None
            and previous_start_y is not None
            and abs(start_y - previous_start_y) <= path_tolerance
            and exit_y is not None
            and previous_exit_y is not None
            and abs(exit_y - previous_exit_y) <= path_tolerance
            and abs(previous_center_y - center_y) <= vertical_tolerance
        )
        if same_recent_box or same_recent_path:
            return True

    source.recent_crossings.append(
        (
            source.frame_index,
            direction,
            (x1, y1, x2, y2),
            start_frame,
            start_y,
            exit_y,
            person_height,
        )
    )
    return False


def update_track_crossing(
    source, track_id, box, left_line_x, right_line_x, debug_counting=False
):
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2
    update_stationary_alarm(
        source, track_id, (x1, y1, x2, y2), left_line_x, right_line_x
    )
    previous_box = source.last_track_boxes.get(track_id)
    previous_center_x = source.last_center_x.get(track_id)
    source.track_history.setdefault(track_id, []).append(
        (center_x, y2, source.frame_index)
    )
    source.track_history[track_id] = source.track_history[track_id][-12:]
    pending_timeout = seconds_to_frames(source, PENDING_CROSSING_TIMEOUT_SECONDS)
    source.recent_gate_starts = [
        start
        for start in source.recent_gate_starts
        if source.frame_index - start[0] <= pending_timeout
    ]
    if debug_counting and previous_center_x is None:
        print(
            f"\n[计数诊断] {source.name} 首次检测 ID:{track_id} "
            f"x={center_x:.1f}，绿线x={left_line_x}，红线x={right_line_x} "
            f"框=({x1},{y1},{x2},{y2}) {source.debug_frame_context}"
        )
    expired_ids = [
        pending_id
        for pending_id in source.pending_directions
        if pending_id != track_id
        and (
            pending_id not in source.last_track_boxes
            or source.frame_index - source.last_track_boxes[pending_id][4]
            > pending_timeout
        )
    ]
    for pending_id in expired_ids:
        source.pending_directions.pop(pending_id, None)
        source.last_center_x.pop(pending_id, None)
        source.last_track_boxes.pop(pending_id, None)

    transition = None
    if previous_center_x is not None:
        transition = gate_transition(
            previous_center_x,
            center_x,
            left_line_x,
            right_line_x,
            previous_box[3] if previous_box is not None else None,
            y2,
            source.left_gate_y,
            source.right_gate_y,
        )
    pending_direction = source.pending_directions.get(track_id)
    crossed_exit_line_outside_gate = False
    if (
        previous_center_x is not None
        and previous_box is not None
        and pending_direction is not None
    ):
        crossed_exit_line_outside_gate = (
            pending_direction == "left-to-right"
            and previous_center_x <= right_line_x < center_x
            and not crosses_finite_gate(
                previous_center_x,
                center_x,
                previous_box[3],
                y2,
                right_line_x,
                source.right_gate_y,
            )
        ) or (
            pending_direction == "right-to-left"
            and previous_center_x >= left_line_x > center_x
            and not crosses_finite_gate(
                previous_center_x,
                center_x,
                previous_box[3],
                y2,
                left_line_x,
                source.left_gate_y,
            )
        )
        if crossed_exit_line_outside_gate:
            source.pending_directions.pop(track_id, None)
            if debug_counting:
                exit_line_x = (
                    right_line_x
                    if pending_direction == "left-to-right"
                    else left_line_x
                )
                exit_gate_y = (
                    source.right_gate_y
                    if pending_direction == "left-to-right"
                    else source.left_gate_y
                )
                print(
                    f"\n[计数诊断] {source.name} ID:{track_id} "
                    f"首门待计状态取消：脚点未穿过有限门段"
                    f"（门线x={exit_line_x}，门段y={exit_gate_y}）"
                )
    if (
        transition is not None
        and transition[0] == "complete"
        and source.pending_directions.get(track_id) not in (None, transition[1])
    ):
        source.pending_directions.pop(track_id, None)
    if transition is not None and transition[0] == "start":
        source.pending_directions[track_id] = transition[1]
        start_line_x = (
            left_line_x
            if transition[1] == "left-to-right"
            else right_line_x
        )
        start_y = None
        if previous_box is not None:
            start_y = crossing_y_at_line(
                previous_center_x,
                previous_box[3],
                center_x,
                y2,
                start_line_x,
            )
        if start_y is not None:
            target_line_x = (
                right_line_x
                if transition[1] == "left-to-right"
                else left_line_x
            )
            expected_exit_y = estimate_path_y_at_x(
                source.track_history[track_id], target_line_x
            )
            source.recent_gate_starts.append(
                (
                    source.frame_index,
                    transition[1],
                    track_id,
                    start_y,
                    y2 - y1,
                    expected_exit_y,
                )
            )
    if debug_counting and transition is not None:
        print(
            f"\n[计数诊断] {source.name} ID:{track_id} "
            f"x={previous_center_x:.1f}->{center_x:.1f} "
            f"状态={transition[0]} 方向={transition[1]} "
            f"框=({x1},{y1},{x2},{y2}) {source.debug_frame_context}"
        )

    completed = []
    for direction in ("left-to-right", "right-to-left"):
        inferred_missing_first_gate = False
        current_track_direction = source.pending_directions.get(track_id)
        motion_conflicts = motion_conflicts_with_direction(
            previous_center_x, center_x, direction, source.track_history[track_id],
            source.frame_index, y2 - y1,
        )
        if (
            not motion_conflicts
            and current_track_direction is None
            and any(
                pending_direction == direction
                for pending_direction in source.pending_directions.values()
            )
            and not motion_conflicts_with_direction(
                previous_center_x, center_x,
                "right-to-left" if direction == "left-to-right" else "left-to-right",
                source.track_history[track_id], source.frame_index, y2 - y1,
            )
            and recent_overlapping_motion_conflicts(
                source, track_id, (x1, y1, x2, y2), direction
            )
        ):
            motion_conflicts = True
        if motion_conflicts and current_track_direction is None:
            for pending_id, pending_direction in source.pending_directions.items():
                if pending_direction != direction:
                    continue
                previous_box = source.last_track_boxes.get(pending_id)
                nested_pair = source.nested_track_pairs.get(
                    tuple(sorted((pending_id, track_id)))
                )
                if (
                    previous_box is not None
                    and nested_pair is not None
                    and nested_pair[0] >= 3
                    and source.frame_index - nested_pair[1]
                    <= seconds_to_frames(
                        source, PENDING_CROSSING_TIMEOUT_SECONDS
                    )
                ):
                    motion_conflicts = False
                    break
        if current_track_direction is not None:
            candidate_ids = [track_id] if current_track_direction == direction else []
        elif (track_id, direction) in source.counted_track_directions:
            candidate_ids = []
        elif not motion_conflicts:
            candidate_ids = pending_tracks_in_box(
                (x1, y1, x2, y2),
                source.frame_index,
                source.pending_directions,
                source.last_track_boxes,
                direction,
                track_id,
                source.separated_track_pairs,
            )
        else:
            candidate_ids = []
        crossing_ids = []
        for candidate_id in candidate_ids:
            candidate_previous_x = source.last_center_x.get(candidate_id)
            if candidate_previous_x is None:
                continue
            candidate_transition = gate_transition(
                candidate_previous_x,
                center_x,
                left_line_x,
                right_line_x,
                source.last_track_boxes[candidate_id][3],
                y2,
                source.left_gate_y,
                source.right_gate_y,
            )
            if (
                candidate_transition is not None
                and candidate_transition[0] in ("complete", "through")
                and candidate_transition[1] == direction
            ):
                crossing_ids.append(candidate_id)

        if (
            transition is not None
            and transition[0] == "through"
            and transition[1] == direction
            and track_id not in crossing_ids
            and (track_id, direction) not in source.counted_track_directions
        ):
            crossing_ids.insert(0, track_id)

        if (
            not crossing_ids
            and current_track_direction is None
            and (track_id, direction) not in source.counted_track_directions
        ):
            if motion_conflicts:
                pending_ids = sorted(
                    pending_id
                    for pending_id, pending_direction in source.pending_directions.items()
                    if pending_direction == direction
                )
                if debug_counting and pending_ids:
                    print(
                        f"\n[计数诊断] {source.name} ID:{track_id} "
                        f"跨ID补配拒绝：新轨迹或近期重叠轨迹运动方向与待计方向相反"
                        f"（方向={direction}，待计ID={pending_ids}）"
                    )
            else:
                crossing_ids = pending_tracks_across_gate(
                    source,
                    (x1, y1, x2, y2),
                    center_x,
                    left_line_x,
                    right_line_x,
                    direction,
                    track_id,
                    debug_counting,
                )
        if (
            not crossing_ids
            and transition is not None
            and transition[0] == "complete"
            and transition[1] == direction
            and pending_direction is None
            and (track_id, direction) not in source.counted_track_directions
        ):
            active_first_gate_ids = pending_tracks_between_gates(
                source, direction, center_x, left_line_x, right_line_x, track_id
            )
            remembered_start_id = None
            if not active_first_gate_ids:
                remembered_start_id = recent_gate_start_matches_track(
                    source,
                    direction,
                    track_id,
                    crossing_y_at_line(
                        previous_center_x,
                        previous_box[3] if previous_box is not None else None,
                        center_x,
                        y2,
                        right_line_x
                        if direction == "left-to-right"
                        else left_line_x,
                    ),
                    (x1, y1, x2, y2),
                )
                if remembered_start_id is not None:
                    active_first_gate_ids = [remembered_start_id]
                elif debug_counting:
                    exit_y = crossing_y_at_line(
                        previous_center_x,
                        previous_box[3] if previous_box is not None else None,
                        center_x,
                        y2,
                        right_line_x
                        if direction == "left-to-right"
                        else left_line_x,
                    )
                    candidates = [
                        (start[2], round(start[5], 1))
                        for start in source.recent_gate_starts
                        if start[1] == direction
                        and start[2] != track_id
                        and source.frame_index - start[0]
                        <= pending_timeout
                        and start[5] is not None
                    ]
                    if candidates and exit_y is not None:
                        print(
                            f"\n[计数诊断] {source.name} ID:{track_id} "
                            f"首门轨迹匹配失败：第二门脚点y="
                            f"{exit_y:.1f}，候选首门轨迹及预测终点y={candidates}"
                        )
            if active_first_gate_ids:
                if debug_counting:
                    print(
                        f"\n[计数诊断] {source.name} ID:{track_id} "
                        f"与首门待计轨迹{active_first_gate_ids}关联，"
                        "按完整跨线计数"
                    )
                crossing_ids = active_first_gate_ids
                if remembered_start_id is not None:
                    source.recent_gate_starts = [
                        start
                        for start in source.recent_gate_starts
                        if not (
                            start[1] == direction
                            and start[2] == remembered_start_id
                        )
                    ]
            else:
                crossing_ids = [track_id]
                inferred_missing_first_gate = True
                if debug_counting:
                    print(
                        f"\n[计数诊断] {source.name} ID:{track_id} "
                        f"首门轨迹缺失，按本次完整跨越补计方向={direction}"
                    )
        if not crossing_ids:
            if (
                debug_counting
                and transition is not None
                and transition[0] == "complete"
                and transition[1] == direction
            ):
                pending_ids = sorted(
                    pending_id
                    for pending_id, pending_direction in source.pending_directions.items()
                    if pending_direction == direction
                )
                already_counted = (track_id, direction) in source.counted_track_directions
                reason = (
                    "该ID此方向已计数，跳过跨ID补配"
                    if already_counted
                    else "未找到方向一致的首门待计记录"
                )
                print(
                    f"\n[计数诊断] {source.name} ID:{track_id} "
                    f"完成第二道门但未计数：{reason}"
                    f"（本次轨迹原待计方向={pending_direction!r}，"
                    f"当前待计方向={source.pending_directions.get(track_id)!r}，"
                    f"第二道门外穿={crossed_exit_line_outside_gate}，"
                    f"可关联待计ID={pending_ids}，"
                    f"该ID此方向已计数={already_counted}）"
                )
            continue
        crossing_start = next(
            (
                start
                for start in reversed(source.recent_gate_starts)
                if start[1] == direction and start[2] in crossing_ids
            ),
            None,
        )
        exit_line_x = (
            right_line_x if direction == "left-to-right" else left_line_x
        )
        exit_y = (
            crossing_y_at_line(
                previous_center_x,
                previous_box[3],
                center_x,
                y2,
                exit_line_x,
            )
            if previous_center_x is not None and previous_box is not None
            else None
        )
        is_duplicate = is_recent_duplicate_crossing(
            source,
            direction,
            (x1, y1, x2, y2),
            window_frames=(
                MAX_OCCLUSION_GAP_FRAMES
                if inferred_missing_first_gate
                else max(
                    RECENT_CROSSING_WINDOW_FRAMES,
                    (
                        seconds_to_frames(source, 2)
                        if source.imgsz <= 960
                        else RECENT_CROSSING_WINDOW_FRAMES
                    ),
                )
            ),
            start_frame=crossing_start[0] if crossing_start is not None else None,
            start_y=crossing_start[3] if crossing_start is not None else None,
            exit_y=exit_y,
            person_height=y2 - y1,
        )
        if is_duplicate:
            if track_id in crossing_ids:
                source.pending_directions.pop(track_id, None)
            if debug_counting:
                preserved_ids = [
                    candidate_id
                    for candidate_id in crossing_ids
                    if candidate_id != track_id
                ]
                print(
                    f"\n[计数诊断] {source.name} ID:{track_id} "
                    f"疑似重复跨线，已忽略；保留其他待计ID:{preserved_ids}"
                )
            continue
        for completed_id in crossing_ids:
            source.pending_directions.pop(completed_id, None)
            source.counted_track_directions.add((completed_id, direction))
        completed_track_ids = set(crossing_ids)
        completed_track_ids.add(track_id)
        nested_duplicates = set()
        while True:
            linked_pending_ids = {
                other_id
                for pair, (consecutive_frames, _) in source.nested_track_pairs.items()
                if consecutive_frames >= 3
                and completed_track_ids.intersection(pair)
                for other_id in pair
                if other_id not in completed_track_ids
                and source.pending_directions.get(other_id) == direction
            }
            if not linked_pending_ids:
                break
            nested_duplicates.update(linked_pending_ids)
            completed_track_ids.update(linked_pending_ids)
        for other_id in nested_duplicates:
            source.pending_directions.pop(other_id, None)
            source.counted_track_directions.add((other_id, direction))
        if debug_counting and nested_duplicates:
            print(
                f"\n[计数诊断] {source.name} ID:{track_id} "
                f"连续包含的同向待计轨迹{sorted(nested_duplicates)}已合并 "
                f"{source.debug_frame_context}"
            )
        source.recent_gate_starts = [
            start
            for start in source.recent_gate_starts
            if start[2] not in completed_track_ids
        ]
        source.counted_track_directions.add((track_id, direction))

        if direction == source.entry_direction:
            source.count_in += 1
        else:
            source.count_out += 1
        completed.append((direction, [track_id]))

    source.last_center_x[track_id] = center_x
    source.last_track_boxes[track_id] = (x1, y1, x2, y2, source.frame_index)
    return completed or None


def total_counts(sources, boat_name=None):
    selected = (
        sources
        if boat_name is None
        else [source for source in sources if source.boat_name == boat_name]
    )
    total_in = sum(source.count_in for source in selected)
    total_out = sum(source.count_out for source in selected)
    total_current = max(0, total_in - total_out)
    return total_in, total_out, total_current


def counts_by_boat(sources):
    totals = {}
    for source in sources:
        name = source.boat_name or "未命名船只"
        if name not in totals:
            totals[name] = [0, 0, 0]
        totals[name][0] += source.count_in
        totals[name][1] += source.count_out
    for values in totals.values():
        values[2] = max(0, values[0] - values[1])
    return totals


def parse_source(source):
    return int(source) if source.isdigit() else source


def parse_source_lines(value):
    try:
        left_line, right_line = (int(coordinate.strip()) for coordinate in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "line positions must be two comma-separated integers, such as 150,450"
        ) from error
    if left_line < 0 or right_line < 0 or left_line >= right_line:
        raise argparse.ArgumentTypeError(
            "line positions must satisfy 0 <= left < right"
        )
    return left_line, right_line


def parse_source_region(value):
    points = []
    for point_value in value.split(";"):
        coordinates = [item.strip() for item in point_value.split(",")]
        if len(coordinates) != 2:
            raise argparse.ArgumentTypeError(
                "each region point must be formatted as x,y"
            )
        try:
            points.append((int(coordinates[0]), int(coordinates[1])))
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                "region coordinates must be integers"
            ) from error
    if len(points) < 3:
        raise argparse.ArgumentTypeError(
            "the region must contain at least three points"
        )
    return points


def parse_source_region_config(value):
    index_value, separator, zone_value = value.partition(":")
    try:
        index = int(index_value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "source region must start with a 1-based source index followed by :"
        ) from error
    if not separator or index < 1:
        raise argparse.ArgumentTypeError(
            "source region must be formatted as INDEX:x1,y1;x2,y2;x3,y3"
        )
    return index, parse_source_region(zone_value)


def make_line_mouse_callback(source):
    def on_mouse(event, x, _y, flags, _parameter):
        _ = (_y, _parameter)
        if event == cv2.EVENT_LBUTTONDOWN:
            candidates = []
            if source.left_line is not None:
                candidates.append(("left", abs(x - source.left_line)))
            if source.right_line is not None:
                candidates.append(("right", abs(x - source.right_line)))
            if candidates:
                line, distance = min(candidates, key=lambda candidate: candidate[1])
                if distance <= LINE_DRAG_MARGIN:
                    source.dragging_line = line
        elif event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
            max_x = source.frame_width - 1 if source.frame_width is not None else x
            if source.dragging_line == "left":
                source.left_line = min(max(0, x), max_x)
            elif source.dragging_line == "right":
                source.right_line = min(max(0, x), max_x)
            source.setup_message = ""
        elif event == cv2.EVENT_LBUTTONUP and source.dragging_line is not None:
            source.dragging_line = None

    return on_mouse


def make_zone_mouse_callback(source):
    def on_mouse(event, x, y, _flags, _parameter):
        if event == cv2.EVENT_LBUTTONDOWN:
            source.region_click_points.append((x, y))
            source.setup_message = ""
    return on_mouse


def make_gate_mouse_callback(source):
    def on_mouse(event, x, y, flags, parameter):
        _ = (flags, parameter)
        if event != cv2.EVENT_LBUTTONDOWN or source.gate_setup_target is None:
            return
        line_x = (
            source.left_line
            if source.gate_setup_target == "left"
            else source.right_line
        )
        if line_x is None or abs(x - line_x) > LINE_DRAG_MARGIN:
            source.setup_message = "请在线条附近点击通道上、下边界"
            return

        points = source.gate_click_points[source.gate_setup_target]
        if len(points) < 2:
            points.append(min(max(0, y), source.frame_height - 1))
            source.setup_message = ""
        if len(points) == 2:
            gate_y = tuple(sorted(points))
            if gate_y[1] - gate_y[0] < MIN_GATE_LENGTH:
                source.setup_message = (
                    f"门线长度至少为 {MIN_GATE_LENGTH} 像素，请重新选择"
                )
                points.clear()
                return
            if source.gate_setup_target == "left":
                source.left_gate_y = gate_y
            else:
                source.right_gate_y = gate_y
            source.gate_setup_target = None

    return on_mouse


def draw_source_lines(frame, source):
    if source.left_line is not None:
        y1, y2 = source.left_gate_y or (0, frame.shape[0] - 1)
        cv2.line(
            frame,
            (source.left_line, y1),
            (source.left_line, y2),
            (255, 255, 255),
            LINE_OUTLINE_WIDTH,
        )
        cv2.line(
            frame,
            (source.left_line, y1),
            (source.left_line, y2),
            (0, 255, 0),
            LINE_WIDTH,
        )
        draw_line_label(
            frame, source.left_line, "GREEN", (0, 160, 0), source.left_gate_y
        )
    if source.right_line is not None:
        y1, y2 = source.right_gate_y or (0, frame.shape[0] - 1)
        cv2.line(
            frame,
            (source.right_line, y1),
            (source.right_line, y2),
            (255, 255, 255),
            LINE_OUTLINE_WIDTH,
        )
        cv2.line(
            frame,
            (source.right_line, y1),
            (source.right_line, y2),
            (0, 0, 255),
            LINE_WIDTH,
        )
        draw_line_label(
            frame, source.right_line, "RED", (0, 0, 180), source.right_gate_y
        )
    return frame


def draw_gate_setup_points(frame, source):
    for line_name, color in (("left", (0, 255, 0)), ("right", (0, 0, 255))):
        line_x = source.left_line if line_name == "left" else source.right_line
        for y in source.gate_click_points[line_name]:
            if line_x is not None:
                cv2.circle(frame, (line_x, y), 8, color, cv2.FILLED)
                cv2.circle(frame, (line_x, y), 11, (255, 255, 255), 2)
    return frame


def draw_line_label(frame, line_x, label, color, gate_y=None):
    text = f"{label} x={line_x}"
    if gate_y is not None:
        text += f" y={gate_y[0]}-{gate_y[1]}"
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
    )
    label_x = 8
    label_y = 8 if label == "GREEN" else 8 + text_height + baseline + 12
    cv2.rectangle(
        frame,
        (label_x, label_y),
        (label_x + text_width + 10, label_y + text_height + baseline + 8),
        color,
        cv2.FILLED,
    )
    cv2.putText(
        frame,
        text,
        (label_x + 5, label_y + text_height + 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def validate_region(source):
    if source.frame_width is None or source.frame_height is None:
        return "无法确认画面尺寸，请重新打开视频"
    points = source.region_click_points
    if len(points) < 3:
        return "计数区域至少需要 3 个点"
    if any(
        x < 0
        or y < 0
        or x >= source.frame_width
        or y >= source.frame_height
        for x, y in points
    ):
        return "计数区域包含超出画面的点，请重新设置"
    if cv2.contourArea(np.asarray(points, dtype=np.int32)) < 20:
        return "计数区域面积过小，请重新设置"
    source.region = list(points)
    return None


def validate_configured_region(source):
    if source.frame_width is None or source.frame_height is None:
        return "无法确认画面尺寸，请重新打开视频"
    points = source.region
    if len(points) < 3:
        return "计数区域至少需要 3 个点"
    if any(
        x < 0
        or y < 0
        or x >= source.frame_width
        or y >= source.frame_height
        for x, y in points
    ):
        return "计数区域包含超出画面的点"
    if cv2.contourArea(np.asarray(points, dtype=np.int32)) < 20:
        return "计数区域面积过小"
    return None


def draw_source_region(frame, source):
    points = source.region or source.region_click_points
    if len(points) < 2:
        return frame
    overlay = frame.copy()
    vertices = np.asarray(points, dtype=np.int32)
    color = (0, 200, 0)
    if len(points) >= 3:
        cv2.fillPoly(overlay, [vertices], color)
        cv2.polylines(frame, [vertices], True, color, 3)
    else:
        cv2.polylines(frame, [vertices], False, color, 3)
    for point in points:
        cv2.circle(frame, point, 5, color, cv2.FILLED)
    label_x, label_y = points[0]
    cv2.putText(
        frame,
        "COUNTING REGION",
        (label_x + 6, max(20, label_y - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
    return frame


def draw_zone_setup_instructions(frame, source, font):
    height = frame.shape[0]
    instructions = (
        f"当前路：{source.name}",
        "在画面中依次点击计数区域顶点；Backspace 撤销最后一个点",
        "建议将区域覆盖真实通道和人员脚点；至少 3 个点",
        "按 C 清空区域；按空格确认；按 Q 退出",
    )
    for line_index, text in enumerate(instructions):
        frame = draw_chinese_text(
            frame,
            text,
            (20, max(5, height - 130 + line_index * 28)),
            font,
        )
    if source.setup_message:
        frame = draw_chinese_text(
            frame, source.setup_message, (20, max(5, height - 160)), font
        )
    return frame


def line_instruction():
    return "绿线为左边界，红线为右边界；两条线都已显示，可分别拖动"


def validate_line_positions(source):
    if source.frame_width is None:
        return "无法确认画面宽度，请重新打开视频"
    if source.left_line is None or source.right_line is None:
        return "绿线或红线尚未初始化，请重新打开该路视频"
    if not 0 <= source.left_line < source.frame_width:
        return f"绿线超出画面范围（x={source.left_line}），请重新调整"
    if not 0 <= source.right_line < source.frame_width:
        return f"红线超出画面范围（x={source.right_line}），请重新调整"
    if source.left_line >= source.right_line:
        return (
            f"位置错误：绿线 x={source.left_line} 必须在红线 "
            f"x={source.right_line} 左侧，请拖动后重试"
        )
    if source.right_line - source.left_line < MIN_LINE_GAP:
        return f"两条线间距不足 {MIN_LINE_GAP} 像素，请拉开后重试"
    return None


def validate_gate_positions(source):
    if source.frame_height is None:
        return "无法确认画面高度，请重新打开视频"
    for label, gate_y in (("绿线", source.left_gate_y), ("红线", source.right_gate_y)):
        if gate_y is None:
            return f"{label}门线尚未设置，请按 G/R 设置通道上下边界"
        top, bottom = gate_y
        if not (0 <= top < bottom < source.frame_height):
            return f"{label}门线端点超出画面范围，请重新设置"
        if bottom - top < MIN_GATE_LENGTH:
            return f"{label}门线长度不足 {MIN_GATE_LENGTH} 像素，请重新设置"
    return None


def draw_setup_instructions(frame, source, setup_index, setup_count, font):
    height = frame.shape[0]
    line_positions = (
        f"绿线 x={source.left_line}（左）；红线 x={source.right_line}（右）"
    )
    if setup_index + 1 < setup_count:
        confirm_instruction = "调整好后按空格确认并设置下一路；按 Q 退出"
    else:
        confirm_instruction = "调整好后按空格确认并开始计数；按 Q 退出"

    instructions = (
        f"当前路：{source.name}；{line_positions}",
        "两条线已同时显示；按住线条附近拖动。空格检查位置，Q 退出",
        confirm_instruction,
    )
    for line_index, text in enumerate(instructions):
        position = (20, max(5, height - 100 + line_index * 30))
        frame = draw_chinese_text(frame, text, position, font)
    if source.setup_message:
        frame = draw_chinese_text(
            frame,
            source.setup_message,
            (20, max(5, height - 130)),
            font,
        )
    return frame


def draw_gate_setup_instructions(frame, source, setup_index, setup_count, font):
    height = frame.shape[0]
    if setup_index + 1 < setup_count:
        confirm_instruction = "按空格确认并设置下一路；按 Q 退出"
    else:
        confirm_instruction = "按空格确认门线长度并开始计数；按 Q 退出"
    target_name = (
        "绿线"
        if source.gate_setup_target == "left"
        else "红线"
        if source.gate_setup_target == "right"
        else "未选择"
    )
    instructions = (
        f"当前路：{source.name}；正在设置：{target_name}",
        "按 G 设置绿线、按 R 设置红线；在线条附近点击通道上、下边界各一次",
        "C 清除所有门线范围；Backspace 撤销当前设置的上一个点",
        confirm_instruction,
    )
    for line_index, text in enumerate(instructions):
        frame = draw_chinese_text(
            frame, text, (20, max(5, height - 130 + line_index * 28)), font
        )
    if source.setup_message:
        frame = draw_chinese_text(
            frame, source.setup_message, (20, max(5, height - 160)), font
        )
    return frame


def natural_sort_key(path):
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in re.split(r"(\d+)", path.name)
    )


def source_video_files(source):
    source_path = Path(source)
    if source_path.is_dir():
        extensions = {
            ".avi",
            ".flv",
            ".m2ts",
            ".m4v",
            ".mkv",
            ".mov",
            ".mp4",
            ".mts",
            ".ts",
            ".wmv",
        }
        return sorted(
            (
                path
                for path in source_path.iterdir()
                if path.is_file() and path.suffix.lower() in extensions
            ),
            key=natural_sort_key,
        )
    if source_path.is_file():
        return [source_path]
    return []


def read_source_frame(source):
    while True:
        ret, frame = source.capture.read()
        if ret and frame is not None:
            return True, frame

        source.capture.release()
        source.video_index += 1
        if source.video_index >= len(source.video_files):
            return False, None

        next_file = source.video_files[source.video_index]
        source.capture = cv2.VideoCapture(str(next_file))
        if not source.capture.isOpened():
            source.capture.release()
            raise RuntimeError(f"无法打开视频文件: {next_file}")
        source.fps = video_frame_rate(source.capture)
        source.last_center_x.clear()
        source.last_track_boxes.clear()
        source.track_history.clear()
        source.pending_directions.clear()
        source.counted_track_directions.clear()
        source.recent_crossings.clear()
        source.recent_gate_starts.clear()
        source.nested_track_pairs.clear()
        source.stationary_tracks.clear()
        source.stationary_alerted_ids.clear()
        source.region_states.clear()
        source.region_eligible_tracks.clear()
        source.region_counted_tracks.clear()
        source.region_candidates.clear()
        source.region_recent_events.clear()
        source.region_track_history.clear()
        if source.byte_tracker is not None:
            source.byte_tracker.reset()
        source.zone_last_seen.clear()
        source.frame_index = 0


def load_chinese_font(size):
    font_paths = (
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/System/Library/Fonts/STHeiti Medium.ttc"),
        Path("/Library/Fonts/Arial Unicode.ttf"),
    )
    for font_path in font_paths:
        if font_path.exists():
            return ImageFont.truetype(str(font_path), size)
    raise FileNotFoundError("未找到可用的中文字体，请安装系统中文字体后重试")


def draw_chinese_text(frame, text, position, font):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb_frame)
    draw = ImageDraw.Draw(image)
    text_bounds = draw.textbbox(position, text, font=font, stroke_width=2)
    padding = 5
    draw.rectangle(
        (
            text_bounds[0] - padding,
            text_bounds[1] - padding,
            text_bounds[2] + padding,
            text_bounds[3] + padding,
        ),
        fill=(0, 0, 0),
    )
    draw.text(position, text, font=font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def draw_count_overlay(frame, source, sources):
    total_in, total_out, total_current = total_counts(sources, source.boat_name)
    lines = (
        f"{source.window_name}  IN: {source.count_in}  OUT: {source.count_out}  "
        f"CURRENT: {max(0, source.count_in - source.count_out)}",
        f"{source.boat_name}  IN: {total_in}  OUT: {total_out}  "
        f"ON BOARD: {total_current}",
    )
    height, width = frame.shape[:2]
    scale = min(0.8, max(0.4, (width - 40) / 900))
    thickness = max(1, round(scale * 2))
    panel_height = min(height, max(64, round(scale * 90)))
    panel_y = height - panel_height
    cv2.rectangle(frame, (0, panel_y), (width - 1, height - 1), (0, 0, 0), cv2.FILLED)

    first_y = panel_y + round(panel_height * 0.42)
    second_y = panel_y + round(panel_height * 0.84)
    for line, baseline in zip(lines, (first_y, second_y)):
        cv2.putText(
            frame,
            line,
            (12, baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
    return frame


GUI_CONFIG_FILENAME = "people_counter_gui_config.json"
MAX_GUI_SOURCES = 9
COUNT_LOG_INTERVAL_SECONDS = 300
COUNT_LOG_RETENTION_DAYS = 30
GUI_KIND_LABELS = {
    "recording": "录像",
    "network": "网络摄像头",
    "usb": "USB 摄像头",
}
GUI_MODE_LABELS = {
    "gates": "门线",
    "region": "区域",
}
GUI_DIRECTION_LABELS = {
    "left-to-right": "从左向右进入",
    "right-to-left": "从右向左进入",
    "top-to-bottom": "从上向下进入",
    "bottom-to-top": "从下向上进入",
}


def reverse_gui_label(labels, value, default):
    return next(
        (key for key, label in labels.items() if label == value),
        default,
    )


def default_gui_config_path():
    """Return a writable per-user location (also outside a PyInstaller folder)."""
    override = os.environ.get("PEOPLE_COUNTER_CONFIG")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".people_counter" / GUI_CONFIG_FILENAME


def load_gui_config(path=None):
    config_path = Path(path or default_gui_config_path())
    try:
        with config_path.open("r", encoding="utf-8") as stream:
            config = json.load(stream)
        if not isinstance(config, dict):
            return {"sources": [], "mode": "actual"}
        config.setdefault("sources", [])
        config.setdefault("mode", "actual")
        config.setdefault("daily_reset_time", "00:00")
        config.setdefault("last_reset_date", "")
        config.setdefault("model_mode", "shared")
        return config
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return {
            "sources": [],
            "mode": "actual",
            "daily_reset_time": "00:00",
            "last_reset_date": "",
            "model_mode": "shared",
        }


def save_gui_config(config, path=None):
    config_path = Path(path or default_gui_config_path())
    config_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = config_path.with_suffix(config_path.suffix + ".new")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2)
    temporary.replace(config_path)
    return config_path


def source_config_key(config):
    kind = str(config.get("kind", "recording"))
    location = str(config.get("location", "")).strip()
    if kind == "usb":
        location = str(int(location or 0))
    return f"{kind}:{location}"


def open_gui_capture(config):
    kind = config.get("kind", "recording")
    location = str(config.get("location", "")).strip()
    if kind == "usb":
        try:
            index = int(location or "0")
        except ValueError as error:
            raise ValueError("USB camera index must be an integer") from error
        source_value = index
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else 0
    elif kind == "network":
        source_value = location
        backend = 0
    else:
        source_path = Path(location).expanduser()
        if source_path.is_file():
            directory_files = source_video_files(str(source_path.parent))
            selected_path = source_path.resolve()
            try:
                selected_index = next(
                    index
                    for index, path in enumerate(directory_files)
                    if path.resolve() == selected_path
                )
            except StopIteration as error:
                raise FileNotFoundError(
                    f"录像格式不受支持: {source_path}"
                ) from error
            video_files = directory_files[selected_index:]
        else:
            video_files = source_video_files(str(source_path))
        if not video_files:
            raise FileNotFoundError(f"未找到支持的视频文件: {location}")
        return cv2.VideoCapture(str(video_files[0])), video_files, source_path.stem

    capture = cv2.VideoCapture(source_value, backend) if backend else cv2.VideoCapture(source_value)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"无法打开视频源: {location}")
    fallback_name = (
        f"摄像头 {int(source_value) + 1}"
        if isinstance(source_value, int)
        else (Path(location).name or "网络摄像头")
    )
    return capture, [], fallback_name


def source_from_gui_config(config, weights_path=None):
    capture, video_files, fallback_name = open_gui_capture(config)
    source = SourceState(
        name=str(config.get("name") or fallback_name),
        window_name=str(config.get("name") or fallback_name),
        boat_name=str(config.get("boat_name") or "未命名船只"),
        capture=capture,
        fps=video_frame_rate(capture),
        video_files=video_files,
        entry_direction=config.get("entry_direction", "left-to-right"),
        counting_mode=config.get("counting_mode", "gates"),
        imgsz=max(320, int(config.get("imgsz", 1280) or 1280)),
        detail_assist=bool(
            config.get(
                "detail_assist",
                int(config.get("imgsz", 1280) or 1280) <= 640,
            )
        ),
        count_in=max(0, int(config.get("count_in", 0) or 0)),
        count_out=max(0, int(config.get("count_out", 0) or 0)),
        left_line=config.get("left_line"),
        right_line=config.get("right_line"),
        left_gate_y=tuple(config["left_gate_y"]) if config.get("left_gate_y") else None,
        right_gate_y=tuple(config["right_gate_y"]) if config.get("right_gate_y") else None,
        region=[tuple(point) for point in (config.get("region") or [])],
    )
    source.source_config = dict(config)
    source.weights_path = weights_path
    return source


def persist_source_counts(config, sources):
    source_configs = []
    by_key = {source_config_key(source.source_config): source for source in sources}
    for item in config.get("sources", []):
        copied = dict(item)
        source = by_key.get(source_config_key(item))
        if source is not None:
            copied["count_in"] = source.count_in
            copied["count_out"] = source.count_out
        source_configs.append(copied)
    config["sources"] = source_configs


def reset_counts(sources):
    for source in sources:
        source.count_in = 0
        source.count_out = 0


def cleanup_count_logs(log_dir, retention_days=COUNT_LOG_RETENTION_DAYS, now=None):
    log_dir = Path(log_dir)
    if not log_dir.exists():
        return
    current_time = now or datetime.now()
    for path in log_dir.glob("boat_counts_*.csv"):
        try:
            log_date = datetime.strptime(
                path.stem.removeprefix("boat_counts_"),
                "%Y-%m-%d",
            )
        except ValueError:
            continue
        if (current_time.date() - log_date.date()).days > retention_days:
            path.unlink()


def append_boat_count_log(log_dir, sources, now=None):
    timestamp = now or datetime.now()
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"boat_counts_{timestamp:%Y-%m-%d}.csv"
    needs_header = not log_path.exists() or log_path.stat().st_size == 0
    with log_path.open("a", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        if needs_header:
            writer.writerow(("时间", "船只", "上船人数", "下船人数", "当前船上人数"))
        for boat_name, (count_in, count_out, current) in counts_by_boat(sources).items():
            writer.writerow((
                timestamp.isoformat(timespec="seconds"),
                boat_name,
                count_in,
                count_out,
                current,
            ))
    return log_path


def create_byte_tracker():
    tracker_path = bundled_resource_path("people_counter_bytetrack.yaml")
    args = IterableSimpleNamespace(**YAML.load(str(tracker_path)))
    return BYTETracker(args)


def merge_detail_assist(model, source, result, conf, iou, imgsz):
    if source.counting_mode == "region":
        crop, left, top = region_assist_crop(result.orig_img, source.region)
    else:
        if source.left_line is None or source.right_line is None:
            return
        crop, left = gate_assist_crop(
            result.orig_img, source.left_line, source.right_line
        )
        top = 0
    detail_results = model.predict(
        crop,
        classes=[0],
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        verbose=False,
    )
    if not detail_results or detail_results[0].boxes is None:
        return
    detail_boxes = detail_results[0].boxes.data.clone().to(result.boxes.data.device)
    if len(detail_boxes):
        detail_boxes[:, (0, 2)] += left
        detail_boxes[:, (1, 3)] += top
    full_boxes = result.boxes.data
    combined = torch.cat((full_boxes, detail_boxes), dim=0)
    if len(combined):
        combined = combined[nms(combined[:, :4], combined[:, 4], iou)]
    result.update(boxes=combined)


def process_source_frame(source, frame, all_sources, conf=0.1, iou=0.5,
                         imgsz=None, debug_counting=False, tracker_path=None):
    """Run the existing tracker/counting pipeline on one frame for CLI or Tk GUI."""
    source.frame_index += 1
    if debug_counting:
        source.debug_frame_context = make_debug_frame_context(source)
    source.frame_width, source.frame_height = frame.shape[1], frame.shape[0]
    if source.model is None:
        raise RuntimeError(f"{source.name}: 检测模型未加载")

    tracker = tracker_path or str(
        bundled_resource_path("people_counter_bytetrack.yaml")
    )
    inference_size = int(imgsz or source.imgsz)
    if source.byte_tracker is not None:
        results = source.model.predict(
            frame,
            classes=[0],
            conf=conf,
            iou=iou,
            imgsz=inference_size,
            verbose=False,
        )
        if results:
            result = results[0]
            if source.detail_assist:
                merge_detail_assist(
                    source.model, source, result, conf, iou, 960
                )
            boxes = result.boxes
            if boxes is not None:
                tracked = source.byte_tracker.update(
                    boxes.cpu().numpy(), result.orig_img
                )
                if len(tracked):
                    result = result[tracked[:, -1].astype(int)]
                    result.update(
                        boxes=torch.as_tensor(
                            tracked[:, :-1],
                            device=boxes.data.device,
                        )
                    )
                    results[0] = result
                else:
                    results[0] = result[:0]
    else:
        results = source.model.track(
            frame,
            persist=True,
            tracker=tracker,
            classes=[0],
            conf=conf,
            iou=iou,
            imgsz=inference_size,
            verbose=False,
        )
    if results:
        boxes = results[0].boxes
        if boxes is not None and len(boxes.xyxy) > 0:
            ids = boxes.id.int().tolist() if boxes.id is not None else []
            coordinates = boxes.xyxy.cpu().numpy()
            update_nested_track_pairs(source, ids, coordinates)
            if debug_counting:
                log_debug_track_boxes(source, ids, coordinates)
            for index, box in enumerate(coordinates):
                x1, y1, x2, y2 = map(int, box)
                track_id = ids[index] if index < len(ids) else None
                if track_id is not None:
                    completed = (
                        update_zone_crossing(
                            source, track_id, (x1, y1, x2, y2),
                            debug_counting=debug_counting,
                        )
                        if source.counting_mode == "region"
                        else update_track_crossing(
                            source, track_id, (x1, y1, x2, y2),
                            source.left_line, source.right_line,
                            debug_counting=debug_counting,
                        )
                    )
                    if completed and debug_counting:
                        for direction, completed_ids in completed:
                            label = "进入" if direction == source.entry_direction else "离开"
                            print(
                                f"{source.name} IDs:{completed_ids} {label} "
                                f"{len(completed_ids)}人 | 本路进入:{source.count_in} "
                                f"离开:{source.count_out}"
                            )
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                label = f"ID:{track_id}" if track_id is not None else "Person"
                cv2.putText(
                    frame, label, (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                )
        else:
            update_nested_track_pairs(source, [], [])
    else:
        update_nested_track_pairs(source, [], [])

    if source.counting_mode == "region":
        draw_source_region(frame, source)
    else:
        draw_source_lines(frame, source)
    return draw_count_overlay(frame, source, all_sources)


class CoordinateEditor:
    """Tk frame-coordinate editor which reuses the CLI geometry semantics."""

    def __init__(self, parent, source_config, frame, existing=None):
        self.result = None
        self.config = dict(source_config)
        self.frame = frame
        self.window = tk.Toplevel(parent)
        self.window.title(f"设置计数区域 - {self.config.get('name', 'Source')}")
        self.window.transient(parent)
        self.window.grab_set()
        self.window.geometry("1000x760")
        self.window.protocol("WM_DELETE_WINDOW", self.cancel)
        self.canvas = tk.Canvas(self.window, bg="#101820", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=12, pady=12)
        controls = tk.Frame(self.window, bg="white")
        controls.pack(fill="x")
        self.hint = tk.Label(
            controls, justify="left", anchor="w", bg="white", fg="#172b4d"
        )
        self.hint.pack(side="left", fill="x", expand=True, padx=12, pady=10)
        ttk.Button(controls, text="撤销", command=self.undo).pack(side="left", padx=4)
        ttk.Button(controls, text="清空/重设", command=self.reset).pack(side="left", padx=4)
        ttk.Button(controls, text="确认", command=self.confirm).pack(side="left", padx=4)
        ttk.Button(controls, text="取消", command=self.cancel).pack(side="left", padx=8)
        self.canvas.bind("<Configure>", self.redraw)
        self.canvas.bind("<Button-1>", self.click)
        self.image_item = None
        self.points = []
        self.left_line = existing.get("left_line") if existing else None
        self.right_line = existing.get("right_line") if existing else None
        self.left_gate_y = tuple(existing["left_gate_y"]) if existing and existing.get("left_gate_y") else None
        self.right_gate_y = tuple(existing["right_gate_y"]) if existing and existing.get("right_gate_y") else None
        self.region = [tuple(p) for p in existing.get("region", [])] if existing else []
        self.scale_x = self.scale_y = 1.0
        self.offset_x = self.offset_y = 0.0
        self.phase = "left-x" if self.config.get("counting_mode", "gates") == "gates" else "region"
        self.photo = None

    def show(self):
        self.redraw()
        self.window.wait_window()
        return self.result

    def image_coordinates(self, event):
        width = self.frame.shape[1]
        height = self.frame.shape[0]
        x = round((event.x - self.offset_x) / self.scale_x)
        y = round((event.y - self.offset_y) / self.scale_y)
        return min(max(0, x), width - 1), min(max(0, y), height - 1)

    def click(self, event):
        x, y = self.image_coordinates(event)
        if self.phase == "region":
            self.region.append((x, y))
        elif self.phase == "left-x":
            self.left_line = x
            self.phase = "right-x"
        elif self.phase == "right-x":
            self.right_line = x
            self.points = []
            self.phase = "left-y"
        elif self.phase == "left-y":
            self.points.append(y)
            if len(self.points) == 2:
                self.left_gate_y = tuple(sorted(self.points))
                self.points = []
                self.phase = "right-y"
        elif self.phase == "right-y":
            self.points.append(y)
            if len(self.points) == 2:
                self.right_gate_y = tuple(sorted(self.points))
                self.points = []
                self.phase = "done"
        self.redraw()

    def undo(self):
        if self.phase == "region" and self.region:
            self.region.pop()
        elif self.points:
            self.points.pop()
        else:
            if self.phase == "right-y":
                self.right_gate_y = None
                self.phase = "right-y"
            elif self.phase == "done":
                self.right_gate_y = None
                self.phase = "right-y"
            elif self.phase == "left-y":
                self.left_gate_y = None
                self.phase = "left-y"
        self.redraw()

    def reset(self):
        if self.config.get("counting_mode", "gates") == "region":
            self.region = []
            self.phase = "region"
        else:
            self.left_line = self.right_line = None
            self.left_gate_y = self.right_gate_y = None
            self.points = []
            self.phase = "left-x"
        self.redraw()

    def redraw(self, _event=None):
        canvas_w = max(1, self.canvas.winfo_width())
        canvas_h = max(1, self.canvas.winfo_height())
        height, width = self.frame.shape[:2]
        scale = min(canvas_w / width, canvas_h / height)
        self.scale_x = self.scale_y = scale
        display = cv2.resize(self.frame, (max(1, round(width * scale)), max(1, round(height * scale))))
        self.offset_x = (canvas_w - display.shape[1]) / 2
        self.offset_y = (canvas_h - display.shape[0]) / 2
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete("all")
        self.canvas.create_image(self.offset_x, self.offset_y, image=self.photo, anchor="nw")
        color = "#27ae60"
        if self.config.get("counting_mode", "gates") == "region":
            mapped = [self.screen_point(point) for point in self.region]
            for point in mapped:
                self.canvas.create_oval(point[0] - 5, point[1] - 5, point[0] + 5, point[1] + 5, fill=color)
            if len(mapped) > 1:
                self.canvas.create_polygon(*sum(mapped, ()), fill="", outline=color, width=3)
            self.hint.configure(text="依次点击计数区域各顶点（至少 3 个点），确认保存。")
        else:
            for x, y_range, line_color in (
                (self.left_line, self.left_gate_y, "#18c964"),
                (self.right_line, self.right_gate_y, "#ef4444"),
            ):
                if x is None:
                    continue
                sx = self.offset_x + x * self.scale_x
                top = 0 if y_range is None else y_range[0]
                bottom = height - 1 if y_range is None else y_range[1]
                self.canvas.create_line(
                    sx, self.offset_y + top * self.scale_y,
                    sx, self.offset_y + bottom * self.scale_y,
                    fill=line_color, width=4,
                )
            active_line = self.left_line if self.phase in ("left-y",) else self.right_line
            if active_line is not None:
                sx = self.offset_x + active_line * self.scale_x
                for y in self.points:
                    sy = self.offset_y + y * self.scale_y
                    self.canvas.create_oval(sx - 6, sy - 6, sx + 6, sy + 6, fill="#ffffff")
            messages = {
                "left-x": "点击设置绿线（左门）的位置。",
                "right-x": "点击设置红线（右门）的位置。",
                "left-y": "在绿线附近点击上、下两个边界点。",
                "right-y": "在红线附近点击上、下两个边界点。",
                "done": "门线设置完成，点击确认保存。",
            }
            self.hint.configure(text=messages[self.phase])

    def screen_point(self, point):
        return (
            self.offset_x + point[0] * self.scale_x,
            self.offset_y + point[1] * self.scale_y,
        )

    def confirm(self):
        if self.config.get("counting_mode", "gates") == "region":
            probe = SourceState(
                name=self.config.get("name", "Source"),
                window_name="setup",
                capture=cv2.VideoCapture(),
                frame_width=self.frame.shape[1],
                frame_height=self.frame.shape[0],
                region_click_points=self.region,
            )
            error = validate_region(probe)
            probe.capture.release()
            if error:
                messagebox.showerror("区域无效", error, parent=self.window)
                return
            self.result = {"region": self.region}
        else:
            probe = SourceState(
                name=self.config.get("name", "Source"),
                window_name="setup",
                capture=cv2.VideoCapture(),
                frame_width=self.frame.shape[1],
                frame_height=self.frame.shape[0],
                left_line=self.left_line,
                right_line=self.right_line,
                left_gate_y=self.left_gate_y,
                right_gate_y=self.right_gate_y,
            )
            error = validate_line_positions(probe) or validate_gate_positions(probe)
            probe.capture.release()
            if error:
                messagebox.showerror("门线无效", error, parent=self.window)
                return
            self.result = {
                "left_line": self.left_line,
                "right_line": self.right_line,
                "left_gate_y": list(self.left_gate_y) if self.left_gate_y else None,
                "right_gate_y": list(self.right_gate_y) if self.right_gate_y else None,
            }
        self.window.destroy()

    def cancel(self):
        self.result = None
        self.window.destroy()


class PeopleCounterApp:
    BLUE = "#1565c0"
    DARK_BLUE = "#0d47a1"
    WHITE = "#ffffff"
    PANEL = "#f7f9fc"

    def __init__(self, root, config_path=None):
        if tk is None:
            raise RuntimeError("Tkinter is not available; run with --cli for command-line mode")
        self.root = root
        self.config_path = Path(config_path or default_gui_config_path())
        self.config = load_gui_config(self.config_path)
        self.sources = []
        self.source_vars = {}
        self.tiles = []
        self.rows = []
        self.running = False
        self.after_id = None
        self.frame_index = 0
        self.debug_logs = bool(self.config.get("mode") == "test")
        self.log_stream = None
        self.loading = False
        self.loading_messages = queue.Queue()
        self.loading_thread = None
        self.last_count_signature = ()
        self.last_count_log_at = None
        self.declined_reset_date = ""
        self.expanded_tile = None
        self.expanded_source = None
        self.expanded_tile_frame = None
        self.root.title("在船人员智能监测系统")
        self.root.geometry("1280x800")
        self.root.minsize(980, 650)
        self.root.protocol("WM_DELETE_WINDOW", self.exit_system)
        self.root.configure(bg=self.PANEL)
        self._build_layout()
        self.show_home()

    def _build_layout(self):
        header = tk.Frame(self.root, bg=self.BLUE, height=62)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(
            header, text="在船人员智能监测系统",
            font=("Segoe UI", 18, "bold"), fg="white", bg=self.BLUE,
        ).pack(side="left", padx=22)
        self.header_status = tk.Label(
            header, text="就绪", fg="#e3f2fd", bg=self.BLUE,
            font=("Segoe UI", 10),
        )
        self.header_status.pack(side="right", padx=22)

        body = tk.Frame(self.root, bg=self.PANEL)
        body.pack(fill="both", expand=True)
        nav = tk.Frame(body, width=154, bg=self.DARK_BLUE)
        nav.pack(side="left", fill="y")
        nav.pack_propagate(False)
        for text, command in (
            ("部署", self.show_deploy),
            ("运行", self.start_run_page),
        ):
            tk.Button(
                nav, text=text, command=command, relief="flat",
                bg=self.DARK_BLUE, fg="white", activebackground=self.BLUE,
                activeforeground="white", font=("Segoe UI", 12, "bold"),
                height=3, cursor="hand2",
            ).pack(fill="x", padx=8, pady=5)
        self.boat_summary_frame = tk.LabelFrame(
            nav,
            text="各船当前人数",
            bg=self.DARK_BLUE,
            fg="white",
            bd=1,
            padx=6,
            pady=6,
            font=("Segoe UI", 10, "bold"),
        )
        self.boat_summary_frame.pack(fill="both", expand=True, padx=6, pady=12)
        self.boat_summary_labels = {}
        self.refresh_boat_summary()
        navigation_footer = tk.Frame(nav, bg=self.DARK_BLUE)
        navigation_footer.pack(side="bottom", fill="x", pady=(12, 8))
        tk.Button(
            navigation_footer, text="结束", command=self.end, relief="flat",
            bg="#b71c1c", fg="white", activebackground="#d32f2f",
            activeforeground="white", font=("Segoe UI", 11, "bold"),
            height=2, cursor="hand2",
        ).pack(fill="x", padx=8, pady=4)
        tk.Button(
            navigation_footer, text="退出系统", command=self.exit_system, relief="flat",
            bg="#455a64", fg="white", activebackground="#607d8b",
            activeforeground="white", font=("Segoe UI", 11, "bold"),
            height=2, cursor="hand2",
        ).pack(fill="x", padx=8, pady=4)
        self.content = tk.Frame(body, bg=self.WHITE)
        self.content.pack(side="left", fill="both", expand=True)

    def refresh_boat_summary(self, sources=None):
        if sources is None:
            boat_names = []
            for config in self.config.get("sources", []):
                name = config.get("boat_name") or "未命名船只"
                if name not in boat_names:
                    boat_names.append(name)
            totals = {
                name: (0, 0, 0)
                for name in boat_names
            }
        else:
            totals = counts_by_boat(sources)
        if not totals:
            totals = {"尚未配置船只": (0, 0, 0)}
        for name in set(self.boat_summary_labels) - set(totals):
            self.boat_summary_labels.pop(name).destroy()
        for name, (count_in, count_out, current) in totals.items():
            text = (
                f"{name}\n上船 {count_in} 人  下船 {count_out} 人\n"
                f"当前船上 {current} 人"
            )
            value = self.boat_summary_labels.get(name)
            if value is None:
                value = tk.Label(
                    self.boat_summary_frame,
                    text=text,
                    bg="#5f6b76",
                    fg="white",
                    font=("Segoe UI", 9),
                    justify="left",
                    anchor="w",
                    highlightbackground="#8a99a6",
                    highlightthickness=1,
                    padx=6,
                    pady=5,
                )
                value.pack(fill="x", pady=4)
                self.boat_summary_labels[name] = value
            else:
                value.configure(text=text)

    def clear_content(self):
        if hasattr(self, "deploy_canvas"):
            try:
                self.deploy_canvas.unbind_all("<MouseWheel>")
            except tk.TclError:
                pass
        for child in self.content.winfo_children():
            child.destroy()

    def show_home(self):
        self.clear_content()
        tk.Label(
            self.content, text="在船人员智能监测系统",
            font=("Segoe UI", 24, "bold"), bg=self.WHITE, fg="#12304a",
        ).pack(pady=(80, 12))
        tk.Label(
            self.content,
            text="点击“部署”添加并初始化最多 9 路视频源，完成后点击“运行”开始监测。",
            font=("Segoe UI", 12), bg=self.WHITE, fg="#526579",
        ).pack()
        ttk.Button(self.content, text="开始部署", command=self.show_deploy).pack(pady=30)

    def show_deploy(self):
        if self.running or self.loading:
            self.header_status.configure(
                text="运行中：请先点击“结束”再重新部署"
            )
            self.start_run_page()
            return
        self.stop()
        self.clear_content()
        top = tk.Frame(self.content, bg=self.WHITE)
        top.pack(fill="x", padx=24, pady=(18, 8))
        tk.Label(top, text="部署 · 视频源与计数方式",
                 font=("Segoe UI", 18, "bold"), bg=self.WHITE).pack(anchor="w")
        mode_frame = tk.LabelFrame(self.content, text="运行类型", bg=self.WHITE)
        mode_frame.pack(fill="x", padx=24, pady=8)
        self.deploy_mode = tk.StringVar(value=self.config.get("mode", "actual"))
        ttk.Radiobutton(
            mode_frame, text="测试（保留运行日志）", variable=self.deploy_mode,
            value="test",
        ).pack(side="left", padx=12, pady=8)
        ttk.Radiobutton(
            mode_frame, text="实际运行（仅显示人数）", variable=self.deploy_mode,
            value="actual",
        ).pack(side="left", padx=12, pady=8)
        self.reset_time = tk.StringVar(
            value=self.config.get("daily_reset_time", "00:00")
        )
        tk.Label(
            mode_frame, text="每日清零时间（HH:MM）", bg=self.WHITE
        ).pack(side="left", padx=(24, 4), pady=8)
        ttk.Entry(
            mode_frame, textvariable=self.reset_time, width=7
        ).pack(side="left", padx=4, pady=8)
        self.model_mode = tk.StringVar(
            value=self.config.get("model_mode", "shared")
        )
        tk.Label(
            mode_frame, text="模型加载", bg=self.WHITE
        ).pack(side="left", padx=(24, 4), pady=8)
        ttk.Radiobutton(
            mode_frame,
            text="共享模型（推荐）",
            variable=self.model_mode,
            value="shared",
        ).pack(side="left", padx=4, pady=8)
        ttk.Radiobutton(
            mode_frame,
            text="每路独立模型",
            variable=self.model_mode,
            value="independent",
        ).pack(side="left", padx=4, pady=8)
        self.count_resume_mode = tk.StringVar(value="resume")
        count_frame = tk.LabelFrame(
            self.content, text="重新部署后的原有人数处理", bg=self.WHITE
        )
        count_frame.pack(fill="x", padx=24, pady=8)
        ttk.Radiobutton(
            count_frame,
            text="断点续测：保留之前的上船、下船及在船人数",
            variable=self.count_resume_mode,
            value="resume",
        ).pack(side="left", padx=12, pady=8)
        ttk.Radiobutton(
            count_frame,
            text="重新部署：将所有记录人数清零",
            variable=self.count_resume_mode,
            value="clear",
        ).pack(side="left", padx=12, pady=8)
        self.rows_area = tk.Frame(self.content, bg=self.WHITE)
        self.rows_area.pack(fill="both", expand=True, padx=24, pady=8)
        self.rows_area.grid_propagate(False)
        self.deploy_canvas = tk.Canvas(
            self.rows_area,
            bg=self.WHITE,
            highlightthickness=0,
        )
        deploy_scrollbar = ttk.Scrollbar(
            self.rows_area,
            orient="vertical",
            command=self.deploy_canvas.yview,
        )
        self.deploy_canvas.configure(yscrollcommand=deploy_scrollbar.set)
        deploy_scrollbar.pack(side="right", fill="y")
        self.deploy_canvas.pack(side="left", fill="both", expand=True)
        self.rows_area = tk.Frame(
            self.deploy_canvas, bg=self.WHITE
        )
        self.deploy_rows_window = self.deploy_canvas.create_window(
            (0, 0),
            window=self.rows_area,
            anchor="nw",
        )
        self.rows_area.bind(
            "<Configure>",
            lambda _event: self.deploy_canvas.configure(
                scrollregion=self.deploy_canvas.bbox("all")
            ),
        )
        self.deploy_canvas.bind(
            "<Configure>",
            lambda event: self.deploy_canvas.itemconfigure(
                self.deploy_rows_window,
                width=event.width,
            ),
        )
        self.deploy_canvas.bind_all(
            "<MouseWheel>",
            self.scroll_deploy_rows,
        )
        self.rows = []
        saved = self.config.get("sources") or [
            {"boat_name": "船只 1", "name": "摄像头 1", "kind": "usb", "location": "0",
             "counting_mode": "gates", "entry_direction": "left-to-right"}
        ]
        for config in saved[:MAX_GUI_SOURCES]:
            self.add_source_row(config)
        actions = tk.Frame(self.content, bg=self.WHITE)
        actions.pack(fill="x", padx=24, pady=14)
        ttk.Button(actions, text="+ 添加视频源", command=self.add_source_row).pack(side="left")
        ttk.Button(actions, text="完成部署", command=self.deploy).pack(side="right")
        self.header_status.configure(text="配置部署")

    def scroll_deploy_rows(self, event):
        if hasattr(self, "deploy_canvas") and self.deploy_canvas.winfo_exists():
            self.deploy_canvas.yview_scroll(
                -1 if event.delta > 0 else 1,
                "units",
            )

    def add_source_row(self, source_config=None):
        if len(self.rows) >= MAX_GUI_SOURCES:
            messagebox.showwarning("最多 9 路", "3×3 画面网格最多支持 9 路视频源。")
            return
        config = source_config if isinstance(source_config, dict) else {}
        row = tk.LabelFrame(
            self.rows_area, text=f"视频源 {len(self.rows) + 1}",
            bg=self.WHITE, padx=8, pady=6,
        )
        row.pack(fill="x", pady=4)
        fields_area = tk.Frame(row, bg=self.WHITE)
        fields_area.pack(fill="x")
        actions_area = tk.Frame(row, bg=self.WHITE)
        actions_area.pack(fill="x", pady=(4, 0))
        values: dict = {
            "boat_name": tk.StringVar(value=config.get(
                "boat_name",
                "船只 1",
            )),
            "name": tk.StringVar(value=config.get("name", f"摄像头 {len(self.rows) + 1}")),
            "kind": tk.StringVar(value=GUI_KIND_LABELS.get(
                config.get("kind", "usb"), GUI_KIND_LABELS["usb"]
            )),
            "location": tk.StringVar(value=config.get("location", "0")),
            "counting_mode": tk.StringVar(value=GUI_MODE_LABELS.get(
                config.get("counting_mode", "gates"), GUI_MODE_LABELS["gates"]
            )),
            "entry_direction": tk.StringVar(value=GUI_DIRECTION_LABELS.get(
                config.get("entry_direction", "left-to-right"),
                GUI_DIRECTION_LABELS["left-to-right"],
            )),
            "imgsz": tk.StringVar(value=str(config.get("imgsz", 1280))),
        }
        fields = (
            ("船只名称", "boat_name", "entry", (), 14),
            ("出入口名称", "name", "entry", (), 15),
            ("对象类型", "kind", "combo", tuple(GUI_KIND_LABELS.values()), 13),
            ("路径 / RTSP / USB 索引", "location", "entry", (), 35),
            ("计数模式", "counting_mode", "combo", tuple(GUI_MODE_LABELS.values()), 10),
            ("进入方向", "entry_direction", "combo",
             tuple(GUI_DIRECTION_LABELS.values()), 16),
            ("推理尺寸", "imgsz", "combo", ("640", "960", "1280"), 8),
        )
        for label, key, widget_type, choices, width in fields:
            frame = tk.Frame(fields_area, bg=self.WHITE)
            frame.pack(side="left", padx=5)
            tk.Label(frame, text=label, bg=self.WHITE).pack(anchor="w")
            if widget_type == "combo":
                widget = ttk.Combobox(
                    frame, textvariable=values[key], values=choices,
                    width=width, state="readonly",
                )
            else:
                widget = ttk.Entry(frame, textvariable=values[key], width=width)
            widget.pack()
        ttk.Button(
            actions_area,
            text="选择文件/目录",
            command=lambda v=values["location"]: self.browse_source(v),
        ).pack(side="left", padx=5)
        ttk.Button(
            actions_area,
            text="删除",
            command=lambda r=row: self.remove_source_row(r),
        ).pack(side="left", padx=5)
        values["_frame"] = row
        values["_saved"] = config
        values["_coordinates"] = {
            key: config.get(key)
            for key in (
                "left_line", "right_line", "left_gate_y", "right_gate_y", "region"
            )
        }
        values["_deploy_button"] = ttk.Button(
            actions_area,
            text="部署此路",
            command=lambda values=values: self.deploy_source_row(values),
        )
        values["_deploy_button"].pack(side="right", padx=5)
        values["_deployed"] = self._has_valid_coordinates(
            config, config.get("counting_mode", "gates")
        )
        self.update_source_row_status(values)
        self.rows.append(values)

    @staticmethod
    def _has_valid_coordinates(config, counting_mode):
        if counting_mode == "region":
            return len(config.get("region") or []) >= 3
        return all(
            config.get(key) is not None
            for key in (
                "left_line",
                "right_line",
                "left_gate_y",
                "right_gate_y",
            )
        )

    def update_source_row_status(self, values):
        if values["_deployed"]:
            values["_deploy_button"].configure(text="此路已部署")
            values["_frame"].configure(fg="#087830")
        else:
            values["_deploy_button"].configure(text="部署此路")
            values["_frame"].configure(fg="#263238")

    def deploy_source_row(self, values):
        try:
            item = self.collect_source_row(values)
            capture, _video_files, _fallback = open_gui_capture(item)
            try:
                ret, frame = capture.read()
                if not ret or frame is None:
                    raise RuntimeError(f"{item['name']}: 无法读取首帧")
                saved = values["_saved"]
                if (
                    self._has_valid_coordinates(saved, item["counting_mode"])
                    and saved.get("counting_mode") == item["counting_mode"]
                    and messagebox.askyesno(
                        "复用坐标",
                        f"{item['name']} 已有保存的门线/区域，是否直接使用？\n"
                        "选择“否”可重新定位。",
                        parent=self.root,
                    )
                ):
                    coordinates = {
                        key: saved.get(key)
                        for key in (
                            "left_line",
                            "right_line",
                            "left_gate_y",
                            "right_gate_y",
                            "region",
                        )
                    }
                else:
                    editor = CoordinateEditor(self.root, item, frame, saved)
                    coordinates = editor.show()
                    if coordinates is None:
                        return
                values["_coordinates"] = coordinates
                values["_deployed"] = True
                values["_saved"] = {**item, **coordinates}
                self.update_source_row_status(values)
                self.header_status.configure(
                    text=f"{item['name']} 部署完成，请继续部署下一路"
                )
            finally:
                capture.release()
        except (ValueError, RuntimeError, FileNotFoundError) as error:
            messagebox.showerror("部署失败", str(error), parent=self.root)

    def collect_source_row(self, row):
        config = {
            "boat_name": row["boat_name"].get().strip(),
            "name": row["name"].get().strip(),
            "kind": reverse_gui_label(GUI_KIND_LABELS, row["kind"].get(), "usb"),
            "location": row["location"].get().strip(),
            "counting_mode": reverse_gui_label(
                GUI_MODE_LABELS, row["counting_mode"].get(), "gates"
            ),
            "entry_direction": reverse_gui_label(
                GUI_DIRECTION_LABELS,
                row["entry_direction"].get(),
                "left-to-right",
            ),
            "imgsz": int(row["imgsz"].get()),
        }
        if not config["boat_name"]:
            raise ValueError("每一路视频必须先选择或输入船只名称")
        if not config["name"]:
            raise ValueError("每个出入口必须有名称")
        if not config["location"] and config["kind"] != "usb":
            raise ValueError(f"{config['name']}: 请输入文件路径或 RTSP 地址")
        return config

    def remove_source_row(self, frame):
        for row in list(self.rows):
            if row["_frame"] is frame:
                self.rows.remove(row)
                break
        frame.destroy()

    def browse_source(self, variable):
        path = filedialog.askopenfilename(
            title="选择录像文件",
            filetypes=(("Video", "*.mp4 *.avi *.mkv *.mov *.ts"), ("All files", "*.*")),
        )
        if not path:
            path = filedialog.askdirectory(title="选择录像文件夹")
        if path:
            variable.set(path)

    def collect_source_rows(self):
        result = []
        for row in self.rows:
            config = self.collect_source_row(row)
            if not row["_deployed"]:
                raise ValueError(
                    f"{config['name']} 尚未部署，请先点击“部署此路”"
                )
            config.update(
                {
                    key: value
                    for key, value in row["_coordinates"].items()
                    if value is not None
                }
            )
            result.append(config)
        if not result:
            raise ValueError("请至少添加一路视频源")
        if len(result) > MAX_GUI_SOURCES:
            raise ValueError("最多支持 9 路视频源")
        return result

    def deploy(self):
        try:
            configs = self.collect_source_rows()
            reset_time = self.reset_time.get().strip()
            datetime.strptime(reset_time, "%H:%M")
            existing_by_key = {
                source_config_key(item): item
                for item in self.config.get("sources", [])
            }
            deployed = []
            for item in configs:
                saved = existing_by_key.get(source_config_key(item), {})
                should_resume = self.count_resume_mode.get() == "resume"
                deployed.append(
                    {
                        **item,
                        "visible": True,
                        "count_in": (
                            int(saved.get("count_in", 0) or 0)
                            if should_resume
                            else 0
                        ),
                        "count_out": (
                            int(saved.get("count_out", 0) or 0)
                            if should_resume
                            else 0
                        ),
                    }
                )
        except (ValueError, RuntimeError, FileNotFoundError) as error:
            messagebox.showerror("部署失败", str(error), parent=self.root)
            return

        self.config = {
            "mode": self.deploy_mode.get(),
            "sources": deployed,
            "daily_reset_time": reset_time,
            "last_reset_date": (
                self.config.get("last_reset_date", "")
                if self.count_resume_mode.get() == "resume"
                else ""
            ),
            "model_mode": self.model_mode.get(),
        }
        self.debug_logs = self.deploy_mode.get() == "test"
        save_gui_config(self.config, self.config_path)
        self.refresh_boat_summary()
        self.header_status.configure(text="部署完成，点击“运行”")
        messagebox.showinfo(
            "部署完成",
            f"已保存 {len(deployed)} 路视频源的名称与坐标。\n请点击左侧“运行”开始。",
            parent=self.root,
        )
        self.start_run_page()

    def start_run_page(self):
        if self.running:
            self.header_status.configure(text="监测仍在运行")
            return
        self.stop()
        if not self.config.get("sources"):
            self.show_deploy()
            return
        self.clear_content()
        selector = tk.Frame(self.content, bg=self.WHITE)
        selector.pack(fill="x", padx=12, pady=10)
        self.source_vars = {}
        tk.Label(
            selector, text="显示视频源：", bg=self.WHITE,
            font=("Segoe UI", 11, "bold"),
        ).pack(side="left")
        for config in self.config["sources"]:
            config_key = source_config_key(config)
            variable = tk.BooleanVar(value=config.get("visible", True))
            self.source_vars[config_key] = variable
            ttk.Checkbutton(
                selector,
                text=f"{config.get('boat_name', '未命名船只')} / {config['name']}",
                variable=variable,
                command=lambda key=config_key: self.sync_source_visibility(key),
            ).pack(side="left", padx=6)
        self.run_button = ttk.Button(
            selector, text="开始运行", command=self.run
        )
        self.run_button.pack(side="right")
        self.grid_frame = tk.Frame(self.content, bg="#111827")
        self.grid_frame.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.grid_frame.grid_propagate(False)
        for row in range(3):
            self.grid_frame.rowconfigure(row, weight=1, uniform="monitor-row")
        for column in range(3):
            self.grid_frame.columnconfigure(column, weight=1, uniform="monitor-column")
        self.tiles = []
        self.tile_sources = [None] * MAX_GUI_SOURCES
        self.tile_frames: list = [None] * MAX_GUI_SOURCES
        self.expanded_tile = None
        self.expanded_source = None
        self.expanded_image = None
        for index in range(9):
            tile = tk.Frame(self.grid_frame, bg="#1f2937", highlightbackground="#374151", highlightthickness=1)
            tile.grid(row=index // 3, column=index % 3, sticky="nsew", padx=2, pady=2)
            tile.pack_propagate(False)
            label = tk.Label(tile, text=f"画面 {index + 1}", bg="#1f2937", fg="#d1d5db")
            label.pack(fill="both", expand=True)
            label.bind("<Button-1>", lambda _event, slot=index: self.toggle_tile(slot))
            tile.bind("<Button-1>", lambda _event, slot=index: self.toggle_tile(slot))
            self.tiles.append(label)
            self.tile_frames[index] = tile
        self.header_status.configure(text="选择要显示的视频源并开始运行")

    def sync_source_visibility(self, config_key):
        variable = self.source_vars.get(config_key)
        if variable is None:
            return
        visible = bool(variable.get())
        for config in self.config["sources"]:
            if source_config_key(config) == config_key:
                config["visible"] = visible
                break
        for source in self.sources:
            if source_config_key(source.source_config) != config_key:
                continue
            source.visible = visible
            if not visible and self.expanded_source is source:
                self.close_expanded_tile()
        save_gui_config(self.config, self.config_path)
        if self.running:
            self.header_status.configure(
                text="显示视频源已更新；隐藏的视频仍继续计数"
            )

    def toggle_tile(self, tile_index):
        source = self.tile_sources[tile_index] if tile_index < len(self.tile_sources) else None
        if source is None:
            return
        if self.expanded_tile == tile_index:
            self.close_expanded_tile()
            return
        self.expanded_tile = tile_index
        self.expanded_source = source
        existing_overlay = self.expanded_tile_frame
        if existing_overlay is not None and existing_overlay.winfo_exists():
            existing_overlay.destroy()
        self.expanded_tile_frame = tk.Frame(self.grid_frame, bg="#111827")
        self.expanded_tile_frame.place(
            relx=0, rely=0, relwidth=1, relheight=1
        )
        self.expanded_label = tk.Label(
            self.expanded_tile_frame,
            bg="#111827",
            fg="white",
            text=f"{source.name}\n再次点击退出放大",
            cursor="hand2",
        )
        self.expanded_label.pack(fill="both", expand=True)
        self.expanded_label.bind("<Button-1>", lambda _event: self.close_expanded_tile())
        self.expanded_tile_frame.lift()
        self.expanded_tile_frame.bind(
            "<Button-1>", lambda _event: self.close_expanded_tile()
        )

    def close_expanded_tile(self):
        self.expanded_tile = None
        self.expanded_source = None
        self.expanded_image = None
        overlay = getattr(self, "expanded_tile_frame", None)
        if overlay is not None:
            if overlay.winfo_exists():
                overlay.destroy()
            self.expanded_tile_frame = None

    def run(self):
        if self.running or self.loading:
            return
        selected = []
        try:
            for config in self.config["sources"]:
                key = source_config_key(config)
                config["visible"] = bool(self.source_vars[key].get())
                if config["visible"]:
                    selected.append(config)
            if not selected:
                raise ValueError("请至少选择一路显示的视频源")
            weights = bundled_resource_path("yolov8n.pt")
            if not weights.is_file():
                raise FileNotFoundError(f"模型文件不存在: {weights}")
        except (ValueError, RuntimeError, FileNotFoundError) as error:
            messagebox.showerror("运行失败", str(error), parent=self.root)
            return
        save_gui_config(self.config, self.config_path)
        self.loading = True
        self.run_button.configure(state="disabled", text="正在加载…")
        self.root.configure(cursor="watch")
        self.header_status.configure(text="正在打开视频源并加载检测模型…")
        self.header_status.configure(text="正在初始化，请稍候…")
        self.loading_messages = queue.Queue()
        self.loading_thread = threading.Thread(
            target=self._prepare_run,
            args=(weights,),
            daemon=True,
        )
        self.loading_thread.start()
        self.root.after(50, self._poll_loading)

    def _prepare_run(self, weights):
        loaded_sources = []
        shared_model = None
        try:
            if self.config.get("model_mode", "shared") == "shared":
                self.loading_messages.put(("message", "正在加载共享 YOLO 模型…"))
                shared_model = YOLO(str(weights))
            for index, config in enumerate(self.config["sources"], start=1):
                self.loading_messages.put(
                    (
                        "message",
                    f"正在打开 {index}/{len(self.config['sources'])}：{config['name']}",
                    )
                )
                source = source_from_gui_config(config, weights)
                source.visible = config.get("visible", True)
                if shared_model is not None:
                    source.model = shared_model
                    source.byte_tracker = create_byte_tracker()
                else:
                    self.loading_messages.put(
                        (
                            "message",
                            f"正在加载模型 {index}/{len(self.config['sources'])}："
                            f"{config['name']}",
                        )
                    )
                    source.model = YOLO(str(weights))
                    if source.detail_assist:
                        source.byte_tracker = create_byte_tracker()
                loaded_sources.append(source)
        except Exception as error:
            for source in loaded_sources:
                source.capture.release()
            self.loading_messages.put(("error", error))
            return
        self.loading_messages.put(("ready", loaded_sources))

    def _poll_loading(self):
        try:
            while True:
                event, payload = self.loading_messages.get_nowait()
                if event == "message":
                    self._set_loading_message(payload)
                elif event == "error":
                    self._run_failed(payload)
                elif event == "ready":
                    self._run_ready(payload)
        except queue.Empty:
            pass
        if (
            self.loading
            or (
                self.loading_thread is not None
                and self.loading_thread.is_alive()
            )
        ):
            self.root.after(50, self._poll_loading)

    def _set_loading_message(self, message):
        self.header_status.configure(text=message)

    def _run_failed(self, error):
        self.loading = False
        self.root.configure(cursor="")
        if hasattr(self, "run_button") and self.run_button.winfo_exists():
            self.run_button.configure(state="normal", text="开始运行")
        self.header_status.configure(text="启动失败")
        messagebox.showerror("运行失败", str(error), parent=self.root)

    def _run_ready(self, loaded_sources):
        if not self.loading:
            for source in loaded_sources:
                source.capture.release()
            return
        self.loading = False
        self.sources = loaded_sources
        self.last_count_signature = tuple(
            (source_config_key(source.source_config), source.count_in, source.count_out)
            for source in self.sources
        )
        self.count_log_dir = self.config_path.parent / "count_logs"
        cleanup_count_logs(self.count_log_dir)
        self.last_count_log_at = None
        if self.debug_logs:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_stream = (self.config_path.parent / "people_counter_test.log").open(
                "a", encoding="utf-8"
            )
        self.root.configure(cursor="")
        if hasattr(self, "run_button") and self.run_button.winfo_exists():
            self.run_button.configure(state="disabled", text="运行中")
        save_gui_config(self.config, self.config_path)
        self.running = True
        self.header_status.configure(text=f"运行中 · {'测试' if self.debug_logs else '实际运行'}")
        self.tick()

    def tick(self):
        if not self.running:
            return
        visible_index = 0
        for source in self.sources:
            if not source.active:
                continue
            ret, frame = read_source_frame(source)
            if not ret or frame is None:
                source_kind = str(source.source_config.get("kind", "recording"))
                if source_kind in ("network", "usb") and self.running:
                    if (
                        getattr(source, "last_reconnect_at", 0)
                        and time.monotonic() - source.last_reconnect_at < 2
                    ):
                        continue
                    source.capture.release()
                    try:
                        source.capture, _files, _name = open_gui_capture(
                            source.source_config
                        )
                        source.fps = video_frame_rate(source.capture)
                        source.last_reconnect_at = time.monotonic()
                    except (ValueError, RuntimeError, FileNotFoundError) as error:
                        source.last_reconnect_at = time.monotonic()
                        if source.visible and visible_index < MAX_GUI_SOURCES:
                            self.tiles[visible_index].configure(
                                text=f"{source.name}\n重连中：{error}", image=""
                            )
                    continue
                source.active = False
                if source.visible and visible_index < MAX_GUI_SOURCES:
                    self.tiles[visible_index].configure(
                        text=f"{source.name}\n视频结束", image=""
                    )
                    visible_index += 1
                continue
            try:
                if self.debug_logs and self.log_stream is not None:
                    with redirect_stdout(self.log_stream):
                        rendered = process_source_frame(
                            source, frame, self.sources,
                            debug_counting=True,
                        )
                else:
                    rendered = process_source_frame(
                        source, frame, self.sources,
                        debug_counting=False,
                    )
                if not source.visible or visible_index >= MAX_GUI_SOURCES:
                    continue
                rgb = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)
                tile = self.tiles[visible_index]
                tile_width = max(160, tile.winfo_width() - 2)
                tile_height = max(100, tile.winfo_height() - 2)
                scale = min(tile_width / rgb.shape[1], tile_height / rgb.shape[0])
                image = Image.fromarray(rgb).resize(
                    (max(1, round(rgb.shape[1] * scale)),
                     max(1, round(rgb.shape[0] * scale))),
                    Image.Resampling.LANCZOS,
                )
                photo = ImageTk.PhotoImage(image)
                tile.configure(image=photo, text="")
                tile.image = photo
                self.tile_sources[visible_index] = source
                if self.expanded_tile == visible_index:
                    self.expanded_source = source
                    overlay = self.expanded_tile_frame
                    if overlay is not None and overlay.winfo_exists():
                        expanded_width = max(
                            1, overlay.winfo_width() - 4
                        )
                        expanded_height = max(
                            1, overlay.winfo_height() - 4
                        )
                        expanded_scale = min(
                            expanded_width / rgb.shape[1],
                            expanded_height / rgb.shape[0],
                        )
                        expanded_image = Image.fromarray(rgb).resize(
                            (
                                max(1, round(rgb.shape[1] * expanded_scale)),
                                max(1, round(rgb.shape[0] * expanded_scale)),
                            ),
                            Image.Resampling.LANCZOS,
                        )
                        self.expanded_image = ImageTk.PhotoImage(expanded_image)
                        self.expanded_label.configure(
                            image=self.expanded_image,
                            text="",
                        )
            except Exception as error:
                if source.visible and visible_index < MAX_GUI_SOURCES:
                    self.tiles[visible_index].configure(
                        text=f"{source.name}\n{error}", image=""
                    )
            if source.visible and visible_index < MAX_GUI_SOURCES:
                visible_index += 1
        for index in range(visible_index, MAX_GUI_SOURCES):
            self.tiles[index].configure(text="", image="")
            self.tile_sources[index] = None
        self.refresh_boat_summary(self.sources)
        self.check_daily_reset()
        current_signature = tuple(
            (source_config_key(source.source_config), source.count_in, source.count_out)
            for source in self.sources
        )
        if current_signature != self.last_count_signature:
            persist_source_counts(self.config, self.sources)
            save_gui_config(self.config, self.config_path)
            self.last_count_signature = current_signature
        self.write_count_log_if_due()
        if not any(source.active for source in self.sources):
            self.header_status.configure(
                text="所有录像已完成；运行保持中，等待点击“结束”"
            )
        self.after_id = self.root.after(1, self.tick)

    def check_daily_reset(self, now=None):
        current = now or datetime.now()
        today = current.strftime("%Y-%m-%d")
        reset_time = self.config.get("daily_reset_time", "00:00")
        try:
            hour, minute = (int(part) for part in reset_time.split(":"))
            reset_at = current.replace(
                hour=hour, minute=minute, second=0, microsecond=0
            )
        except (ValueError, TypeError):
            return False
        if (
            self.config.get("last_reset_date") == today
            or self.declined_reset_date == today
            or current < reset_at
        ):
            return False
        current_values = counts_by_boat(self.sources)
        summary = "\n".join(
            f"{boat}: 当前船上 {values[2]} 人"
            for boat, values in current_values.items()
        )
        if not messagebox.askyesno(
            "每日人数清零确认",
            f"已到达每日清零时间 {reset_time}。\n\n{summary}\n\n"
            "确认将所有船只的上船、下船及当前人数重新从 0 开始？",
            parent=self.root,
        ):
            self.declined_reset_date = today
            return False
        reset_counts(self.sources)
        self.config["last_reset_date"] = today
        persist_source_counts(self.config, self.sources)
        save_gui_config(self.config, self.config_path)
        self.last_count_signature = tuple(
            (source_config_key(source.source_config), source.count_in, source.count_out)
            for source in self.sources
        )
        append_boat_count_log(self.count_log_dir, self.sources, current)
        self.last_count_log_at = current
        self.refresh_boat_summary(self.sources)
        return True

    def write_count_log_if_due(self, now=None):
        current = now or datetime.now()
        if (
            self.last_count_log_at is not None
            and (current - self.last_count_log_at).total_seconds()
            < COUNT_LOG_INTERVAL_SECONDS
        ):
            return
        append_boat_count_log(
            getattr(
                self,
                "count_log_dir",
                self.config_path.parent / "count_logs",
            ),
            self.sources,
            current,
        )
        cleanup_count_logs(
            getattr(
                self,
                "count_log_dir",
                self.config_path.parent / "count_logs",
            )
        )
        self.last_count_log_at = current

    def stop(self):
        self.running = False
        self.loading = False
        if self.after_id is not None:
            try:
                self.root.after_cancel(self.after_id)
            except tk.TclError:
                pass
            self.after_id = None
        for source in self.sources:
            try:
                source.capture.release()
            except Exception:
                pass
        if self.sources:
            persist_source_counts(self.config, self.sources)
            save_gui_config(self.config, self.config_path)
        self.sources = []
        self.close_expanded_tile()
        self.refresh_boat_summary()
        if self.log_stream is not None:
            self.log_stream.close()
            self.log_stream = None
        if hasattr(self, "header_status"):
            self.header_status.configure(text="已停止")

    def end(self):
        self.stop()
        self.show_deploy()

    def exit_system(self):
        self.stop()
        self.close_expanded_tile()
        self.root.destroy()


def gui_main():
    if tk is None:
        raise RuntimeError("Tkinter is unavailable; install a Python distribution with Tk support")
    root = tk.Tk()
    PeopleCounterApp(root)
    root.mainloop()


def cli_main():
    parser = argparse.ArgumentParser(
        description="YOLO people counter with gates or a single polygon region",
        epilog=(
            'Example: python people_counter_dual_gate.py '
            '--source "H:\\新大洋视频\\20261020（2路视频）\\船坞西3_20261023160032" '
            '--source "H:\\新大洋视频\\20261020（2路视频）\\船坞东2_20261023155926" '
            '--entry-direction left-to-right --entry-direction left-to-right '
            '--source-lines 150,450 --source-lines 220,520. '
            'For polygon counting, use --counting-mode region and draw one area at startup.'
        ),
    )
    parser.add_argument(
        "--source",
        action="append",
        help="camera index or video path; repeat this option to add more sources",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=str(bundled_resource_path("yolov8n.pt")),
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.1,
        help="person detection threshold; 0.1 enables ByteTrack low-confidence recovery",
    )
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1280,
        help="inference image size; larger values can improve small/occluded person detection",
    )
    parser.add_argument(
        "--debug-counting",
        action="store_true",
        help="print per-frame track boxes, video positions and crossing diagnostics",
    )
    parser.add_argument(
        "--gate-assist-source",
        action="append",
        type=int,
        metavar="INDEX",
        help=(
            "enable additional gate-area detection for this 1-based source index; "
            "repeat to enable multiple sources (slower, disabled by default)"
        ),
    )
    parser.add_argument(
        "--source-lines",
        action="append",
        type=parse_source_lines,
        metavar="LEFT,RIGHT",
        help="left and right x positions for this source; repeat in --source order",
    )
    parser.add_argument(
        "--counting-mode",
        action="append",
        choices=("gates", "region", "zones"),
        metavar="MODE",
        help=(
            "counting algorithm for each source in --source order; "
            "region enables single-polygon counting (zones is a compatibility alias)"
        ),
    )
    parser.add_argument(
        "--source-region",
        "--source-zones",
        dest="source_regions",
        action="append",
        type=parse_source_region_config,
        metavar="INDEX:x1,y1;x2,y2;x3,y3;...",
        help=(
            "preconfigured single polygon for a 1-based source index; "
            "omit it to draw the region interactively"
        ),
    )
    parser.add_argument(
        "--entry-direction",
        action="append",
        choices=(
            "left-to-right",
            "right-to-left",
            "top-to-bottom",
            "bottom-to-top",
            "into-region",
            "out-of-region",
            "a-to-c",
            "c-to-a",
        ),
        metavar="DIRECTION",
        help=(
            "direction counted as entry for each source; gates use left/right "
            "and region mode uses a physical motion direction such as "
            "left-to-right or top-to-bottom"
        ),
    )
    parser.add_argument(
        "--left-line",
        type=int,
        help="default left-line x coordinate for every source (otherwise click to set)",
    )
    parser.add_argument(
        "--right-line",
        type=int,
        help="default right-line x coordinate for every source (otherwise click to set)",
    )
    args = parser.parse_args()

    weights_path = Path(args.weights).expanduser().resolve()
    if not weights_path.is_file():
        parser.error(
            f"model file not found: {weights_path}\n"
            "Copy the complete PeopleCounter folder to the target computer "
            "and confirm _internal\\yolov8n.pt exists."
        )

    if (args.left_line is not None or args.right_line is not None) and args.source_lines:
        parser.error("--source-lines cannot be combined with --left-line or --right-line")

    source_args = args.source or ["0"]
    gate_assist_sources = set(args.gate_assist_source or [])
    if any(index < 1 or index > len(source_args) for index in gate_assist_sources):
        parser.error("--gate-assist-source must be a 1-based index of a configured source")

    configured_regions = dict(args.source_regions or [])
    if len(configured_regions) != len(args.source_regions or []):
        parser.error("--source-region cannot configure the same source more than once")
    if any(index > len(source_args) for index in configured_regions):
        parser.error("--source-region index must identify a configured source")

    if args.counting_mode:
        if len(args.counting_mode) != len(source_args):
            parser.error(
                f"provide one --counting-mode for each --source "
                f"({len(source_args)} sources, {len(args.counting_mode)} modes)"
            )
        counting_modes = [
            "region" if mode == "zones" else mode for mode in args.counting_mode
        ]
    else:
        counting_modes = [
            "region" if index in configured_regions else "gates"
            for index in range(1, len(source_args) + 1)
        ]
    for index, mode in enumerate(counting_modes, start=1):
        if index in gate_assist_sources and mode == "region":
            parser.error("--gate-assist-source is only available in gates mode")
        if index in configured_regions and mode != "region":
            parser.error("--source-region can only be used in region mode")

    if args.entry_direction and len(args.entry_direction) != len(source_args):
        parser.error(
            f"provide one --entry-direction for each --source "
            f"({len(source_args)} sources, {len(args.entry_direction)} directions)"
        )
    entry_directions = args.entry_direction or [
        "left-to-right" if mode == "region" else "left-to-right"
        for mode in counting_modes
    ]
    entry_directions = [
        "left-to-right"
        if direction == "a-to-c"
        or direction == "into-region"
        else "right-to-left"
        if direction == "c-to-a" or direction == "out-of-region"
        else direction
        for direction in entry_directions
    ]
    for index, (mode, direction) in enumerate(
        zip(counting_modes, entry_directions), start=1
    ):
        valid_directions = (
            (
                "left-to-right",
                "right-to-left",
                "top-to-bottom",
                "bottom-to-top",
            )
            if mode == "region"
            else ("left-to-right", "right-to-left")
        )
        if direction not in valid_directions:
            parser.error(
                f"source {index} uses {mode} mode; entry direction must be "
                f"{' or '.join(valid_directions)}"
            )

    if args.source_lines:
        if "region" in counting_modes:
            parser.error("--source-lines cannot be used with region mode")
        if len(args.source_lines) != len(source_args):
            parser.error(
                f"provide one --source-lines for each --source "
                f"({len(source_args)} sources, {len(args.source_lines)} line pairs)"
            )
        source_line_pairs = args.source_lines
    elif args.left_line is not None or args.right_line is not None:
        default_left = 150 if args.left_line is None else args.left_line
        default_right = 450 if args.right_line is None else args.right_line
        if default_left < 0 or default_left >= default_right:
            parser.error("--left-line must be smaller than --right-line")
        source_line_pairs = [(default_left, default_right) for _ in source_args]
    else:
        source_line_pairs = [(None, None) for _ in source_args]
    chinese_font = load_chinese_font(24)
    sources = []

    try:
        for index, source_arg in enumerate(source_args, start=1):
            source_value = parse_source(source_arg)
            video_files = source_video_files(source_arg)
            if Path(source_arg).is_dir() and not video_files:
                raise FileNotFoundError(f"文件夹内未找到支持的视频文件: {source_arg}")
            if video_files:
                capture = cv2.VideoCapture(str(video_files[0]))
                source_name = Path(source_arg).name if Path(source_arg).is_dir() else f"Source {index}"
            elif isinstance(source_value, int):
                if platform.system() == "Windows":
                    capture = cv2.VideoCapture(source_value, cv2.CAP_DSHOW)
                else:
                    capture = cv2.VideoCapture(source_value)
                source_name = f"Source {index}"
            else:
                raise FileNotFoundError(f"未找到视频文件或文件夹: {source_arg}")
            if not capture.isOpened():
                capture.release()
                raise RuntimeError(
                    f"无法打开视频源: {video_files[0] if video_files else source_arg}"
                )
            sources.append(
                SourceState(
                    name=source_name,
                    window_name=f"Video {index}",
                    capture=capture,
                    left_line=source_line_pairs[index - 1][0],
                    right_line=source_line_pairs[index - 1][1],
                    fps=video_frame_rate(capture),
                    entry_direction=entry_directions[index - 1],
                    video_files=video_files,
                    counting_mode=counting_modes[index - 1],
                    region=configured_regions.get(index, []),
                )
            )

        preview_frames = {}
        setup_cancelled = False
        interactive_sources = [
            source
            for source in sources
            if (
                source.counting_mode == "region"
                or source.left_line is None
                or source.right_line is None
                or source.left_gate_y is None
                or source.right_gate_y is None
            )
        ]
        for setup_index, source in enumerate(interactive_sources):
            ret, frame = source.capture.read()
            if not ret or frame is None:
                raise RuntimeError(f"无法读取视频首帧: {source.name}")
            source.frame_width = frame.shape[1]
            source.frame_height = frame.shape[0]
            preview_frames[id(source)] = frame
            cv2.namedWindow(source.window_name)
            source.window_created = True

            if source.counting_mode == "region":
                if source.region:
                    validation_error = validate_configured_region(source)
                    if validation_error is not None:
                        raise ValueError(f"{source.name}: {validation_error}")
                else:
                    source.region_click_points = []
                    cv2.setMouseCallback(
                        source.window_name, make_zone_mouse_callback(source)
                    )
                    while True:
                        frame = preview_frames[id(source)].copy()
                        draw_source_region(frame, source)
                        frame = draw_zone_setup_instructions(
                            frame, source, chinese_font
                        )
                        cv2.imshow(source.window_name, frame)
                        key = cv2.waitKey(20) & 0xFF
                        if key == ord("q"):
                            setup_cancelled = True
                            break
                        if key in (ord("c"), ord("C")):
                            source.region_click_points.clear()
                            source.setup_message = ""
                        elif key in (8, 127):
                            if source.region_click_points:
                                source.region_click_points.pop()
                            source.setup_message = ""
                        elif key in (10, 13, 32):
                            validation_error = validate_region(source)
                            if validation_error is None:
                                source.setup_message = ""
                                break
                            source.setup_message = validation_error
                cv2.destroyWindow(source.window_name)
                source.window_created = False
                if setup_cancelled:
                    break
                continue

            needs_line_setup = (
                source.left_line is None or source.right_line is None
            )
            if source.left_line is None:
                source.left_line = source.frame_width // 3
            if source.right_line is None:
                source.right_line = (source.frame_width * 2) // 3
            if source.frame_width <= MIN_LINE_GAP:
                raise ValueError(
                    f"{source.name}: 视频宽度不足以设置间距至少 "
                    f"{MIN_LINE_GAP} 像素的两条计数线"
                )
            if needs_line_setup:
                cv2.setMouseCallback(
                    source.window_name, make_line_mouse_callback(source)
                )
                while True:
                    frame = preview_frames[id(source)].copy()
                    draw_source_lines(frame, source)
                    frame = draw_setup_instructions(
                        frame,
                        source,
                        setup_index,
                        len(interactive_sources),
                        chinese_font,
                    )
                    cv2.imshow(source.window_name, frame)

                    key = cv2.waitKey(20) & 0xFF
                    if key == ord("q"):
                        setup_cancelled = True
                        break
                    if key in (10, 13, 32):
                        validation_error = validate_line_positions(source)
                        if validation_error is None:
                            source.setup_message = ""
                            break
                        source.setup_message = validation_error
            else:
                validation_error = validate_line_positions(source)
                if validation_error is not None:
                    raise ValueError(f"{source.name}: {validation_error}")

            if not setup_cancelled and (
                source.left_gate_y is None or source.right_gate_y is None
            ):
                source.gate_setup_target = None
                source.gate_click_points = {"left": [], "right": []}
                cv2.setMouseCallback(
                    source.window_name, make_gate_mouse_callback(source)
                )
                while True:
                    frame = preview_frames[id(source)].copy()
                    draw_source_lines(frame, source)
                    frame = draw_gate_setup_points(frame, source)
                    frame = draw_gate_setup_instructions(
                        frame,
                        source,
                        setup_index,
                        len(interactive_sources),
                        chinese_font,
                    )
                    cv2.imshow(source.window_name, frame)

                    key = cv2.waitKey(20) & 0xFF
                    if key == ord("q"):
                        setup_cancelled = True
                        break
                    if key in (ord("g"), ord("G")):
                        source.gate_setup_target = "left"
                        source.left_gate_y = None
                        source.gate_click_points["left"].clear()
                        source.setup_message = ""
                    elif key in (ord("r"), ord("R")):
                        source.gate_setup_target = "right"
                        source.right_gate_y = None
                        source.gate_click_points["right"].clear()
                        source.setup_message = ""
                    elif key in (ord("c"), ord("C")):
                        source.left_gate_y = None
                        source.right_gate_y = None
                        source.gate_click_points = {"left": [], "right": []}
                        source.gate_setup_target = None
                        source.setup_message = ""
                    elif key in (8, 127):
                        if (
                            source.gate_setup_target is not None
                            and source.gate_click_points[source.gate_setup_target]
                        ):
                            source.gate_click_points[
                                source.gate_setup_target
                            ].pop()
                        source.setup_message = ""
                    elif key in (10, 13, 32):
                        validation_error = validate_gate_positions(source)
                        if validation_error is None:
                            source.setup_message = ""
                            break
                        source.setup_message = validation_error

            cv2.destroyWindow(source.window_name)
            source.window_created = False
            if setup_cancelled:
                break

        started = not setup_cancelled
        if started:
            print("计数线或区域设置已确认，正在加载检测模型……")
            for index, source in enumerate(sources, start=1):
                source.model = YOLO(str(weights_path))
                if index in gate_assist_sources:
                    add_gate_assist(
                        source.model, YOLO(str(weights_path)), source,
                        args.conf, args.iou, args.imgsz,
                    )
                    print(f"{source.name}: 已启用门线区域辅助识别，处理速度可能降低")

        while started and any(source.active for source in sources):
            for source in sources:
                if not source.active:
                    continue

                preview_frame = preview_frames.pop(id(source), None)
                if preview_frame is None:
                    ret, frame = read_source_frame(source)
                else:
                    ret, frame = True, preview_frame
                if not ret or frame is None:
                    source.active = False
                    continue
                source.frame_index += 1
                if args.debug_counting:
                    source.debug_frame_context = make_debug_frame_context(source)

                left_line = source.left_line
                right_line = source.right_line
                width = frame.shape[1]
                source.frame_width = width
                source.frame_height = frame.shape[0]
                if (
                    source.counting_mode == "gates"
                    and (right_line is None or left_line is None)
                ):
                    continue
                if (
                    source.counting_mode == "gates"
                    and (left_line < 0 or right_line >= width)
                ):
                    raise ValueError(
                        f"{source.name}: line coordinates ({left_line}, {right_line}) "
                        f"are outside "
                        f"the video width ({width}); adjust --source-lines"
                    )

                if source.model is None:
                    raise RuntimeError(f"{source.name}: 检测模型未加载")
                results = source.model.track(
                    frame,
                    persist=True,
                    tracker=str(Path(__file__).with_name("people_counter_bytetrack.yaml")),
                    classes=[0],
                    conf=args.conf,
                    iou=args.iou,
                    imgsz=args.imgsz,
                    verbose=False,
                )

                if results and len(results) > 0:
                    boxes = results[0].boxes
                    if boxes is not None and len(boxes.xyxy) > 0:
                        ids = boxes.id.int().tolist() if boxes.id is not None else []
                        coordinates = boxes.xyxy.cpu().numpy()
                        update_nested_track_pairs(source, ids, coordinates)
                        if args.debug_counting:
                            log_debug_track_boxes(source, ids, coordinates)

                        for index, box in enumerate(coordinates):
                            x1, y1, x2, y2 = map(int, box)
                            track_id = ids[index] if index < len(ids) else None

                            if track_id is not None:
                                if source.counting_mode == "region":
                                    completed = update_zone_crossing(
                                        source,
                                        track_id,
                                        (x1, y1, x2, y2),
                                        debug_counting=args.debug_counting,
                                    )
                                else:
                                    completed = update_track_crossing(
                                        source,
                                        track_id,
                                        (x1, y1, x2, y2),
                                        left_line,
                                        right_line,
                                        debug_counting=args.debug_counting,
                                    )
                                if completed is not None:
                                    for direction, completed_ids in completed:
                                        crossing_label = "进入" if direction == source.entry_direction else "离开"
                                        total_in = sum(item.count_in for item in sources)
                                        total_out = sum(item.count_out for item in sources)
                                        print(
                                            f"\n{source.name} "
                                            f"IDs:{completed_ids} {crossing_label} "
                                            f"{len(completed_ids)}人 | "
                                            f"本路进入:{source.count_in} "
                                            f"离开:{source.count_out} | "
                                            f"全部合计进入:{total_in} "
                                            f"离开:{total_out}"
                                            + (
                                                f" | {source.debug_frame_context}"
                                                if args.debug_counting
                                                else ""
                                            )
                                        )

                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                            label = f"ID:{track_id}" if track_id is not None else "Person"
                            cv2.putText(
                                frame,
                                label,
                                (x1, max(20, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (255, 255, 255),
                                2,
                            )
                    else:
                        update_nested_track_pairs(source, [], [])
                else:
                    update_nested_track_pairs(source, [], [])

                if source.counting_mode == "region":
                    draw_source_region(frame, source)
                else:
                    draw_source_lines(frame, source)
                total_in, total_out, total_current = total_counts(sources)
                frame = draw_count_overlay(frame, source, sources)
                if not source.window_created:
                    cv2.namedWindow(source.window_name)
                    if source.counting_mode == "gates":
                        cv2.setMouseCallback(
                            source.window_name, make_line_mouse_callback(source)
                        )
                    source.window_created = True
                cv2.imshow(source.window_name, frame)
                print(
                    f"\r总计（{len(sources)}路）| 上船: {total_in}  下船: {total_out}  "
                    f"当前船上人数: {total_current}",
                    end="",
                    flush=True,
                )
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    started = False
                    break
    finally:
        if sources:
            print()
        for source in sources:
            source.capture.release()
        cv2.destroyAllWindows()


def main():
    arguments = sys.argv[1:]
    if "--cli" in arguments:
        sys.argv = [sys.argv[0]] + [
            argument for argument in arguments if argument != "--cli"
        ]
        cli_main()
    elif "--gui" in arguments:
        if arguments != ["--gui"]:
            raise SystemExit("--gui cannot be combined with CLI options")
        gui_main()
    elif arguments:
        cli_main()
    else:
        gui_main()


if __name__ == "__main__":
    main()