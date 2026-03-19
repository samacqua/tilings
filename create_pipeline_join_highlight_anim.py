"""
Create a pipeline-style animation with explicit join highlights.

Compared with `create_pipeline_anim.py`, this keeps the overall multi-step
pipeline feel, but adds:
  1. a pre-pass that previews every future neighbor pairing in BFS order
  2. the existing per-step pair highlight before each actual join
  3. joining-edge highlights during docking
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon
from PIL import Image
from tqdm import tqdm

from create_pipeline_anim import (
    ACTIVE_LINE_COLOR,
    BASE_LINE_COLOR,
    DOCK_LINE_COLOR,
    GHOST_EDGE_COLOR,
    PALETTE,
    bfs_place,
    ease,
    figure_to_image,
    full_line_points,
    line_direction,
)
from grid_samplers import generate_grid_lines
from main import _extreme_vertices, compute_neighbors, create_rhombus, find_intersections


LABEL_COLOR = "#222222"
HIGHLIGHT_PALETTE = ["#3B82F6", "#EF4444", "#10B981", "#A855F7", "#F59E0B", "#EC4899"]
PARENT_ROLE_COLOR = "#22C55E"
MOVING_ROLE_COLOR = "#FACC15"
SPEEDUP_AFTER_COUNT = 5
SINGLE_STEP_FINAL_HOLD_FRAMES = 8


def build_rhombi(N: int, B: float, center_x: float = 0.0, center_y: float = 0.0):
    offsets = (np.arange(N) + 1) / (N + 1)
    xlim = (center_x - B, center_x + B)
    ylim = (center_y - B, center_y + B)
    lines = generate_grid_lines(xlim, ylim, offsets, N, 0)
    intersections = find_intersections(lines, xlim, ylim, offsets)
    if not intersections:
        raise ValueError("No intersections found; increase B or change offsets")

    rhombi: List[Dict] = []
    for inter in intersections:
        vertices, smallest_angle = create_rhombus(np.array(inter["point"]), *inter["angles"])
        rhombi.append(
            dict(
                vertices=vertices,
                smallest_angle=smallest_angle,
                center=np.array(inter["point"]),
                sets=inter["sets"],
                angles=inter["angles"],
                ks=inter["ks"],
            )
        )

    unique_angles = sorted({round(rhombus["smallest_angle"], 4) for rhombus in rhombi})
    for rhombus in rhombi:
        color_idx = unique_angles.index(round(rhombus["smallest_angle"], 4))
        rhombus["color"] = PALETTE[color_idx % len(PALETTE)]

    return offsets, lines, rhombi


def draw_highlight_edge(
    ax,
    vertices: np.ndarray,
    direction: np.ndarray,
    farthest: bool,
    color: str,
    alpha: float = 1.0,
):
    edge = np.asarray(_extreme_vertices(vertices, direction, farthest=farthest))
    ax.plot(
        edge[:, 0],
        edge[:, 1],
        color=color,
        lw=4.0,
        alpha=alpha,
        solid_capstyle="round",
        zorder=9,
    )


def draw_pair_fill(ax, vertices: np.ndarray, color: str, zorder: int, alpha: float = 0.22):
    ax.add_patch(
        Polygon(
            vertices,
            closed=True,
            facecolor=color,
            edgecolor="none",
            alpha=alpha,
            zorder=zorder,
        )
    )


def draw_step_edges(
    ax,
    step: Dict,
    centers: np.ndarray,
    parent_vertices: np.ndarray,
    moving_vertices: np.ndarray,
    color: str,
    alpha: float = 1.0,
):
    direction = line_direction(step["shared_angle"])
    sign = np.sign(np.dot(centers[step["idx"]] - centers[step["parent"]], direction)) or 1

    draw_highlight_edge(
        ax,
        parent_vertices,
        direction,
        farthest=(sign > 0),
        color=color,
        alpha=alpha,
    )
    draw_highlight_edge(
        ax,
        moving_vertices,
        direction,
        farthest=(sign < 0),
        color=color,
        alpha=alpha,
    )


def draw_preview_edges(
    ax,
    step: Dict,
    centers: np.ndarray,
    start_positions,
    color: str,
    alpha: float = 1.0,
):
    draw_step_edges(
        ax,
        step,
        centers,
        start_positions[step["parent"]],
        start_positions[step["idx"]],
        color,
        alpha=alpha,
    )


def interpolate_straight(
    start_vertices: np.ndarray,
    end_vertices: np.ndarray,
    t: float,
) -> tuple[np.ndarray, float]:
    u = ease(t)
    return start_vertices + u * (end_vertices - start_vertices), 1.0


def append_copies(frame_lists: List[List[Image.Image]], image: Image.Image, count: int):
    for _ in range(count):
        for frame_list in frame_lists:
            frame_list.append(image.copy())


def save_gif(frames: List[Image.Image], path: Path, duration_ms: int, final_hold_frames: int = 0):
    if not frames:
        return
    tail_frames = [frames[-1].copy() for _ in range(final_hold_frames)]
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:] + tail_frames,
        duration=duration_ms,
        loop=0,
        optimize=False,
        disposal=2,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-N", type=int, default=4)
    parser.add_argument("-B", type=float, default=0.5)
    parser.add_argument("--grid-center-x", type=float, default=0.0)
    parser.add_argument("--grid-center-y", type=float, default=0.0)
    parser.add_argument("--tile-scale", type=float, default=0.16)
    parser.add_argument("-o", type=str, default="out/examples/pipeline_join_highlight_anim.gif")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--frames-per-tile", type=int, default=18)
    parser.add_argument("--preview-hold", type=int, default=14)
    parser.add_argument("--pair-hold", type=int, default=8)
    parser.add_argument("--hold-start", type=int, default=16)
    parser.add_argument("--hold-end", type=int, default=24)
    args = parser.parse_args()

    offsets, lines, rhombi = build_rhombi(
        args.N,
        args.B,
        args.grid_center_x,
        args.grid_center_y,
    )

    centers = np.array([rhombus["center"] for rhombus in rhombi])
    centroid = centers.mean(axis=0)
    seed_idx = int(np.argmin(np.sum((centers - centroid) ** 2, axis=1)))

    neighbours = compute_neighbors(rhombi)
    placed, order = bfs_place(rhombi, neighbours, seed_idx, args.tile_scale)
    for pair_idx, step in enumerate(order[1:]):
        step["pair_color"] = HIGHLIGHT_PALETTE[pair_idx % len(HIGHLIGHT_PALETTE)]

    start_positions = {
        idx: rhombus["_shape"] + rhombus["center"] for idx, rhombus in enumerate(rhombi)
    }

    all_points = np.vstack(list(start_positions.values()) + list(placed.values()))
    min_xy = all_points.min(axis=0)
    max_xy = all_points.max(axis=0)
    center_xy = 0.5 * (min_xy + max_xy)
    radius = 0.5 * max(max_xy - min_xy)
    pad = 0.18 * radius
    view_xlim = (center_xy[0] - radius - pad, center_xy[0] + radius + pad)
    view_ylim = (center_xy[1] - radius - pad, center_xy[1] + radius + pad)

    def draw(
        placed_idxs,
        step=None,
        t=0.0,
        show_pair=False,
        show_edges=False,
        preview=False,
        preview_history=None,
        persistent_preview_edges=None,
        persistent_role_steps=None,
        role_colors=None,
        role_alpha=None,
        role_text=None,
        highlight_pair=None,
        emphasize_dock_line=True,
        visible_line_families=None,
        visible_start_idxs=None,
        highlight_grid_lines=True,
        persistent_edge_alpha=1.0,
        highlight_edge_alpha=None,
        show_ghost_outlines=True,
        show_text=True,
    ):
        fig, ax = plt.subplots(figsize=(7, 7))
        fig.subplots_adjust(left=0.02, right=0.98, top=0.89, bottom=0.02)

        moving_idx = None
        active_pairs = []
        dock_angle = None
        parent_idx = None
        parent_vertices = None
        if step is not None:
            moving_idx = step["idx"]
            dock_angle = step["shared_angle"]
            parent_idx = step["parent"]
            if preview or preview_history:
                active_pairs = [(step["shared_angle"], step["shared_k"])]
            elif not highlight_grid_lines:
                active_pairs = []
            else:
                active_pairs = list(zip(rhombi[moving_idx]["angles"], rhombi[moving_idx]["ks"]))
            if parent_idx is not None:
                parent_vertices = (
                    start_positions[parent_idx]
                    if (preview or preview_history or parent_idx not in placed_idxs)
                    else placed[parent_idx]
                )

        started_idxs = set(placed_idxs)
        if step is not None and not preview and not preview_history and role_alpha is None:
            started_idxs.add(step["idx"])

        visible_families = set(visible_line_families) if visible_line_families is not None else None
        for line in lines:
            if visible_families is not None and line["line_family"] not in visible_families:
                continue
            color = BASE_LINE_COLOR
            linewidth = 1.2
            alpha = 0.85
            for angle, k in active_pairs:
                if line["k"] == k and np.isclose(line["angle"], angle):
                    color = ACTIVE_LINE_COLOR
                    linewidth = 2.1
                    alpha = 1.0
                    if (
                        emphasize_dock_line
                        and dock_angle is not None
                        and np.isclose(angle, dock_angle)
                    ):
                        color = DOCK_LINE_COLOR
                        linewidth = 2.6
                    break
            pts = full_line_points(line, offsets, view_xlim, view_ylim)
            ax.plot(*zip(*pts), "-", color=color, lw=linewidth, alpha=alpha, zorder=1)

        visible_start_set = set(visible_start_idxs) if visible_start_idxs is not None else None
        if show_ghost_outlines:
            for idx in range(len(rhombi)):
                if idx in started_idxs:
                    continue
                if visible_start_set is not None and idx not in visible_start_set:
                    continue
                ax.add_patch(
                    Polygon(
                        start_positions[idx],
                        closed=True,
                        facecolor="none",
                        edgecolor=GHOST_EDGE_COLOR,
                        linewidth=0.8,
                        linestyle="--",
                        zorder=2,
                    )
                )

        if placed_idxs:
            patches = [Polygon(placed[idx], closed=True) for idx in placed_idxs]
            colors = [rhombi[idx]["color"] for idx in placed_idxs]
            ax.add_collection(
                PatchCollection(
                    patches,
                    facecolor=colors,
                    edgecolor="black",
                    linewidth=1.0,
                    alpha=0.94,
                    zorder=3,
                )
            )

        if preview_history:
            for prev_step in preview_history:
                draw_preview_edges(
                    ax,
                    prev_step,
                    centers,
                    start_positions,
                    prev_step["pair_color"],
                )
            if step is not None and parent_idx is not None:
                draw_pair_fill(ax, start_positions[parent_idx], step["pair_color"], zorder=7)
                draw_pair_fill(ax, start_positions[moving_idx], step["pair_color"], zorder=7)
        elif preview and show_pair and parent_idx is not None:
            draw_preview_edges(
                ax,
                step,
                centers,
                start_positions,
                step["pair_color"],
            )
            draw_pair_fill(ax, parent_vertices, step["pair_color"], zorder=7)
            draw_pair_fill(ax, start_positions[moving_idx], step["pair_color"], zorder=7)
        elif show_pair and parent_idx is not None:
            draw_pair_fill(ax, parent_vertices, step["pair_color"], zorder=7)

        moving_vertices = None
        if step is not None:
            if preview_history:
                moving_vertices = None
                moving_alpha = 1.0
            elif preview:
                moving_vertices = start_positions[moving_idx]
                moving_alpha = 1.0
            elif step["parent"] is None:
                moving_vertices, moving_alpha = interpolate_straight(
                    start_positions[moving_idx],
                    placed[moving_idx],
                    t,
                )
            elif show_pair and not show_edges:
                moving_vertices = start_positions[moving_idx]
                moving_alpha = 1.0
            else:
                moving_vertices, moving_alpha = interpolate_straight(
                    start_positions[moving_idx],
                    placed[moving_idx],
                    t,
                )

            if moving_vertices is not None:
                ax.add_patch(
                    Polygon(
                        moving_vertices,
                        closed=True,
                        facecolor=rhombi[moving_idx]["color"],
                        edgecolor="black",
                        linewidth=1.4,
                        alpha=moving_alpha,
                        zorder=8,
                    )
                )

        def current_vertices(idx: int) -> np.ndarray:
            if idx == moving_idx and moving_vertices is not None:
                return moving_vertices
            if idx in placed_idxs:
                return placed[idx]
            return start_positions[idx]

        if persistent_role_steps and role_alpha is not None:
            tile_roles: Dict[int, str] = {}
            for role_step in persistent_role_steps:
                if role_colors is None:
                    tile_roles[role_step["parent"]] = PARENT_ROLE_COLOR
                    tile_roles[role_step["idx"]] = MOVING_ROLE_COLOR
                else:
                    tile_roles[role_step["parent"]] = role_colors[role_step["parent"]]
                    tile_roles[role_step["idx"]] = role_colors[role_step["idx"]]
            hp = set(highlight_pair) if highlight_pair else set()
            for tile_idx, color in tile_roles.items():
                verts = current_vertices(tile_idx)
                a = min(role_alpha * 2.0, 0.85) if tile_idx in hp else role_alpha
                lw = 1.8 if tile_idx in hp else 1.0
                if tile_idx not in placed_idxs and tile_idx != moving_idx:
                    ax.add_patch(
                        Polygon(
                            verts, closed=True,
                            facecolor=color,
                            edgecolor="black", linewidth=lw,
                            alpha=a,
                            zorder=3.5,
                        )
                    )
                else:
                    draw_pair_fill(ax, verts, color, zorder=8.5, alpha=a)

        if persistent_preview_edges:
            hp = set(highlight_pair) if highlight_pair else set()
            for prev_step in persistent_preview_edges:
                edge_alpha = persistent_edge_alpha
                if hp and {prev_step["parent"], prev_step["idx"]} == hp:
                    edge_alpha = (
                        highlight_edge_alpha
                        if highlight_edge_alpha is not None
                        else persistent_edge_alpha
                    )
                draw_step_edges(
                    ax,
                    prev_step,
                    centers,
                    current_vertices(prev_step["parent"]),
                    current_vertices(prev_step["idx"]),
                    prev_step["pair_color"],
                    alpha=edge_alpha,
                )

        if show_edges and step is not None and step["parent"] is not None and not preview_history:
            direction = line_direction(step["shared_angle"])
            sign = np.sign(np.dot(centers[step["idx"]] - centers[step["parent"]], direction)) or 1
            draw_highlight_edge(
                ax,
                parent_vertices,
                direction,
                farthest=(sign > 0),
                color=step["pair_color"],
            )
            draw_highlight_edge(
                ax,
                moving_vertices,
                direction,
                farthest=(sign < 0),
                color=step["pair_color"],
            )

        title = subtitle = None
        if (preview or preview_history) and step is not None and step["parent"] is not None:
            title = "Step 3 — Find neighboring pairs"
            subtitle = "Neighbors are adjacent on a grid line"
        elif role_text is not None:
            title, subtitle = role_text

        if show_text:
            _bbox = dict(facecolor="white", alpha=0.9, edgecolor="none", pad=4)
            if title:
                fig.text(
                    0.5, 0.97, title,
                    ha="center", va="top",
                    fontsize=13, fontweight="bold", color=LABEL_COLOR,
                    bbox=_bbox,
                )
            if subtitle:
                fig.text(
                    0.5, 0.935, subtitle,
                    ha="center", va="top",
                    fontsize=9.5, color="#555",
                    bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=3),
                )

        ax.set_xlim(view_xlim)
        ax.set_ylim(view_ylim)
        ax.set_aspect("equal")
        ax.axis("off")
        fig.set_facecolor("white")
        image = figure_to_image(fig)
        plt.close(fig)
        return image

    def append_phase_frames(step_frames: List[Image.Image], count: int, **draw_kwargs):
        append_copies([frames], draw(**draw_kwargs), count)
        append_copies([step_frames], draw(show_text=False, **draw_kwargs), count)

    preview_steps = max(len(order) - 1, 0)
    step2_tile_colors: Dict[int, str] = {
        idx: rhombus["color"] for idx, rhombus in enumerate(rhombi)
    }
    fast_preview_hold = max(2, args.preview_hold // 3)
    fast_pair_hold = max(2, args.pair_hold // 3)
    fast_frames_per_tile = max(4, args.frames_per_tile // 3)
    line_hold = max(4, args.pair_hold)

    preview_hold_counts = [
        args.preview_hold if idx < SPEEDUP_AFTER_COUNT else fast_preview_hold
        for idx, _ in enumerate(order[1:])
    ]

    shape_hold_counts = [
        args.pair_hold if idx < SPEEDUP_AFTER_COUNT else fast_pair_hold
        for idx, _ in enumerate(order)
    ]

    selection_hold_counts = []
    colored_tile_idxs = set()
    for step in order[1:]:
        colored_tile_idxs.add(step["parent"])
        colored_tile_idxs.add(step["idx"])
        selection_hold_counts.append(
            args.pair_hold if len(colored_tile_idxs) <= SPEEDUP_AFTER_COUNT else fast_pair_hold
        )

    step3_frame_counts = []
    moved_tiles = 0
    for step in order:
        step3_frame_counts.append(
            args.frames_per_tile if moved_tiles < SPEEDUP_AFTER_COUNT else fast_frames_per_tile
        )
        if step["parent"] is not None:
            moved_tiles += 1

    total_frames = (
        args.hold_start
        + args.N * line_hold
        + args.hold_start
        + sum(shape_hold_counts)
        + args.hold_start
        + sum(preview_hold_counts)
        + args.hold_start
        + sum(selection_hold_counts)
        + args.hold_start
        + sum(step3_frame_counts)
        + args.hold_end
    )
    print("Generating grid...")
    print(f"  {len(lines)} lines")
    print("Finding intersections...")
    print(f"  {len(rhombi)} intersections")
    print("Building tiling (BFS)...")
    print(f"  seed tile: {seed_idx}")
    print(f"  {len(order)} tiles in BFS order")
    print(f"Rendering {total_frames} frames...")

    frames: List[Image.Image] = []
    step1_frames: List[Image.Image] = []
    step2_frames: List[Image.Image] = []
    step3_frames: List[Image.Image] = []
    step4_frames: List[Image.Image] = []
    step5_frames: List[Image.Image] = []

    append_phase_frames(
        step1_frames,
        args.hold_start,
        placed_idxs=[],
        role_text=(
            "Step 1 — Generate grid lines",
            "Add the line families that define the de Bruijn grid",
        ),
        visible_line_families=[],
        visible_start_idxs=[],
    )

    for family_idx in range(args.N):
        append_phase_frames(
            step1_frames,
            line_hold,
            placed_idxs=[],
            role_text=(
                "Step 1 — Generate grid lines",
                "Add the line families that define the de Bruijn grid",
            ),
            visible_line_families=range(family_idx + 1),
            visible_start_idxs=[],
        )

    append_phase_frames(
        step2_frames,
        args.hold_start,
        placed_idxs=[],
        role_text=(
            "Step 2 — Place rhombus at each intersection",
            "Each crossing creates one rhombus with sides perpendiciular to the crossing lines",
        ),
        visible_start_idxs=[],
    )

    visible_start_idxs = []
    for step_idx, step in enumerate(order):
        visible_start_idxs.append(step["idx"])
        append_phase_frames(
            step2_frames,
            shape_hold_counts[step_idx],
            placed_idxs=[],
            role_text=(
                "Step 2 — Place rhombus at each intersection",
                "Each crossing creates one rhombus with sides perpendiciular to the crossing lines",
            ),
            visible_start_idxs=visible_start_idxs,
        )

    preview_history = []
    append_phase_frames(
        step3_frames,
        args.hold_start,
        placed_idxs=[],
        role_text=(
            "Step 3 — Find neighboring pairs",
            "Neighbors are adjacent on a grid line"
        ),
    )

    for step_idx, step in enumerate(order[1:]):
        preview_history.append(step)
        append_phase_frames(
            step3_frames,
            preview_hold_counts[step_idx],
            placed_idxs=[],
            step=step,
            show_pair=True,
            show_edges=True,
            preview_history=preview_history,
        )

    if order[1:]:
        append_phase_frames(
            step4_frames,
            args.hold_start,
            placed_idxs=[],
            persistent_preview_edges=order[1:],
            role_text=(
                "Step 4 — Assign colors to shapes",
                "Assign each unique shape a color",
            ),
        )
    else:
        append_phase_frames(
            step4_frames,
            args.hold_start,
            placed_idxs=[],
            role_text=(
                "Step 2 — Place rhombus at each intersection",
                "Each crossing creates one rhombus with sides perpendiciular to the crossing lines",
            ),
            visible_start_idxs=[],
        )

    selection_history = []
    for step_idx, step in enumerate(order[1:]):
        selection_history.append(step)
        append_phase_frames(
            step4_frames,
            selection_hold_counts[step_idx],
            placed_idxs=[],
            persistent_preview_edges=order[1:],
            persistent_role_steps=selection_history,
            role_colors=step2_tile_colors,
            role_alpha=0.35,
            role_text=(
                "Step 4 — Assign colors to shapes",
                "Assign each unique shape a color",
            ),
            highlight_pair=(step["parent"], step["idx"]),
        )

    append_phase_frames(
        step5_frames,
        args.hold_start,
        placed_idxs=[],
        persistent_preview_edges=order[1:],
        persistent_role_steps=order[1:],
        role_colors=step2_tile_colors,
        role_alpha=0.24,
        role_text=(
            "Step 5 — Move to join pairs",
            "Tiles slide to join with each of their neighbors, generating a tiling",
        ),
        persistent_edge_alpha=0.35,
        show_ghost_outlines=False,
    )

    placed_so_far: List[int] = []
    for step_idx, step in enumerate(tqdm(order, desc="tiles")):
        step_frame_count = step3_frame_counts[step_idx]
        for frame_idx in range(step_frame_count):
            t = frame_idx / max(step_frame_count - 1, 1)
            show_preview_edges = order[1:]
            is_last_frame = (
                step_idx == len(order) - 1
                and frame_idx == step_frame_count - 1
            )
            if is_last_frame:
                show_preview_edges = None
            draw_kwargs = dict(
                placed_idxs=placed_so_far,
                step=step,
                t=t,
                persistent_preview_edges=show_preview_edges,
                persistent_role_steps=order[1:],
                role_colors=step2_tile_colors,
                role_alpha=0.24,
                role_text=(
                    "Step 5 — Move to join pairs",
                    "Tiles slide to join with each of their neighbors, generating a tiling",
                ),
                highlight_pair=(step["parent"], step["idx"]),
                emphasize_dock_line=False,
                highlight_grid_lines=False,
                persistent_edge_alpha=0.35,
                highlight_edge_alpha=0.95,
                show_ghost_outlines=False,
            )
            frames.append(draw(**draw_kwargs))
            step5_frames.append(draw(show_text=False, **draw_kwargs))
        placed_so_far.append(step["idx"])

    append_phase_frames(
        step5_frames,
        args.hold_end,
        placed_idxs=placed_so_far,
        persistent_role_steps=order[1:],
        role_colors=step2_tile_colors,
        role_alpha=0.55,
        role_text=("Assembly complete", None),
    )

    duration_ms = int(1000 / args.fps)
    output_path = Path(args.o)
    step1_path = output_path.with_name(f"{output_path.stem}_step1{output_path.suffix}")
    step2_path = output_path.with_name(f"{output_path.stem}_step2{output_path.suffix}")
    step3_path = output_path.with_name(f"{output_path.stem}_step3{output_path.suffix}")
    step4_path = output_path.with_name(f"{output_path.stem}_step4{output_path.suffix}")
    step5_path = output_path.with_name(f"{output_path.stem}_step5{output_path.suffix}")

    print(f"Writing {output_path} ({len(frames)} frames)...")
    save_gif(frames, output_path, duration_ms)
    print(f"Writing {step1_path} ({len(step1_frames) + SINGLE_STEP_FINAL_HOLD_FRAMES} frames)...")
    save_gif(step1_frames, step1_path, duration_ms, final_hold_frames=SINGLE_STEP_FINAL_HOLD_FRAMES)
    print(f"Writing {step2_path} ({len(step2_frames) + SINGLE_STEP_FINAL_HOLD_FRAMES} frames)...")
    save_gif(step2_frames, step2_path, duration_ms, final_hold_frames=SINGLE_STEP_FINAL_HOLD_FRAMES)
    print(f"Writing {step3_path} ({len(step3_frames) + SINGLE_STEP_FINAL_HOLD_FRAMES} frames)...")
    save_gif(step3_frames, step3_path, duration_ms, final_hold_frames=SINGLE_STEP_FINAL_HOLD_FRAMES)
    print(f"Writing {step4_path} ({len(step4_frames) + SINGLE_STEP_FINAL_HOLD_FRAMES} frames)...")
    save_gif(step4_frames, step4_path, duration_ms, final_hold_frames=SINGLE_STEP_FINAL_HOLD_FRAMES)
    print(f"Writing {step5_path} ({len(step5_frames) + SINGLE_STEP_FINAL_HOLD_FRAMES} frames)...")
    save_gif(step5_frames, step5_path, duration_ms, final_hold_frames=SINGLE_STEP_FINAL_HOLD_FRAMES)
    print("Done.")


if __name__ == "__main__":
    main()
