"""
Create a focused animation that explains one join step explicitly.

This does not replace the pipeline GIF. It isolates one BFS placement:
  1. show the placed tile and the incoming tile
  2. highlight the shared grid line
  3. highlight the two edges that must coincide
  4. animate the incoming tile translating into place
"""

from __future__ import annotations

import argparse
from typing import Dict, List

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon
from PIL import Image

from create_pipeline_anim import (
    BASE_LINE_COLOR,
    DOCK_LINE_COLOR,
    PALETTE,
    bfs_place,
    full_line_points,
    interpolate_to_dock,
    line_direction,
)
from grid_samplers import generate_grid_lines
from main import _extreme_vertices, compute_neighbors, create_rhombus, find_intersections


EDGE_TARGET_COLOR = "#D1495B"
EDGE_MOVING_COLOR = "#00798C"
ARROW_COLOR = "#6C5CE7"
LABEL_COLOR = "#222222"


def midpoint(points: np.ndarray) -> np.ndarray:
    return points.mean(axis=0)


def render_frame(
    lines: List[Dict],
    offsets: np.ndarray,
    view_xlim,
    view_ylim,
    base_vertices: np.ndarray,
    moving_vertices: np.ndarray,
    target_vertices: np.ndarray,
    shared_angle: float,
    active_pairs,
    base_front: np.ndarray,
    moving_rear: np.ndarray,
    show_target_ghost: bool,
    title: str,
) -> Image.Image:
    fig, ax = plt.subplots(figsize=(7, 7))

    for line in lines:
        color = BASE_LINE_COLOR
        lw = 1.2
        alpha = 0.85
        if np.isclose(line["angle"], shared_angle):
            color = DOCK_LINE_COLOR
            lw = 2.6
            alpha = 1.0
        else:
            for angle, k in active_pairs:
                if line["k"] == k and np.isclose(line["angle"], angle):
                    color = "#666666"
                    lw = 1.8
                    alpha = 0.95
                    break
        pts = full_line_points(line, offsets, view_xlim, view_ylim)
        ax.plot(*zip(*pts), "-", color=color, lw=lw, alpha=alpha, zorder=1)

    if show_target_ghost:
        ax.add_patch(
            Polygon(
                target_vertices,
                closed=True,
                facecolor="none",
                edgecolor="#999999",
                linewidth=1.0,
                linestyle="--",
                zorder=2,
            )
        )

    ax.add_patch(
        Polygon(
            base_vertices,
            closed=True,
            facecolor=PALETTE[0],
            edgecolor="black",
            linewidth=1.2,
            alpha=0.94,
            zorder=3,
        )
    )
    ax.add_patch(
        Polygon(
            moving_vertices,
            closed=True,
            facecolor=PALETTE[1],
            edgecolor="black",
            linewidth=1.2,
            alpha=0.94,
            zorder=4,
        )
    )

    base_edge = np.vstack([base_front[0], base_front[1]])
    moving_edge = np.vstack([moving_rear[0], moving_rear[1]])
    ax.plot(
        base_edge[:, 0],
        base_edge[:, 1],
        color=EDGE_TARGET_COLOR,
        lw=4.0,
        solid_capstyle="round",
        zorder=5,
    )
    ax.plot(
        moving_edge[:, 0],
        moving_edge[:, 1],
        color=EDGE_MOVING_COLOR,
        lw=4.0,
        solid_capstyle="round",
        zorder=6,
    )

    start_mid = midpoint(moving_rear)
    end_mid = midpoint(base_front)
    if np.linalg.norm(end_mid - start_mid) > 1e-8:
        ax.add_patch(
            FancyArrowPatch(
                start_mid,
                end_mid,
                arrowstyle="->",
                mutation_scale=18,
                linewidth=2.0,
                linestyle="--",
                color=ARROW_COLOR,
                alpha=0.9,
                zorder=7,
            )
        )

    ax.text(
        0.03,
        0.97,
        title,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=14,
        color=LABEL_COLOR,
    )
    ax.text(
        0.03,
        0.92,
        "Red edge = target edge, blue edge = moving edge",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color=LABEL_COLOR,
    )

    ax.set_xlim(view_xlim)
    ax.set_ylim(view_ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.set_facecolor("white")
    fig.canvas.draw()
    frame = np.array(fig.canvas.renderer.buffer_rgba())[..., :3]
    plt.close(fig)
    return Image.fromarray(frame)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-N", type=int, default=4)
    parser.add_argument("-B", type=float, default=0.5)
    parser.add_argument("--tile-scale", type=float, default=0.16)
    parser.add_argument("-o", type=str, default="out/examples/join_logic_anim.gif")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--hold", type=int, default=12)
    parser.add_argument("--transition", type=int, default=28)
    args = parser.parse_args()

    offsets = (np.arange(args.N) + 1) / (args.N + 1)
    xlim = (-args.B, args.B)
    ylim = (-args.B, args.B)

    lines = generate_grid_lines(xlim, ylim, offsets, args.N, 0)
    intersections = find_intersections(lines, xlim, ylim, offsets)
    if len(intersections) < 2:
        raise ValueError("Need at least two intersections for a join demo")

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

    centers = np.array([rhombus["center"] for rhombus in rhombi])
    centroid = centers.mean(axis=0)
    seed_idx = int(np.argmin(np.sum((centers - centroid) ** 2, axis=1)))

    neighbours = compute_neighbors(rhombi)
    placed, order = bfs_place(rhombi, neighbours, seed_idx, args.tile_scale)

    if len(order) < 2:
        raise ValueError("Need at least one non-seed BFS step for the join demo")

    step = order[1]
    base_idx = step["parent"]
    moving_idx = step["idx"]
    shared_angle = step["shared_angle"]

    start_positions = {
        idx: rhombus["_shape"] + rhombus["center"] for idx, rhombus in enumerate(rhombi)
    }
    base_vertices = placed[base_idx]
    moving_start = start_positions[moving_idx]
    moving_end = placed[moving_idx]

    direction = line_direction(shared_angle)
    sign = np.sign(np.dot(centers[moving_idx] - centers[base_idx], direction)) or 1

    all_points = np.vstack([base_vertices, moving_start, moving_end])
    min_xy = all_points.min(axis=0)
    max_xy = all_points.max(axis=0)
    center_xy = 0.5 * (min_xy + max_xy)
    radius = 0.5 * max(max_xy - min_xy)
    pad = 0.35 * radius
    view_xlim = (center_xy[0] - radius - pad, center_xy[0] + radius + pad)
    view_ylim = (center_xy[1] - radius - pad, center_xy[1] + radius + pad)

    active_pairs = list(zip(rhombi[moving_idx]["angles"], rhombi[moving_idx]["ks"]))
    frames: List[Image.Image] = []

    for _ in range(args.hold):
        base_front = np.asarray(
            _extreme_vertices(base_vertices, direction, farthest=(sign > 0))
        )
        moving_rear = np.asarray(
            _extreme_vertices(moving_start, direction, farthest=(sign < 0))
        )
        frames.append(
            render_frame(
                lines,
                offsets,
                view_xlim,
                view_ylim,
                base_vertices,
                moving_start,
                moving_end,
                shared_angle,
                active_pairs,
                base_front,
                moving_rear,
                show_target_ghost=True,
                title="Pick the shared line and match the touching edges",
            )
        )

    for frame_idx in range(args.transition):
        t = frame_idx / max(args.transition - 1, 1)
        moving_vertices, _ = interpolate_to_dock(
            moving_start,
            moving_end,
            rhombi[moving_idx]["angles"],
            shared_angle,
            t,
        )
        base_front = np.asarray(
            _extreme_vertices(base_vertices, direction, farthest=(sign > 0))
        )
        moving_rear = np.asarray(
            _extreme_vertices(moving_vertices, direction, farthest=(sign < 0))
        )
        frames.append(
            render_frame(
                lines,
                offsets,
                view_xlim,
                view_ylim,
                base_vertices,
                moving_vertices,
                moving_end,
                shared_angle,
                active_pairs,
                base_front,
                moving_rear,
                show_target_ghost=False,
                title="Translate until the blue edge lands on the red edge",
            )
        )

    for _ in range(args.hold):
        base_front = np.asarray(
            _extreme_vertices(base_vertices, direction, farthest=(sign > 0))
        )
        moving_rear = np.asarray(
            _extreme_vertices(moving_end, direction, farthest=(sign < 0))
        )
        frames.append(
            render_frame(
                lines,
                offsets,
                view_xlim,
                view_ylim,
                base_vertices,
                moving_end,
                moving_end,
                shared_angle,
                active_pairs,
                base_front,
                moving_rear,
                show_target_ghost=False,
                title="Now the two rhombi are glued along the shared edge",
            )
        )

    duration_ms = int(1000 / args.fps)
    frames[0].save(
        args.o,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
        disposal=2,
    )


if __name__ == "__main__":
    main()
