"""
Animate a tiny de Bruijn pipeline with readable motion.

The defaults intentionally use a very small scene: four grid lines and four
rhombi. Each rhombus starts at an intersection and docks into the partial
tiling one at a time, finishing its motion along the exact shared grid line.
"""

from __future__ import annotations

import argparse
from collections import deque
from typing import Dict, List

import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon
from PIL import Image
from tqdm import tqdm

from grid_samplers import generate_grid_lines
from main import _extreme_vertices, compute_neighbors, create_rhombus, find_intersections

BASE_LINE_COLOR = "#c7c7c7"
ACTIVE_LINE_COLOR = "#555555"
DOCK_LINE_COLOR = "#111111"
GHOST_EDGE_COLOR = "#b7b7b7"
PALETTE = ["#57CC99", "#F4D35E", "#EE964B", "#5AA9E6", "#8E7DBE"]


def ease(t: float) -> float:
    return t * t * (3 - 2 * t)


def line_direction(angle: float) -> np.ndarray:
    return np.array([-np.sin(angle), np.cos(angle)])


def scale_about_center(vertices: np.ndarray, scale: float) -> np.ndarray:
    center = vertices.mean(axis=0)
    return center + scale * (vertices - center)


def make_rhombus_verts(angle1: float, angle2: float, scale: float) -> np.ndarray:
    # Rhombus edges are perpendicular to the two line normals.
    a1 = angle1 + np.pi / 2
    a2 = angle2 + np.pi / 2
    d1 = np.array([-np.sin(a1), np.cos(a1)]) * scale
    d2 = np.array([-np.sin(a2), np.cos(a2)]) * scale
    return np.array([d1 + d2, -d1 + d2, -d1 - d2, d1 - d2])


def shared_angle_and_k(base: Dict, neigh: Dict) -> tuple[float, int]:
    for angle, k in zip(base["angles"], base["ks"]):
        for angle2, k2 in zip(neigh["angles"], neigh["ks"]):
            if angle == angle2 and k == k2:
                return angle, k
    raise ValueError("Expected neighboring rhombi to share a line")


def bfs_place(rhombi: List[Dict], neighbours, seed_idx: int, tile_scale: float):
    """
    Place rhombi edge-to-edge using BFS.

    Returns:
      placed: final vertices for each tile index
      order:  BFS placement order with parent/shared-line metadata
    """
    for rhombus in rhombi:
        rhombus["_shape"] = make_rhombus_verts(*rhombus["angles"], scale=tile_scale)

    placed = {
        seed_idx: rhombi[seed_idx]["_shape"] + np.array(rhombi[seed_idx]["center"])
    }
    order = [{"idx": seed_idx, "parent": None, "shared_angle": None, "shared_k": None}]
    queue = deque([seed_idx])
    seen = {seed_idx}
    centers = np.array([rhombus["center"] for rhombus in rhombi])
    centroid = centers.mean(axis=0)

    while queue:
        base_idx = queue.popleft()
        sorted_neighbours = sorted(
            neighbours[base_idx],
            key=lambda idx: (
                np.linalg.norm(centers[idx] - centroid),
                np.arctan2(centers[idx][1] - centroid[1], centers[idx][0] - centroid[0]),
            ),
        )
        for neigh_idx in sorted_neighbours:
            if neigh_idx in seen:
                continue

            shared_angle, shared_k = shared_angle_and_k(rhombi[base_idx], rhombi[neigh_idx])
            direction = line_direction(shared_angle)
            sign = np.sign(
                np.dot(centers[neigh_idx] - centers[base_idx], direction)
            ) or 1

            front = _extreme_vertices(placed[base_idx], direction, farthest=(sign > 0))
            rear = _extreme_vertices(
                rhombi[neigh_idx]["_shape"], direction, farthest=(sign < 0)
            )
            shift = np.mean(front, axis=0) - np.mean(rear, axis=0)
            placed[neigh_idx] = rhombi[neigh_idx]["_shape"] + shift

            order.append(
                {
                    "idx": neigh_idx,
                    "parent": base_idx,
                    "shared_angle": shared_angle,
                    "shared_k": shared_k,
                }
            )
            seen.add(neigh_idx)
            queue.append(neigh_idx)

    return placed, order


def interpolate_to_dock(
    start_vertices: np.ndarray,
    end_vertices: np.ndarray,
    angles,
    dock_angle: float | None,
    t: float,
) -> tuple[np.ndarray, float]:
    """
    Move first along the non-shared grid line, then finish along the shared one.

    Ending on the shared line makes the "docking" step much easier to read.
    """
    if dock_angle is None:
        appear = 0.3 + 0.7 * ease(t)
        alpha = 0.25 + 0.75 * ease(t)
        return scale_about_center(end_vertices, appear), alpha

    angle1, angle2 = angles
    if np.isclose(angle1, dock_angle):
        other_angle = angle2
    else:
        other_angle = angle1

    other_dir = line_direction(other_angle)
    dock_dir = line_direction(dock_angle)
    delta = end_vertices.mean(axis=0) - start_vertices.mean(axis=0)
    mat = np.column_stack([other_dir, dock_dir])

    if abs(np.linalg.det(mat)) < 1e-10:
        return start_vertices + ease(t) * (end_vertices - start_vertices), 1.0

    other_amount, dock_amount = np.linalg.solve(mat, delta)
    split = 0.58
    if t <= split:
        u = ease(t / split)
        offset = u * other_amount * other_dir
    else:
        u = ease((t - split) / (1 - split))
        offset = other_amount * other_dir + u * dock_amount * dock_dir
    return start_vertices + offset, 1.0


def line_matches(line: Dict, angle: float, k: int) -> bool:
    return line["k"] == k and np.isclose(line["angle"], angle)


def full_line_points(
    line: Dict, offsets: np.ndarray, view_xlim, view_ylim, pad_frac: float = 0.08
) -> list[tuple[float, float]]:
    """
    Extend a line to the current view window instead of using the clipped
    construction-box segment stored in `line["points"]`.
    """
    xmin, xmax = view_xlim
    ymin, ymax = view_ylim
    xpad = pad_frac * (xmax - xmin)
    ypad = pad_frac * (ymax - ymin)
    xmin -= xpad
    xmax += xpad
    ymin -= ypad
    ymax += ypad

    angle = line["angle"]
    family = line["line_family"]
    rhs = line["k"] - offsets[family]
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    eps = 1e-10

    points = []
    if abs(sin_a) > eps:
        for x in (xmin, xmax):
            y = (rhs - x * cos_a) / sin_a
            if ymin - eps <= y <= ymax + eps:
                points.append((x, y))
    if abs(cos_a) > eps:
        for y in (ymin, ymax):
            x = (rhs - y * sin_a) / cos_a
            if xmin - eps <= x <= xmax + eps:
                points.append((x, y))

    unique_points = []
    for point in points:
        if not any(np.allclose(point, prev, atol=1e-9) for prev in unique_points):
            unique_points.append(point)

    if len(unique_points) < 2:
        return line["points"]
    if len(unique_points) == 2:
        return unique_points

    best_pair = (unique_points[0], unique_points[1])
    best_dist = -1.0
    for i in range(len(unique_points)):
        for j in range(i + 1, len(unique_points)):
            dist = np.linalg.norm(np.array(unique_points[i]) - np.array(unique_points[j]))
            if dist > best_dist:
                best_dist = dist
                best_pair = (unique_points[i], unique_points[j])
    return [best_pair[0], best_pair[1]]


def figure_to_image(fig) -> Image.Image:
    fig.canvas.draw()
    frame = np.array(fig.canvas.renderer.buffer_rgba())[..., :3]
    return Image.fromarray(frame)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-N", type=int, default=4)
    parser.add_argument("-B", type=float, default=0.4)
    parser.add_argument("--tile-scale", type=float, default=0.16)
    parser.add_argument("-o", type=str, default="pipeline_anim.gif")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--frames-per-tile", type=int, default=18)
    parser.add_argument("--hold-start", type=int, default=16)
    parser.add_argument("--hold-end", type=int, default=24)
    args = parser.parse_args()

    offsets = (np.arange(args.N) + 1) / (args.N + 1)
    xlim = (-args.B, args.B)
    ylim = (-args.B, args.B)

    print("Generating grid...")
    lines = generate_grid_lines(xlim, ylim, offsets, args.N, 0)
    print(f"  {len(lines)} lines")

    print("Finding intersections...")
    intersections = find_intersections(lines, xlim, ylim, offsets)
    print(f"  {len(intersections)} intersections")
    if not intersections:
        raise ValueError("No intersections found; increase B or change offsets")

    rhombi: List[Dict] = []
    for inter in intersections:
        vertices, smallest_angle = create_rhombus(
            np.array(inter["point"]), *inter["angles"]
        )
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

    print("Building tiling (BFS)...")
    neighbours = compute_neighbors(rhombi)
    placed, order = bfs_place(rhombi, neighbours, seed_idx, args.tile_scale)
    print(f"  seed tile: {seed_idx}")
    print(f"  {len(order)} tiles in BFS order")

    start_positions = {
        idx: rhombus["_shape"] + rhombus["center"] for idx, rhombus in enumerate(rhombi)
    }

    all_points = np.vstack(list(start_positions.values()) + list(placed.values()))
    min_xy = all_points.min(axis=0)
    max_xy = all_points.max(axis=0)
    center_xy = 0.5 * (min_xy + max_xy)
    radius = 0.5 * max(max_xy - min_xy)
    pad = 0.18 * radius
    vx = (center_xy[0] - radius - pad, center_xy[0] + radius + pad)
    vy = (center_xy[1] - radius - pad, center_xy[1] + radius + pad)

    def draw(placed_idxs, step=None, t=0.0):
        fig, ax = plt.subplots(figsize=(7, 7))

        active_pairs = []
        dock_angle = None
        moving_idx = None
        if step is not None:
            moving_idx = step["idx"]
            dock_angle = step["shared_angle"]
            active_pairs = list(zip(rhombi[moving_idx]["angles"], rhombi[moving_idx]["ks"]))

        for line in lines:
            color = BASE_LINE_COLOR
            linewidth = 1.2
            alpha = 0.85
            for angle, k in active_pairs:
                if line_matches(line, angle, k):
                    color = ACTIVE_LINE_COLOR
                    linewidth = 2.1
                    alpha = 1.0
                    if dock_angle is not None and np.isclose(angle, dock_angle):
                        color = DOCK_LINE_COLOR
                        linewidth = 2.6
                    break
            pts = full_line_points(line, offsets, vx, vy)
            ax.plot(*zip(*pts), "-", color=color, lw=linewidth, alpha=alpha)

        remaining = [idx for idx in range(len(rhombi)) if idx not in placed_idxs]
        if moving_idx is not None and moving_idx in remaining:
            remaining.remove(moving_idx)
        for idx in remaining:
            ax.add_patch(
                Polygon(
                    start_positions[idx],
                    closed=True,
                    facecolor="none",
                    edgecolor=GHOST_EDGE_COLOR,
                    linewidth=0.8,
                    linestyle="--",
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
                )
            )

        if step is not None:
            vertices, alpha = interpolate_to_dock(
                start_positions[moving_idx],
                placed[moving_idx],
                rhombi[moving_idx]["angles"],
                dock_angle,
                t,
            )
            ax.add_patch(
                Polygon(
                    vertices,
                    closed=True,
                    facecolor=rhombi[moving_idx]["color"],
                    edgecolor="black",
                    linewidth=1.4,
                    alpha=alpha,
                )
            )

        ax.set_xlim(vx)
        ax.set_ylim(vy)
        ax.set_aspect("equal")
        ax.axis("off")
        fig.set_facecolor("white")
        image = figure_to_image(fig)
        plt.close(fig)
        return image

    total_frames = args.hold_start + len(order) * args.frames_per_tile + args.hold_end
    print(f"Rendering {total_frames} frames...")

    frames: List[Image.Image] = []

    start_frame = draw([])
    for _ in range(args.hold_start):
        frames.append(start_frame.copy())

    placed_so_far: List[int] = []
    for step in tqdm(order, desc="tiles"):
        for frame_idx in range(args.frames_per_tile):
            t = frame_idx / max(args.frames_per_tile - 1, 1)
            frames.append(draw(placed_so_far, step=step, t=t))
        placed_so_far.append(step["idx"])

    end_frame = draw(placed_so_far)
    for _ in range(args.hold_end):
        frames.append(end_frame.copy())

    duration_ms = int(1000 / args.fps)
    print(f"Writing {args.o} ({len(frames)} frames)...")
    frames[0].save(
        args.o,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
        disposal=2,
    )
    print("Done.")


if __name__ == "__main__":
    main()
