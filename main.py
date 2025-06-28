"""
Generate a de Bruijn grid, extract the Penrose–rhombus tiling, build several
diagnostic plots and a topological “web” of neighbours.

This is a straight-refactor of the previous monolithic script:
• all executable code lives in `main()`
• tiny plotting helpers remove repetition
• `@dataclass` containers document intent
• the usual `if __name__ == "__main__":` guard makes the file import-safe
Nothing in the numerical pipeline was altered.
"""
from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Tuple, Dict
import imageio.v2 as imageio

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
N_LINE_FAMILIES = 5
EPS = 1e-10
ADD_ANG = 0
BOX_SCALE = 1
LINEWIDTH = 0.8

# -----------------------------------------------------------------------------
# Light-weight containers
# -----------------------------------------------------------------------------
@dataclass
class Line:
    line_family: int
    k: int
    angle: float
    points: List[Tuple[float, float]]          # two endpoints inside the bbox


@dataclass
class Rhombus:
    vertices: List[np.ndarray]                 # four 2-D points
    is_wide: bool
    center: Tuple[float, float]
    sets: Tuple[int, int]
    angles: Tuple[float, float]
    ks: Tuple[int, int]


# -----------------------------------------------------------------------------
# Geometry helpers
# -----------------------------------------------------------------------------
def generate_grid_lines(
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    offsets: np.ndarray,
) -> List[Dict]:
    """
    Fill the bounding box with the N = N_LINE_FAMILIES sets of parallel lines.
    Returns a list of dictionaries – each dict fully describes a segment that
    lies inside the box.
    """
    lines: List[Dict] = []
    for j in range(N_LINE_FAMILIES):
        angle           = j * np.pi / N_LINE_FAMILIES + ADD_ANG
        print(f"angle={angle / np.pi} $\pi$")
        cos_a, sin_a    = np.cos(angle), np.sin(angle)

        # --- index range k_min … k_max so that every visible line is included
        corners = [
            (xlim[0], ylim[0]),
            (xlim[1], ylim[0]),
            (xlim[0], ylim[1]),
            (xlim[1], ylim[1]),
        ]
        k_vals = [x * cos_a + y * sin_a + offsets[j] for x, y in corners]
        k_min, k_max = int(np.floor(min(k_vals))), int(np.ceil(max(k_vals)))

        # --- create the clipped segment for each k -----------------------
        for k in range(k_min - 1, k_max + 2):

            # Handle special cases for vertical and horizontal lines first
            if abs(cos_a) < EPS:
                y = (k - offsets[j]) / sin_a
                if ylim[0] <= y <= ylim[1]:
                    lines.append(
                        dict(
                            line_family=j, k=k, angle=angle,
                            points=[(xlim[0], y), (xlim[1], y)],
                        )
                    )
                continue

            if abs(sin_a) < EPS:
                x = (k - offsets[j]) / cos_a
                if xlim[0] <= x <= xlim[1]:
                    lines.append(
                        dict(
                            line_family=j, k=k, angle=angle,
                            points=[(x, ylim[0]), (x, ylim[1])],
                        )
                    )
                continue

            # line equation: x·cos(a) + y·sin(a) + offset = k
            points: List[Tuple[float, float]] = []

            if abs(sin_a) > EPS:                             # intersect with y-const
                x1 = (k - offsets[j] - ylim[0] * sin_a) / cos_a if abs(cos_a) > EPS else None
                x2 = (k - offsets[j] - ylim[1] * sin_a) / cos_a if abs(cos_a) > EPS else None
                if x1 is not None and xlim[0] <= x1 <= xlim[1]:
                    points.append((x1, ylim[0]))
                if x2 is not None and xlim[0] <= x2 <= xlim[1]:
                    points.append((x2, ylim[1]))

            if abs(cos_a) > EPS:                             # intersect with x-const
                y1 = (k - offsets[j] - xlim[0] * cos_a) / sin_a if abs(sin_a) > EPS else None
                y2 = (k - offsets[j] - xlim[1] * cos_a) / sin_a if abs(sin_a) > EPS else None
                if y1 is not None and ylim[0] <= y1 <= ylim[1]:
                    points.append((xlim[0], y1))
                if y2 is not None and ylim[0] <= y2 <= ylim[1]:
                    points.append((xlim[1], y2))

            if len(points) >= 2:
                lines.append(
                    dict(
                        line_family=j,
                        k=k,
                        angle=angle,
                        points=points[:2],
                    )
                )
    return lines


def find_intersections(
    lines: List[Dict],
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    offsets: np.ndarray,
) -> List[Dict]:
    """Every pairwise intersection of two distinct line families."""
    inter: List[Dict] = []
    for i, l1 in enumerate(lines):
        for l2 in lines[i + 1 :]:
            if l1["line_family"] == l2["line_family"]:
                continue

            a1, a2 = l1["angle"], l2["angle"]
            k1 = l1["k"] - offsets[l1["line_family"]]
            k2 = l2["k"] - offsets[l2["line_family"]]

            cos1, sin1 = np.cos(a1), np.sin(a1)
            cos2, sin2 = np.cos(a2), np.sin(a2)
            det = cos1 * sin2 - cos2 * sin1
            if abs(det) < EPS:
                continue

            x = (k1 * sin2 - k2 * sin1) / det
            y = (k2 * cos1 - k1 * cos2) / det
            if xlim[0] <= x <= xlim[1] and ylim[0] <= y <= ylim[1]:
                inter.append(
                    dict(
                        point=(x, y),
                        sets=(l1["line_family"], l2["line_family"]),
                        angles=(a1, a2),
                        ks=(l1["k"], l2["k"]),
                    )
                )
    return inter


def create_rhombus(
    center: np.ndarray,
    angle1: float,
    angle2: float,
    scale: float = 0.1,
) -> Tuple[List[np.ndarray], float]:
    """Return vertices and the smallest internal angle (radians)."""
    # edges parallel to the two grid lines  ⇒  use perpendicular vectors
    angle1 += np.pi / 2
    angle2 += np.pi / 2
    d1 = np.array([-np.sin(angle1), np.cos(angle1)])
    d2 = np.array([-np.sin(angle2), np.cos(angle2)])

    verts = [
        center + scale * d1 + scale * d2,
        center - scale * d1 + scale * d2,
        center - scale * d1 - scale * d2,
        center + scale * d1 - scale * d2,
    ]

    # smallest internal angle of the rhombus
    diff = abs((angle2 - angle1) % (2 * np.pi))
    diff = diff if diff <= np.pi else 2 * np.pi - diff
    smallest_angle = diff
    if smallest_angle > np.pi / 2:
        smallest_angle = np.pi - smallest_angle
    return verts, smallest_angle

def _extreme_vertices(
    vertices: List[np.ndarray], direction: np.ndarray, farthest: bool = True
) -> List[np.ndarray]:
    """Return those vertices with min/max projection on `direction`."""
    proj = [np.dot(v, direction) for v in vertices]
    extreme = max(proj) if farthest else min(proj)
    return [v for v, p in zip(vertices, proj) if np.isclose(p, extreme)]


# -----------------------------------------------------------------------------
# Tiny plotting helpers
# -----------------------------------------------------------------------------
def _plot_grid(lines: List[Dict], xlim, ylim, outfile: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 10))
    for ln in lines:
        ax.plot(*zip(*ln["points"]), "k-", lw=0.5, alpha=0.7)
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_grid_with_rhombi(lines, rhombi, xlim, ylim, outfile):
    fig, ax = plt.subplots(figsize=(10, 10))
    for ln in lines:
        ax.plot(*zip(*ln["points"]), "k-", lw=0.5, alpha=0.5)
    for r in rhombi:
        ax.add_patch(
            Polygon(
                r["vertices"],
                facecolor=r["color"],            # <<< colour by angle
                edgecolor="black",
                lw=0.8,
                alpha=0.7,
            )
        )
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_rhombi(rhombi, xlim, ylim, outfile):
    fig, ax = plt.subplots(figsize=(10, 10))
    for r in rhombi:
        ax.add_patch(
            Polygon(
                r["vertices"],
                facecolor=r["color"],            # <<< colour by angle
                edgecolor="black",
                lw=0.8,
            )
        )
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Chain builder (debug visualisation of one grid-line)
# -----------------------------------------------------------------------------
def _save_chain(chain, unit_dir, k, angle, step, scale):
    fig, ax = plt.subplots(figsize=(12, 4))
    for verts, is_wide in chain:
        ax.add_patch(
            Polygon(
                verts,
                facecolor="lightblue" if is_wide else "lightcoral",
                edgecolor="black",
                linewidth=0.8,
                alpha=0.9,
            )
        )
    pts = np.vstack([v for verts, _ in chain for v in verts])
    pad = 0.5 * scale
    ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
    ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"step {step} – k={k}, angle={np.degrees(angle):.1f}°")
    os.makedirs("line_chain/debug", exist_ok=True)
    fname = f"line_chain/debug/chain_k{k}_a{int(np.degrees(angle))}_s{step}.png"
    fig.savefig(fname, dpi=120, bbox_inches="tight")
    plt.close(fig)


# def build_chain(
#     shape_ordering: List[bool],
#     line_angle: float,
#     k: int,
#     templates: List[Dict] | None = None,
#     scale: float = 1.0,
#     debug: bool = False,
# ):
#     """Rebuild the actual rhombi sitting on a single grid-line (for inspection)."""
#     unit_dir = np.array([-np.sin(line_angle), np.cos(line_angle)])

#     def _prep(vs):
#         vs = np.asarray(vs, float)
#         vs -= vs.mean(axis=0)
#         return vs * scale

#     # --- first rhombus -------------------------------------------------------
#     if templates:
#         first = _prep(templates[0]["vertices"])
#         current_is_wide = templates[0]["is_wide"]
#     else:
#         ang2 = line_angle + (
#             2 * np.pi / N_LINE_FAMILIES if shape_ordering[0] else 4 * np.pi / N_LINE_FAMILIES
#         )
#         first, _ = create_rhombus(np.zeros(2), line_angle, ang2, scale)
#         current_is_wide = shape_ordering[0]

#     chain = [(first, current_is_wide)]
#     front = _extreme_vertices(first, unit_dir, farthest=True)

#     if debug:
#         _save_chain(chain, unit_dir, k, line_angle, 0, scale)

#     # --- append the rest -----------------------------------------------------
#     for step, (is_wide, tpl) in enumerate(
#         zip(shape_ordering[1:], templates[1:] if templates else [None] * (len(shape_ordering) - 1)),
#         start=1,
#     ):
#         if tpl is not None:
#             temp = _prep(tpl["vertices"])
#         else:
#             ang2 = line_angle + (
#                 2 * np.pi / N_LINE_FAMILIES if is_wide else 4 * np.pi / N_LINE_FAMILIES
#             )
#             temp, _ = create_rhombus(np.zeros(2), line_angle, ang2, scale)

#         rear = _extreme_vertices(temp, unit_dir, farthest=False)
#         shift = np.mean(front, axis=0) - np.mean(rear, axis=0)
#         moved = [v + shift for v in temp]
#         chain.append((moved, is_wide))
#         front = _extreme_vertices(moved, unit_dir, farthest=True)

#         if debug:
#             _save_chain(chain, unit_dir, k, line_angle, step, scale)

#     # --- final figure --------------------------------------------------------
#     fig, ax = plt.subplots(figsize=(12, 4))
#     for verts, is_wide in chain:
#         ax.add_patch(
#             Polygon(
#                 verts,
#                 facecolor="lightblue" if is_wide else "lightcoral",
#                 edgecolor="black",
#                 linewidth=0.8,
#             )
#         )
#     pts = np.vstack([v for verts, _ in chain for v in verts])
#     pad = 0.5 * scale
#     ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
#     ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
#     ax.set_aspect("equal")
#     ax.axis("off")
#     ax.set_title(f"Line k={k}, angle={np.degrees(line_angle):.1f}° (final)")
#     os.makedirs("line_chain", exist_ok=True)
#     fig.savefig(f"line_chain/line_chain_k{k}_a{int(np.degrees(line_angle))}.png", dpi=300, bbox_inches="tight")
#     plt.close(fig)


# -----------------------------------------------------------------------------
# Neighbourhood + “web” reconstruction
# -----------------------------------------------------------------------------
def compute_neighbors(rhombi: List[Dict]) -> Dict[int, set[int]]:
    """Two rhombi are neighbours if they are adjacent along either of their grid lines."""
    for idx, r in enumerate(rhombi):
        r["idx"] = idx

    groups: Dict[Tuple[int, float], List[Dict]] = defaultdict(list)
    for r in rhombi:
        for k, a in zip(r["ks"], r["angles"]):
            groups[(k, a)].append(r)

    for (k, a), grp in groups.items():
        d = np.array([-np.sin(a), np.cos(a)])
        grp.sort(key=lambda r: np.dot(d, r["center"]))

    neigh = {r["idx"]: set() for r in rhombi}
    for grp in groups.values():
        for j, r in enumerate(grp):
            if j > 0:
                neigh[r["idx"]].add(grp[j - 1]["idx"])
            if j < len(grp) - 1:
                neigh[r["idx"]].add(grp[j + 1]["idx"])
    return neigh


def _save_web_frame(placed, rhombi, step, frames, scale):
    """Save one debug snapshot of the partially-built web."""
    fig, ax = plt.subplots(figsize=(6, 6))
    for idx, verts in placed.items():
        ax.add_patch(
            Polygon(
                verts,
                facecolor=rhombi[idx]["color"],     # <<< colour by angle
                edgecolor="black",
                linewidth=0.8,
            )
        )

    # --- identical limits to the final plot -------------------------------
    if placed:                                                   # safeguard
        pts = np.vstack([v for verts in placed.values() for v in verts])
        pad = 0.5 * scale
        ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
        ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
    ax.set_aspect("equal"); ax.axis("off")

    os.makedirs("web_debug", exist_ok=True)
    fname = f"web_debug/step_{step:04d}.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)

    frames.append(imageio.imread(fname))



def build_web(
    rhombi: List[Dict],
    neighbours: Dict[int, set[int]],
    scale: float = 1.0,
    outfile: str = "rhombus_web.png",
    debug: bool = False,                       # <-- NEW
    gif_outfile: str = "rhombus_web.gif",      # <-- NEW
):
    """Lay the entire tiling by gluing rhombi together along shared edges."""
    placed: Dict[int, List[np.ndarray]] = {}

    def _prep(vs):
        vs = np.asarray(vs, float)
        vs -= vs.mean(axis=0)
        return vs * scale

    def _place_neighbor(base_idx: int, neigh_idx: int):
        base_verts = placed[base_idx]
        r_base, r_neigh = rhombi[base_idx], rhombi[neigh_idx]

        shared_angle = None
        for i in range(2):
            for j in range(2):
                ba, na = r_base["angles"][i], r_neigh["angles"][j]
                bk, nk = r_base["ks"][i], r_neigh["ks"][j]
                if ba == na and bk == nk:
                    shared_angle = na
                    break
            if shared_angle is not None:
                break
        assert shared_angle is not None
        d = np.array([-np.sin(shared_angle), np.cos(shared_angle)])

        neigh_verts = _prep(r_neigh["vertices"])

        sign = np.sign(np.dot(np.array(r_neigh["center"]) - np.array(r_base["center"]), d))
        sign = 1 if sign >= 0 else -1
        front = _extreme_vertices(base_verts, d, farthest=(sign > 0))
        rear  = _extreme_vertices(neigh_verts, d, farthest=(sign < 0))
        shift = np.mean(front, axis=0) - np.mean(rear, axis=0)
        placed[neigh_idx] = [v + shift for v in neigh_verts]

    # seed with first rhombus
    if debug:                                  # <-- NEW
        frames: List[np.ndarray] = []

    # seed with first rhombus
    seed = 0
    placed[seed] = _prep(rhombi[seed]["vertices"])
    queue, seen = [seed], {seed}

    step = 0
    if debug:
        _save_web_frame(placed, rhombi, step, frames, scale)    # <- pass scale

    while queue:
        idx = queue.pop(0)
        for nbr in neighbours[idx]:
            if nbr in seen:
                continue
            _place_neighbor(idx, nbr)
            seen.add(nbr)
            queue.append(nbr)

            if debug:
                step += 1
                _save_web_frame(placed, rhombi, step, frames, scale)  # <- pass scale


    # final plot --------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 10))
    for idx, verts in placed.items():
        ax.add_patch(
            Polygon(
                verts,
                facecolor=rhombi[idx]["color"],     # <<< colour by angle
                edgecolor="black",
                linewidth=LINEWIDTH,
            )
        )
    pts = np.vstack([v for verts in placed.values() for v in verts])
    pad = 0.5 * scale
    ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
    ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(outfile, dpi=600, bbox_inches="tight")
    plt.close(fig)

    # if debug and frames:                       # <-- NEW
    #     imageio.mimsave(gif_outfile, frames, duration=0.5)


# -----------------------------------------------------------------------------
# Main driver
# -----------------------------------------------------------------------------
def main() -> None:

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--n-line-families", "-N", type=int, default=5)
    parser.add_argument("--rotation-angle", "-R", type=float, default=0)  # in radians / pi
    parser.add_argument("--box-scale", "-B", type=float, default=5)
    parser.add_argument("--line-width", "-L", type=float, default=0.8)
    parser.add_argument("--out-dir", "-O", type=str, default="out")

    args = parser.parse_args()

    global N_LINE_FAMILIES, ADD_ANG, BOX_SCALE, LINEWIDTH
    N_LINE_FAMILIES = args.n_line_families
    BOX_SCALE = args.box_scale
    ADD_ANG = args.rotation_angle * np.pi
    LINEWIDTH = args.line_width


    # -------------------------------------------------------------------------
    # 0. parameters
    # -------------------------------------------------------------------------
    xlim = (-BOX_SCALE, BOX_SCALE)
    ylim = (-BOX_SCALE, BOX_SCALE)

    # if the values of σj are all rational and distinct, and
    # no two of them sum to an integer,
    # it is impossible for three of the grid lines to intersect at any point.
    # offsets = np.array([1 / np.sqrt(j) for j in range(1, N_LINE_FAMILIES + 1)])
    offsets = np.array([0.01 * i for i in range(N_LINE_FAMILIES)])

    # -------------------------------------------------------------------------
    # 1. build geometry
    # -------------------------------------------------------------------------
    lines         = generate_grid_lines(xlim, ylim, offsets)
    intersections = find_intersections(lines, xlim, ylim, offsets)

    rhombi: List[Dict] = []
    for inter in intersections:
        verts, angle = create_rhombus(np.array(inter["point"]), *inter["angles"])
        rhombi.append(
            dict(
                vertices=verts,
                smallest_angle=angle,          # <<< store numerical value
                center=inter["point"],
                sets=inter["sets"],
                angles=inter["angles"],
                ks=inter["ks"],
            )
        )

    num_dec_bucket = 4
    unique_angles = sorted({round(r["smallest_angle"], num_dec_bucket) for r in rhombi})
    palette = plt.cm.Set3(np.linspace(0, 1, len(unique_angles)))
    angle_to_colour = {a: palette[i] for i, a in enumerate(unique_angles)}
    for r in rhombi:
        r["color"] = angle_to_colour[round(r["smallest_angle"], num_dec_bucket)]

    # -------------------------------------------------------------------------
    # 2. plotting
    # -------------------------------------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    _plot_grid(lines, xlim, ylim, os.path.join(args.out_dir, "grid.png"))
    _plot_grid_with_rhombi(lines, rhombi, xlim, ylim, os.path.join(args.out_dir, "grid_rhombi.png"))
    _plot_rhombi(rhombi, xlim, ylim, os.path.join(args.out_dir, "rhombi.png"))

    # -------------------------------------------------------------------------
    # 3. line chains (for every (k, angle) pair)  – optional inspection
    # -------------------------------------------------------------------------
    k_angle_groups: Dict[Tuple[int, float], List[Dict]] = defaultdict(list)
    for r in rhombi:
        for k, angle in zip(r["ks"], r["angles"]):
            k_angle_groups[(k, angle)].append(r)

    # for (k, angle), group in k_angle_groups.items():
    #     dir_vec = np.array([-np.sin(angle), np.cos(angle)])
    #     group.sort(key=lambda r: np.dot(dir_vec, np.array(r["center"])))
    #     ordering = [r["is_wide"] for r in group]
    #     build_chain(ordering, angle, k, templates=group)  # creates PNGs in ./line_chain/

    # -------------------------------------------------------------------------
    # 4. neighbour web
    # -------------------------------------------------------------------------
    neigh = compute_neighbors(rhombi)
    build_web(rhombi, neigh, debug=False, outfile=os.path.join(args.out_dir, "tiling.png"))

    # -------------------------------------------------------------------------
    # 5. console summary
    # -------------------------------------------------------------------------
    from collections import Counter
    cnt = Counter(round(r["smallest_angle"] * 180 / np.pi, 1) for r in rhombi)
    print("Rhombi by smallest internal angle:")
    for ang, n in sorted(cnt.items()):
        print(f"  {ang:>5.1f}° : {n}")


# -----------------------------------------------------------------------------
# Entry-point
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    main()
