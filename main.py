"""
Generate a de Bruijn grid, extract the Penrose–rhombus tiling, build several
diagnostic plots and a topological “web” of neighbours.

This is a straight-refactor of the previous monolithic script:
• all executable code lives in `main()`
• tiny plotting helpers remove repetition
• `@dataclass` containers document intent
• the usual `if __name__ == "__main__":` guard makes the file import-safe
Nothing in the numerical pipeline was altered.

Relevant links:
- https://preshing.com/20110831/penrose-tiling-explained/
- https://pi.math.cornell.edu/~klindsey/presentations/PenroseLifePresentation.pdf
- https://www.mathpages.com/home/kmath621/kmath621.htm
- https://www.adamponting.com/de-bruijn-tilings/
"""

# TODO: Figure out issue w/ intersections (visualzation only) + fix.

from __future__ import annotations

from tqdm import tqdm
import os
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import List, Tuple, Dict
from matplotlib.collections import PatchCollection
import itertools
import imageio.v2 as imageio
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from grid_samplers import generate_grid_lines, generate_random_grid_lines, generate_random_angle_grid_lines, generate_grid_lines_from_ncube_projection

# Configuration
N_LINE_FAMILIES = 5
EPS = 1e-10
ADD_ANG = 0
BOX_SCALE = 1
BOX_WIDTH = 1
BOX_HEIGHT = 1
LINEWIDTH = 0.8

# Light-weight containers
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


# Geometry helpers

def find_intersections(
    lines: List[Dict],
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    offsets: np.ndarray,
) -> List[Dict]:
    """Pair-wise intersections of *different* line families - vectorised."""

    # split lines per family
    fam_data: Dict[int, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for ln in lines:
        fam = ln["line_family"]
        fam_data[fam]["angle"].append(ln["angle"])
        fam_data[fam]["k"].append(ln["k"])
        fam_data[fam]["k_adj"].append(ln["k"] - offsets[fam])

    # convert to NumPy
    for d in fam_data.values():
        for key in d:
            d[key] = np.asarray(d[key], float)

    inter: list[dict] = []
    families = sorted(fam_data)

    # broadcast over every unordered family pair
    for f1, f2 in itertools.combinations(families, 2):
        a1, a2 = fam_data[f1]["angle"][:, None], fam_data[f2]["angle"][None, :]
        k1, k2 = fam_data[f1]["k_adj"][:, None], fam_data[f2]["k_adj"][None, :]

        cos1, sin1 = np.cos(a1), np.sin(a1)
        cos2, sin2 = np.cos(a2), np.sin(a2)
        det = cos1 * sin2 - cos2 * sin1

        mask = np.abs(det) > EPS
        if not np.any(mask):
            continue

        x = (k1 * sin2 - k2 * sin1) / det
        y = (k2 * cos1 - k1 * cos2) / det
        in_bbox = (
            (xlim[0] <= x) & (x <= xlim[1]) &
            (ylim[0] <= y) & (y <= ylim[1]) & mask
        )

        if not np.any(in_bbox):
            continue

        # indices of the valid intersections
        idx1, idx2 = np.nonzero(in_bbox)
        for i1, i2 in zip(idx1, idx2):
            inter.append(
                dict(
                    point=(float(x[i1, i2]), float(y[i1, i2])),
                    sets=(f1, f2),
                    angles=(a1[i1, 0], a2[0, i2]),
                    ks=(
                        fam_data[f1]["k"][i1],
                        fam_data[f2]["k"][i2],
                    ),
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


# Tiny plotting helpers

def _figsize_from_limits(xlim, ylim, base_height: float = 6.0) -> Tuple[float, float]:
    width = xlim[1] - xlim[0]
    height = ylim[1] - ylim[0]
    return (base_height * width / height, base_height)


def _expand_limits_to_aspect(xmin, xmax, ymin, ymax, aspect_ratio: float):
    width = xmax - xmin
    height = ymax - ymin
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)

    if width / height < aspect_ratio:
        width = height * aspect_ratio
    else:
        height = width / aspect_ratio

    half_width = 0.5 * width
    half_height = 0.5 * height
    return cx - half_width, cx + half_width, cy - half_height, cy + half_height

def _plot_grid(lines: List[Dict], xlim, ylim, outfile: str) -> None:
    fig, ax = plt.subplots(figsize=_figsize_from_limits(xlim, ylim))
    ax.set_position([0, 0, 1, 1])
    for ln in lines:
        ax.plot(*zip(*ln["points"]), "k-", lw=LINEWIDTH, alpha=0.7)
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(outfile, dpi=300, transparent=True, pad_inches=0)
    plt.close(fig)


def _plot_grid_with_rhombi(lines, rhombi, xlim, ylim, outfile):
    fig, ax = plt.subplots(figsize=_figsize_from_limits(xlim, ylim))
    ax.set_position([0, 0, 1, 1])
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
    fig.savefig(outfile, dpi=300, transparent=True, pad_inches=0)
    plt.close(fig)


def _plot_rhombi(rhombi, xlim, ylim, outfile):
    fig, ax = plt.subplots(figsize=_figsize_from_limits(xlim, ylim))
    ax.set_position([0, 0, 1, 1])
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
    fig.savefig(outfile, dpi=300, transparent=True, pad_inches=0)
    plt.close(fig)

# Neighbourhood + “web” reconstruction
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


def build_tiling(
    rhombi: List[Dict],
    neighbours: Dict[int, set[int]],
    scale: float = 1.0,
    outfile: str = "rhombus_web.png",
    canvas_aspect_ratio: float | None = None,
    debug: bool = False,
    gif_outfile: str = "rhombus_web.gif",
):
    """Lay the entire tiling by gluing rhombi together along shared edges."""

    # ---------------------------------------------------------------------
    # ➊  One-off pre-computations
    # ---------------------------------------------------------------------
    def _prep(vs):
        vs = np.asarray(vs, float)
        vs -= vs.mean(axis=0)
        return vs * scale

    for r in rhombi:                                   # cache centred vertices
        r["_verts"] = _prep(r["vertices"])

    angle_dirs = {                                     # cache direction vectors
        a: np.array([-np.sin(a), np.cos(a)])
        for r in rhombi
        for a in r["angles"]
    }

    placed: Dict[int, List[np.ndarray]] = {}
    def _place_neighbor(base_idx: int, neigh_idx: int):
        base_verts = placed[base_idx]
        r_base, r_neigh = rhombi[base_idx], rhombi[neigh_idx]

        # --- find shared grid line ----------------------------------
        shared_angle = next(
            a for a, k in zip(r_base["angles"], r_base["ks"])
            if (a, k) in zip(r_neigh["angles"], r_neigh["ks"])
        )
        d = angle_dirs[shared_angle]              # ➋  cached vector

        neigh_verts = r_neigh["_verts"]           # ➌  cached vertices

        sign = np.sign(
            np.dot(np.array(r_neigh["center"]) - np.array(r_base["center"]), d)
        ) or 1
        front = _extreme_vertices(base_verts,  d, farthest=(sign > 0))
        rear  = _extreme_vertices(neigh_verts, d, farthest=(sign < 0))
        shift = np.mean(front, axis=0) - np.mean(rear, axis=0)
        placed[neigh_idx] = [v + shift for v in neigh_verts]

    # seed with first rhombus
    if debug:                                  # <-- NEW
        frames: List[np.ndarray] = []

    # --- seed & O(1) queue ---------------------------------------------------
    seed = 0
    placed[seed] = rhombi[seed]["_verts"]          # reuse cached vertices
    queue, seen = deque([seed]), {seed}            # << deque instead of list
    step = 0
    if debug:
        _save_web_frame(placed, rhombi, step, frames, scale)

    # --- BFS -----------------------------------------------------------------
    total = len(rhombi) - 1
    with tqdm(total=total, desc="Calculating tiling positions") as pbar:
        while queue:
            idx = queue.popleft()                      # O(1) instead of pop(0)
            for nbr in neighbours[idx]:
                if nbr in seen:
                    continue
                _place_neighbor(idx, nbr)
                seen.add(nbr)
                queue.append(nbr)
                pbar.update(1)  # Update progress bar

                if debug:
                    step += 1
                    _save_web_frame(placed, rhombi, step, frames, scale)

    # final plot --------------------------------------------------------------
    print("Rendering plot...")
    pts = np.vstack([v for verts in placed.values() for v in verts])
    pad = 0.5 * scale
    xmin = pts[:, 0].min() - pad
    xmax = pts[:, 0].max() + pad
    ymin = pts[:, 1].min() - pad
    ymax = pts[:, 1].max() + pad

    if canvas_aspect_ratio is not None:
        xmin, xmax, ymin, ymax = _expand_limits_to_aspect(xmin, xmax, ymin, ymax, canvas_aspect_ratio)

    fig, ax = plt.subplots(figsize=_figsize_from_limits((xmin, xmax), (ymin, ymax)))
    ax.set_position([0, 0, 1, 1])
    patches, colours = [], []
    for idx, verts in placed.items():
        patches.append(Polygon(verts, closed=True))
        colours.append(rhombi[idx]["color"])

    coll = PatchCollection(
        patches,
        facecolor=colours,
        edgecolor="black",
        linewidth=LINEWIDTH,
    )
    ax.add_collection(coll)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.axis("off")

    fig.savefig(outfile, dpi=600, transparent=True, pad_inches=0)
    plt.close(fig)


def main() -> None:

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--n-line-families", "-N", type=int, default=5)
    parser.add_argument("--rotation-angle", "-R", type=float, default=0)  # in radians / pi
    parser.add_argument("--box-scale", "-B", type=float, default=5)
    parser.add_argument("--box-width", type=float)
    parser.add_argument("--box-height", type=float)
    parser.add_argument("--line-width", "-L", type=float, default=0.8)
    parser.add_argument("--out-dir", "-O", type=str, default="out")
    parser.add_argument("--grid", "-G", type=str, default="regular")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--seed", "-S", type=int, default=0)

    args = parser.parse_args()

    global N_LINE_FAMILIES, ADD_ANG, BOX_SCALE, BOX_WIDTH, BOX_HEIGHT, LINEWIDTH
    N_LINE_FAMILIES = args.n_line_families
    BOX_SCALE = args.box_scale
    BOX_WIDTH = args.box_width if args.box_width is not None else BOX_SCALE
    BOX_HEIGHT = args.box_height if args.box_height is not None else BOX_SCALE
    ADD_ANG = args.rotation_angle * np.pi
    LINEWIDTH = args.line_width

    # -------------------------------------------------------------------------
    # 0. parameters
    # -------------------------------------------------------------------------
    xlim = (-BOX_WIDTH, BOX_WIDTH)
    ylim = (-BOX_HEIGHT, BOX_HEIGHT)

    # if the values of σj are all rational and distinct, and
    # no two of them sum to an integer,
    # it is impossible for three of the grid lines to intersect at any point.
    # offsets = np.array([1 / np.sqrt(j) for j in range(1, N_LINE_FAMILIES + 1)])
    offsets = np.array(range(N_LINE_FAMILIES)) / 10_000
    # offsets = np.array([(i * np.sqrt(2)) % 1 for i in range(N_LINE_FAMILIES)])

    # -------------------------------------------------------------------------
    # build geometry
    # -------------------------------------------------------------------------

    print("Generating grid...")

    rng = np.random.default_rng(args.seed)
    if args.grid == "regular":
        lines = generate_grid_lines(xlim, ylim, offsets, n_line_families=N_LINE_FAMILIES, ang_offset=ADD_ANG)
    elif args.grid == "random":
        lines = generate_random_grid_lines(xlim, ylim, N_LINE_FAMILIES, rng=rng)
    elif args.grid == "random-ang":
        lines = generate_random_angle_grid_lines(xlim, ylim, offsets, N_LINE_FAMILIES, rng=rng)
    elif args.grid == "projection":
        lines = generate_grid_lines_from_ncube_projection(xlim, ylim, n_dim=N_LINE_FAMILIES, rng=rng)
    else:
        raise ValueError

    os.makedirs(args.out_dir, exist_ok=True)
    _plot_grid(lines, xlim, ylim, os.path.join(args.out_dir, "grid.svg"))

    print("Finding intersections + placing rhombi...")
    intersections = find_intersections(lines, xlim, ylim, offsets)
    rhombi: List[Dict] = []
    for inter in intersections:
        verts, angle = create_rhombus(np.array(inter["point"]), *inter["angles"])
        rhombi.append(
            dict(
                vertices=verts,
                smallest_angle=angle,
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
        if args.no_color:
            r["color"] = "white"
        else:
            r["color"] = angle_to_colour[round(r["smallest_angle"], num_dec_bucket)]

    _plot_grid_with_rhombi(lines, rhombi, xlim, ylim, os.path.join(args.out_dir, "grid_rhombi.svg"))
    _plot_rhombi(rhombi, xlim, ylim, os.path.join(args.out_dir, "rhombi.svg"))

    # -------------------------------------------------------------------------
    # actual tiling.
    # -------------------------------------------------------------------------
    print("Creating tiling...")
    k_angle_groups: Dict[Tuple[int, float], List[Dict]] = defaultdict(list)
    for r in rhombi:
        for k, angle in zip(r["ks"], r["angles"]):
            k_angle_groups[(k, angle)].append(r)

    neigh = compute_neighbors(rhombi)
    build_tiling(
        rhombi,
        neigh,
        canvas_aspect_ratio=BOX_WIDTH / BOX_HEIGHT,
        debug=False,
        outfile=os.path.join(args.out_dir, "tiling.svg"),
    )

    # -------------------------------------------------------------------------
    # console summary
    # -------------------------------------------------------------------------
    # from collections import Counter
    # cnt = Counter(round(r["smallest_angle"] * 180 / np.pi, 1) for r in rhombi)
    # print("Rhombi by smallest internal angle:")
    # for ang, n in sorted(cnt.items()):
    #     print(f"  {ang:>5.1f}° : {n}")


# -----------------------------------------------------------------------------
# Entry-point
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    main()
