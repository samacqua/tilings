#!/usr/bin/env python3
"""
De Bruijn multigrid — lines with rhombi at intersections
=======================================================
Draws *n* equally‑spaced families of parallel lines (Kevin Brown’s multigrid) and
places a tiny rhombus at every intersection.  Each rhombus’s sides are normal to
— i.e. perpendicular to — the two line families that meet there, so its edges
run along the normals *nᵢ* and *nⱼ* of those families.

Usage
-----
$ python de_bruijn_tiling.py          # classic 5‑direction Penrose multigrid
$ python de_bruijn_tiling.py 7 8      # 7‑direction grid, moderate extent

Optional flags
--------------
--lw <float>   line width for the infinite grid lines         (default 1.0)
--rh <float>   rhombus size = half‑edge length in grid units  (default 0.4)
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt


def multigrid_rhombi(
    n: int = 5,
    k: int = 10,
    *,
    lw: float = 1.0,
    rh: float = 0.4,
) -> None:
    """Draw multigrid lines and a rhombus at every intersection.

    Parameters
    ----------
    n   : int
        Number of line families (directions).
    k   : int
        Half‑count of lines in each family (total 2k + 1).
    lw  : float
        Matplotlib line width for grid lines.
    rh  : float
        Rhombus half‑edge length measured along each family normal.
    """
    # Unit normals n̂ and tangents t̂ for each direction
    angles = np.arange(n) * 2 * np.pi / n
    normals = np.column_stack((-np.sin(angles), np.cos(angles)))
    tangents = np.column_stack((np.cos(angles), np.sin(angles)))

    ks = np.arange(-k, k + 1)

    # 2×2 inverses for solving nᵢ·x = kᵢ, nⱼ·x = kⱼ
    inv = {
        (i, j): np.linalg.inv(np.stack((normals[i], normals[j])))
        for i in range(n)
        for j in range(i + 1, n)
    }

    # Collect all intersection points once to size the plot
    pts = np.concatenate(
        [
            (inv[i, j]
             @ np.stack(np.meshgrid(ks, ks, indexing="ij")).reshape(2, -1))
            for i, j in inv
        ],
        axis=1,
    ).T

    R = np.linalg.norm(pts, axis=1).max() * 1.25  # radius for line extents

    fig, ax = plt.subplots()

    # Draw the infinite grid lines
    for i in range(n):
        nvec, tvec = normals[i], tangents[i]
        for ki in ks:
            p0 = nvec * ki  # a point on this line
            seg = np.vstack((p0 - R * tvec, p0 + R * tvec))
            ax.plot(seg[:, 0], seg[:, 1], lw=lw, color="k")

    # Draw a rhombus at every pair‑wise intersection
    for (i, j), M in inv.items():
        n_i, n_j = normals[i], normals[j]
        d_i = 0.5 * rh * n_i
        d_j = 0.5 * rh * n_j

        grid = M @ np.stack(np.meshgrid(ks, ks, indexing="ij")).reshape(2, -1)
        for P in grid.T:
            poly = np.vstack(
                (
                    P + d_i + d_j,
                    P - d_i + d_j,
                    P - d_i - d_j,
                    P + d_i - d_j,
                    P + d_i + d_j,
                )
            )
            ax.plot(poly[:, 0], poly[:, 1], linewidth=0.6, color="tab:blue")

    ax.set_aspect("equal")
    ax.axis("off")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="De Bruijn multigrid with rhombi at every intersection."
    )
    parser.add_argument(
        "n",
        nargs="?",
        type=int,
        default=5,
        help="number of line families (directions)",
    )
    parser.add_argument(
        "k",
        nargs="?",
        type=int,
        default=10,
        help="half‑count of lines per family",
    )
    parser.add_argument("--lw", type=float, default=1.0, help="grid line width")
    parser.add_argument(
        "--rh", type=float, default=0.4, help="rhombus size (half‑edge length)"
    )
    args = parser.parse_args()

    multigrid_rhombi(args.n, args.k, lw=args.lw, rh=args.rh)
