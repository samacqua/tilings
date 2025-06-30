
from typing import List, Tuple, Dict, Optional
import numpy as np
import itertools

EPS = 1e-10

def generate_grid_lines(
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    offsets: np.ndarray,
    n_line_families: int,
    ang_offset: float
) -> List[Dict]:
    """
    Fill the bounding box with the N = N_LINE_FAMILIES sets of parallel lines.
    Returns a list of dictionaries - each dict fully describes a segment that
    lies inside the box.
    """
    lines: List[Dict] = []
    for j in range(n_line_families):
        angle           = j * np.pi / n_line_families + ang_offset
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

def generate_random_grid_lines(
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    n_lines: int,
    rng: Optional[np.random.Generator] = None,
) -> List[Dict]:
    """
    Generate `n_lines` random line segments that extend from one border of the
    rectangle (`xlim` × `ylim`) to the opposite border.

    Returned format matches `generate_grid_lines`:
    {
        "line_family": <int>,        # running index
        "k":           0,            # dummy (kept for API-compatibility)
        "angle":       <float>,      # orientation of the segment (rad)
        "points":      [(x1, y1), (x2, y2)]
    }
    """
    if rng is None:
        rng = np.random.default_rng()

    lines: List[Dict] = []
    while len(lines) < n_lines:
        # --- pick a random interior anchor and a random orientation --------
        x0, y0 = rng.uniform(*xlim), rng.uniform(*ylim)
        angle   = rng.uniform(0, 2 * np.pi)
        cos_a, sin_a = np.cos(angle), np.sin(angle)

        # --- intersect the infinite line with the rectangle ----------------
        pts: List[Tuple[float, float]] = []

        if abs(sin_a) > EPS:                         # y = const borders
            for y in ylim:
                x = x0 + (y - y0) * cos_a / sin_a
                if xlim[0] - EPS <= x <= xlim[1] + EPS:
                    pts.append((x, y))

        if abs(cos_a) > EPS:                         # x = const borders
            for x in xlim:
                y = y0 + (x - x0) * sin_a / cos_a
                if ylim[0] - EPS <= y <= ylim[1] + EPS:
                    pts.append((x, y))

        # --- keep the two unique intersection points -----------------------
        unique: List[Tuple[float, float]] = []
        for p in pts:
            if all(abs(p[0] - q[0]) > EPS or abs(p[1] - q[1]) > EPS for q in unique):
                unique.append(p)

        if len(unique) < 2:
            continue  # degenerate line – draw again

        lines.append(
            dict(
                line_family=len(lines),
                k=0,
                angle=angle,
                points=unique[:2],    # exactly the two border points
            )
        )

    return lines

def generate_random_angle_grid_lines(
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    offsets: np.ndarray,
    n_line_families: int,
    rng: Optional[np.random.Generator] = None,
) -> List[Dict]:
    """
    Like `generate_grid_lines`, but each family of parallel lines receives a
    random orientation (uniform in [0, π) ).  The `offsets` array still sets the
    phase/shift of the families and must have length = `n_line_families`.
    """
    if rng is None:                                   # allow deterministic tests
        rng = np.random.default_rng()

    angles = rng.uniform(0.0, np.pi, n_line_families)  # random directions
    lines: List[Dict] = []

    for j, angle in enumerate(angles):
        cos_a, sin_a = np.cos(angle), np.sin(angle)

        # --- find k-range that intersects the rectangle -------------------
        corners = [(xlim[0], ylim[0]), (xlim[1], ylim[0]),
                   (xlim[0], ylim[1]), (xlim[1], ylim[1])]
        k_vals = [x * cos_a + y * sin_a + offsets[j] for x, y in corners]
        k_min, k_max = int(np.floor(min(k_vals))), int(np.ceil(max(k_vals)))

        # --- create clipped segments for every relevant k -----------------
        for k in range(k_min - 1, k_max + 2):

            # Special cases: lines parallel to axes
            if abs(cos_a) < EPS:                       # vertical line family
                y = (k - offsets[j]) / sin_a
                if ylim[0] <= y <= ylim[1]:
                    lines.append(dict(line_family=j, k=k, angle=angle,
                                      points=[(xlim[0], y), (xlim[1], y)]))
                continue

            if abs(sin_a) < EPS:                       # horizontal line family
                x = (k - offsets[j]) / cos_a
                if xlim[0] <= x <= xlim[1]:
                    lines.append(dict(line_family=j, k=k, angle=angle,
                                      points=[(x, ylim[0]), (x, ylim[1])]))
                continue

            # General case: intersect with rectangle sides
            pts: List[Tuple[float, float]] = []

            # y = const sides
            for y in ylim:
                x = (k - offsets[j] - y * sin_a) / cos_a
                if xlim[0] <= x <= xlim[1]:
                    pts.append((x, y))

            # x = const sides
            for x in xlim:
                y = (k - offsets[j] - x * cos_a) / sin_a
                if ylim[0] <= y <= ylim[1]:
                    pts.append((x, y))

            if len(pts) >= 2:
                lines.append(dict(line_family=j, k=k, angle=angle,
                                  points=pts[:2]))    # exactly 2 points kept

    return lines

from typing import List, Tuple, Dict, Optional
import numpy as np

EPS = 1e-10          # keep the constant you already use


# ---------------------------------------------------------------------------
#  Main routine
# ---------------------------------------------------------------------------
def generate_grid_lines_from_ncube_projection(
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    n_dim: int = 5,
    proj: Optional[np.ndarray] = None,
    tol_dir: float = 1e-5,
    tol_k:   float = 1e-6,
    rng: Optional[np.random.Generator] = None,
) -> List[Dict]:
    """
    1.  Sample (or take) an `n_dim × 2` projection matrix.
    2.  Project the vertices of the `n_dim`-cube {−1, +1}^n.
    3.  Group its edges by *parallel* direction in 2-D.
    4.  For each direction-family, gather all unique offsets k so that
        the infinite line  x·cos(a)+y·sin(a)=k passes through a projected
        vertex.  Clip every such line to the rectangle (`xlim`×`ylim`) and
        add it to the output.

    The returned structure matches `generate_grid_lines`, with
    *line_family* = index of the direction family, *k* = running index of
    that offset inside the family, *angle* in **radians**, and *points*
    = the two border intersections kept in order of discovery.
    """
    if rng is None:
        rng = np.random.default_rng()

    # ------------------------------------------------------------------ build vertices, edges
    verts = np.array(list(itertools.product([-1, 1], repeat=n_dim)))         # 2^n×n
    edges = [(i, i ^ (1 << bit))                                             # XOR = flip 1 bit
             for i in range(2 ** n_dim)
             for bit in range(n_dim)
             if i < (i ^ (1 << bit))]

    # ------------------------------------------------------------------ projection matrix
    if proj is None:
        # random orthonormal n×2 (QR)
        Q, _ = np.linalg.qr(rng.standard_normal((n_dim, n_dim)))
        proj = Q[:, :2]                                                      # n×2

    pts2d = verts @ proj                                                     # 2^n×2

    # ------------------------------------------------------------------ bucket edges by direction
    families: List[np.ndarray] = []         # representative unit direction of each family
    family_edges: List[List[Tuple[int, int]]] = []  # edges belonging to each family

    def canonical(v: np.ndarray) -> np.ndarray:
        """Unit-length vector with a deterministic global sign."""
        v = v / np.linalg.norm(v)
        if abs(v[0]) < EPS:
            return -v if v[1] < 0 else v
        return -v if v[0] < 0 else v

    for i, j in edges:
        d = canonical(pts2d[j] - pts2d[i])
        for idx, g in enumerate(families):
            if abs(np.dot(d, g)) > 1 - tol_dir:          # parallel → same bucket
                family_edges[idx].append((i, j))
                break
        else:                                            # start new bucket
            families.append(d)
            family_edges.append([(i, j)])

    # ------------------------------------------------------------------ produce clipped segments
    lines: List[Dict] = []

    for fam_idx, (d, edges_in_fam) in enumerate(zip(families, family_edges)):
        cos_a, sin_a = d                                # direction components
        angle = float(np.arctan2(sin_a, cos_a))         # orientation in radians

        # --- collect all offsets k := x·cos + y·sin that pass through vertices
        k_values = []
        for i, _ in edges_in_fam:                       # one vertex per edge is enough
            k_raw = float(np.dot(pts2d[i], d))
            # merge values closer than tol_k
            for k_stored in k_values:
                if abs(k_raw - k_stored) < tol_k:
                    break
            else:
                k_values.append(k_raw)

        # ---------------------------------------------------------------- clip every infinite line
        for k_idx, k_val in enumerate(sorted(k_values)):
            pts: List[Tuple[float, float]] = []

            # intersections with y = const borders
            if abs(sin_a) > EPS:
                for y in ylim:
                    x = (k_val - y * sin_a) / cos_a if abs(cos_a) > EPS else None
                    if x is not None and xlim[0] - EPS <= x <= xlim[1] + EPS:
                        pts.append((x, y))

            # intersections with x = const borders
            if abs(cos_a) > EPS:
                for x in xlim:
                    y = (k_val - x * cos_a) / sin_a if abs(sin_a) > EPS else None
                    if y is not None and ylim[0] - EPS <= y <= ylim[1] + EPS:
                        pts.append((x, y))

            # keep the two distinct border points (ignore degenerate cases)
            unique: List[Tuple[float, float]] = []
            for p in pts:
                if all(abs(p[0] - q[0]) > EPS or abs(p[1] - q[1]) > EPS
                       for q in unique):
                    unique.append(p)
                if len(unique) == 2:
                    break

            if len(unique) == 2:
                lines.append(
                    dict(
                        line_family=fam_idx,
                        k=k_idx,                # local index inside family
                        angle=angle,
                        points=unique,
                    )
                )

    return lines
