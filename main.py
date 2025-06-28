import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import os

N_LINE_FAMILIES = 5

def generate_grid_lines(xlim, ylim, offsets):
    """Generates a grid of lines filling x=0-xlim, y=0-ylim from each of N_LINE_FAMILIES families.
    
    Each line family is an evenly spaced angle (e.g. if N_LINE_FAMILIES=5,
    angle between is 2*pi/5). 
    """

    lines = []
    for j in range(N_LINE_FAMILIES):
        angle = j * 2 * np.pi / N_LINE_FAMILIES
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        
        # Determine range of k values needed to show all lines in
        # family that fall within the grid.
        corners = [(xlim[0], ylim[0]), (xlim[1], ylim[0]), 
                   (xlim[0], ylim[1]), (xlim[1], ylim[1])]
        
        k_vals = []
        for x, y in corners:
            k_vals.append(x * cos_a + y * sin_a + offsets[j])
        k_min, k_max = int(np.floor(min(k_vals))), int(np.ceil(max(k_vals)))
        
        # For each line in the family, find the start and end point on the bounding box.
        for k in range(k_min - 1, k_max + 2):

            # Find intersection with bounding box.
            # Line equation: x*cos(a) + y*sin(a) + offset = k
            if abs(sin_a) > 1e-10:
                # Find x values at y boundaries
                x1 = (k - offsets[j] - ylim[0] * sin_a) / cos_a if abs(cos_a) > 1e-10 else None
                x2 = (k - offsets[j] - ylim[1] * sin_a) / cos_a if abs(cos_a) > 1e-10 else None
            
            if abs(cos_a) > 1e-10:
                # Find y values at x boundaries
                y1 = (k - offsets[j] - xlim[0] * cos_a) / sin_a if abs(sin_a) > 1e-10 else None
                y2 = (k - offsets[j] - xlim[1] * cos_a) / sin_a if abs(sin_a) > 1e-10 else None
            
            points = []
            
            # Check intersections with boundaries
            if abs(sin_a) > 1e-10 and x1 is not None and xlim[0] <= x1 <= xlim[1]:
                points.append((x1, ylim[0]))
            if abs(sin_a) > 1e-10 and x2 is not None and xlim[0] <= x2 <= xlim[1]:
                points.append((x2, ylim[1]))
            if abs(cos_a) > 1e-10 and y1 is not None and ylim[0] <= y1 <= ylim[1]:
                points.append((xlim[0], y1))
            if abs(cos_a) > 1e-10 and y2 is not None and ylim[0] <= y2 <= ylim[1]:
                points.append((xlim[1], y2))
            
            if len(points) >= 2:
                lines.append({
                    'line_family': j,
                    'k': k,
                    'angle': angle,
                    'points': points[:2]
                })
    
    return lines

def find_intersections(lines, xlim, ylim, offsets):
    """Find all pairwise intersections of grid lines."""
    intersections = []
    
    for i, line1 in enumerate(lines):
        for j, line2 in enumerate(lines[i+1:], i+1):
            # Lines from the same family will never intersect.
            if line1['line_family'] == line2['line_family']:
                continue
            
            # Solve for intersection
            a1 = line1['angle']
            a2 = line2['angle']
            k1 = line1['k'] - offsets[line1['line_family']]
            k2 = line2['k'] - offsets[line2['line_family']]
            
            cos1, sin1 = np.cos(a1), np.sin(a1)
            cos2, sin2 = np.cos(a2), np.sin(a2)
            
            det = cos1 * sin2 - cos2 * sin1
            if abs(det) < 1e-10:
                continue
            
            x = (k1 * sin2 - k2 * sin1) / det
            y = (k2 * cos1 - k1 * cos2) / det
            
            if xlim[0] <= x <= xlim[1] and ylim[0] <= y <= ylim[1]:
                intersections.append({
                    'point': (x, y),
                    'sets': (line1['line_family'], line2['line_family']),
                    'angles': (a1, a2),
                    'ks': (line1["k"], line2["k"])
                })
    
    return intersections

def create_rhombus(center, angle1, angle2, scale=0.1):
    """Create a rhombus at intersection of two grid lines."""

    # The rhombus has edges parallel to the grid lines
    # Direction vectors along the grid lines
    angle1 += np.pi / 2
    angle2 += np.pi / 2
    d1 = np.array([-np.sin(angle1), np.cos(angle1)])
    d2 = np.array([-np.sin(angle2), np.cos(angle2)])
    
    # Four vertices of rhombus: center + combinations of ±scale*d1 and ±scale*d2
    vertices = [
        center + scale * d1 + scale * d2,   # top
        center - scale * d1 + scale * d2,   # right
        center - scale * d1 - scale * d2,   # bottom
        center + scale * d1 - scale * d2    # left
    ]
    
    # Determine if wide or thin rhombus based on angle difference
    angle_diff = abs(angle2 - angle1)
    if angle_diff > np.pi:
        angle_diff = 2 * np.pi - angle_diff
    
    # Wide rhombus has angle diff of 2π/N_LINE_FAMILIES, thin has 4π/N_LINE_FAMILIES
    is_wide = abs(angle_diff - 2 * np.pi / N_LINE_FAMILIES) < abs(angle_diff - 4 * np.pi / N_LINE_FAMILIES)
    
    return vertices, is_wide

# Set up parameters
box_scale_x, box_scale_y = 10, 10
xlim = (-box_scale_x, box_scale_x)
ylim = (-box_scale_x, box_scale_y)
offsets = np.array([1/np.sqrt(j) for j in range(1, N_LINE_FAMILIES+1)])

# Generate grid lines.
lines = generate_grid_lines(xlim, ylim, offsets=offsets)

# Find intersections
intersections = find_intersections(lines, xlim, ylim, offsets)

# Create rhombi
rhombi = []
for inter in intersections:
    vertices, is_wide = create_rhombus(
        np.array(inter['point']), 
        inter['angles'][0], 
        inter['angles'][1]
    )
    mean_y = np.mean([x[0] for x in vertices])
    mean_x = np.mean([x[1] for x in vertices])
    rhombi.append({
        'vertices': vertices,
        'is_wide': is_wide,
        'center': inter['point'],
        'sets': inter['sets'],
        'angles': inter['angles'],
        "ks": inter["ks"],
        'midpoint': (mean_y, mean_x)
    })

# Figure 1: Just the grid lines
fig1, ax1 = plt.subplots(1, 1, figsize=(10, 10))
for line in lines:
    if len(line['points']) >= 2:
        x_vals = [p[0] for p in line['points']]
        y_vals = [p[1] for p in line['points']]
        # ax1.plot(x_vals, y_vals, "k-", linewidth=0.5*(abs(line["k"])+1), alpha=0.7)
        ax1.plot(x_vals, y_vals, "k-", linewidth=0.5, alpha=0.7)
ax1.set_xlim(xlim)
ax1.set_ylim(ylim)
ax1.set_aspect('equal')
ax1.set_title('de Bruijn Grid Lines')
ax1.grid(False)
ax1.legend()
plt.savefig('debruijn_grid.png', dpi=150, bbox_inches='tight')
plt.close()

# Figure 2: Grid lines with rhombi overlaid
fig2, ax2 = plt.subplots(1, 1, figsize=(10, 10))
# selective_k = -11
# selective_angle = 2*np.pi / 5
selective_k, selective_angle = None, None
for line in lines:
    if len(line['points']) >= 2:
        x_vals = [p[0] for p in line['points']]
        y_vals = [p[1] for p in line['points']]
        linewidth = 0.5
        if selective_angle is not None and line["angle"] != selective_angle:
            continue
        if selective_k is not None and line["k"] != selective_k:
            continue
        ax2.plot(x_vals, y_vals, 'k-', linewidth=0.5, alpha=0.5)

for rhombus in rhombi:
    should_skip = True
    for a, k in zip(rhombus["angles"], rhombus["ks"]):
        ang_match, k_match = True, True
        if selective_angle is not None and selective_angle != a:
            ang_match = False
        if selective_k is not None and selective_k != k:
            k_match = False
        if ang_match and k_match:
            should_skip = False
            break
    if should_skip:
        continue
    print([np.degrees(a) for a in rhombus["angles"]])
    print(rhombus["ks"])
    vertices = rhombus['vertices']
    color = 'lightblue' if rhombus['is_wide'] else 'lightcoral'
    poly = Polygon(vertices, facecolor=color, edgecolor='black', 
                   linewidth=0.8, alpha=0.7)
    # if 11 in rho
    # breakpoint()
    ax2.add_patch(poly)

ax2.set_xlim(xlim)
ax2.set_ylim(ylim)
ax2.set_aspect('equal')
ax2.set_title('de Bruijn Grid with Rhombi')
ax2.grid(True, alpha=0.3)
plt.savefig('debruijn_grid_rhombi.png', dpi=150, bbox_inches='tight')
plt.close()

# Figure 3: Just the rhombi
fig3, ax3 = plt.subplots(1, 1, figsize=(10, 10))
for rhombus in rhombi:
    vertices = rhombus['vertices']
    color = 'lightblue' if rhombus['is_wide'] else 'lightcoral'
    poly = Polygon(vertices, facecolor=color, edgecolor='black', 
                   linewidth=0.8)
    ax3.add_patch(poly)

ax3.set_xlim(xlim)
ax3.set_ylim(ylim)
ax3.set_aspect('equal')
ax3.set_title('Penrose Tiling (Rhombus Pattern)')
ax3.grid(False)
ax3.axis('off')
plt.savefig('penrose_tiling.png', dpi=150, bbox_inches='tight')
plt.close()

k_angle_points = {}
for r in rhombi:
    for k, angle in zip(r["ks"], r["angles"]):
        k_angle_points.setdefault((k, angle), []).append(r)

def _extreme_vertices(vertices, direction, farthest=True):
    """Return the two vertices having the min/max projection on `direction`."""
    proj = [np.dot(v, direction) for v in vertices]
    extreme_val = max(proj) if farthest else min(proj)
    return [v for v, p in zip(vertices, proj) if np.isclose(p, extreme_val)]


# ---------------------------------------------------------------------------
# Helper: build a contiguous rhombus chain and save it as a PNG
# ---------------------------------------------------------------------------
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
    plt.savefig(fname, dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Helper: build a contiguous rhombus chain and save it as a PNG
# ---------------------------------------------------------------------------
def build_chain(shape_ordering, line_angle, k, templates=None, scale=1.0, debug=False):
    """
    shape_ordering : list[bool]          – True → wide, False → thin
    line_angle     : float               – radians, direction of the line family
    k              : int                 – line index, used for filenames
    templates      : list[dict] | None   – actual rhombi along the line
    scale          : float               – edge length multiplier
    """
    unit_dir = np.array([-np.sin(line_angle), np.cos(line_angle)])

    # helper to centre & scale an existing rhombus -----------------------
    def _prep_vertices(verts):
        verts = np.asarray(verts, dtype=float)
        verts -= verts.mean(axis=0)      # centre at origin
        return verts * scale

    # -- first rhombus ---------------------------------------------------
    if templates:
        first_verts = _prep_vertices(templates[0]['vertices'])
        current_is_wide = templates[0]['is_wide']
    else:
        angle2 = line_angle + (
            2 * np.pi / N_LINE_FAMILIES if shape_ordering[0] else 4 * np.pi / N_LINE_FAMILIES
        )
        first_verts, _ = create_rhombus(np.zeros(2), line_angle, angle2, scale=scale)
        current_is_wide = shape_ordering[0]

    chain = [(first_verts, current_is_wide)]
    front_edge = _extreme_vertices(first_verts, unit_dir, farthest=True)

    # save initial state -------------------------------------------------
    if debug: _save_chain(chain, unit_dir, k, line_angle, step=0, scale=scale)

    # -- grow chain ------------------------------------------------------
    steps = zip(
        shape_ordering[1:],                       # wide / thin flags
        templates[1:] if templates else [None]*(len(shape_ordering)-1)
    )
    for step_idx, (is_wide, tpl) in enumerate(steps, start=1):
        if tpl is not None:
            temp_verts = _prep_vertices(tpl['vertices'])
        else:
            angle2 = line_angle + (
                2 * np.pi / N_LINE_FAMILIES if is_wide else 4 * np.pi / N_LINE_FAMILIES
            )
            temp_verts, _ = create_rhombus(np.zeros(2), line_angle, angle2, scale=scale)

        rear_edge = _extreme_vertices(temp_verts, unit_dir, farthest=False)
        shift = np.mean(front_edge, axis=0) - np.mean(rear_edge, axis=0)
        moved = [v + shift for v in temp_verts]

        chain.append((moved, is_wide))
        front_edge = _extreme_vertices(moved, unit_dir, farthest=True)

        # save intermediate state ---------------------------------------
        if debug: _save_chain(chain, unit_dir, k, line_angle, step=step_idx, scale=scale)


    # -- final plot -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 4))
    for verts, is_wide in chain:
        ax.add_patch(
            Polygon(
                verts,
                facecolor="lightblue" if is_wide else "lightcoral",
                edgecolor="black",
                linewidth=0.8,
            )
        )
        
    pts = np.vstack([v for verts, _ in chain for v in verts])
    pad = 0.5 * scale
    ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
    ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Line k={k}, angle={np.degrees(line_angle):.1f}° (final)")
    fname = f"line_chain/line_chain_k{k}_a{int(np.degrees(line_angle))}.png"
    os.makedirs("line_chain", exist_ok=True)
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()

# ---------------------------------------------------------------------------
# Build & plot a chain for every (k, angle) pair
# ---------------------------------------------------------------------------
for (k, angle), group in k_angle_points.items():
    # order rhombi along the actual line direction
    dir_vec = np.array([-np.sin(angle), np.cos(angle)])
    group.sort(key=lambda r: np.dot(dir_vec, np.array(r['center'])))
    angle_deg = angle / (2*np.pi) * 360
    ordering = [r['is_wide'] for r in group]

    build_chain(ordering, angle, k, templates=group)   # pass actual rhombi

# ---------------------------------------------------------------------------
# 1.  Build a neighbour dictionary
# ---------------------------------------------------------------------------
def compute_neighbors(rhombi):
    """
    Returns
    -------
    dict[int, set[int]]
        rhombus-index → indices of its neighbours
    Two rhombi are neighbours when they are consecutive along either of the
    two grid-lines that define them (same (k, angle) pair).
    """
    # Tag every rhombus with an index we can reference later
    for idx, r in enumerate(rhombi):
        r['idx'] = idx

    # --- group rhombi by each (k, angle) pair they belong to ---------------
    groups = defaultdict(list)
    for r in rhombi:
        for k, a in zip(r['ks'], r['angles']):
            groups[(k, a)].append(r)

    # --- sort the rhombi inside every line-group ---------------------------
    for (k, a), grp in groups.items():
        direction = np.array([-np.sin(a), np.cos(a)])   # unit vector of the line
        grp.sort(key=lambda r: np.dot(direction, r['center']))

    # --- collect neighbours ------------------------------------------------
    neigh = {r['idx']: set() for r in rhombi}
    for grp in groups.values():
        for j, r in enumerate(grp):
            if j > 0:
                neigh[r['idx']].add(grp[j-1]['idx'])
            if j < len(grp) - 1:
                neigh[r['idx']].add(grp[j+1]['idx'])
    return neigh


# ---------------------------------------------------------------------------
# 2.  Plot the “web” (rhombi + neighbour links)
# ---------------------------------------------------------------------------
def build_web(rhombi, neighbours, scale=1.0, outfile='rhombus_web.png'):
    """
    Re-lay the full tiling by gluing each rhombus to its neighbours.
    Uses breadth-first propagation starting from rhombi[0].
    """
    placed = {}                                # idx → list[vertices]

    # --- helper ------------------------------------------------------------
    def _prep_vertices(verts):
        verts = np.asarray(verts, dtype=float)
        verts -= verts.mean(axis=0)            # centre at origin
        return verts * scale

    def _place_neighbor(base_idx, neigh_idx):
        """
        Translate the ACTUAL neighbour rhombus so that its shared edge aligns
        with `base_idx` – identical idea to `build_chain`.
        """
        base_verts = placed[base_idx]
        r_base, r_neigh = rhombi[base_idx], rhombi[neigh_idx]

        # shared grid-line angle & corresponding direction vector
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
        # shared_angle_ = next(a for a in r_base['angles'] if a in r_neigh['angles'])
        assert shared_angle is not None
        d = np.array([-np.sin(shared_angle), np.cos(shared_angle)])

        # vertices of neighbour (centred + scaled, *no* re-creation)
        neigh_verts = _prep_vertices(r_neigh['vertices'])

        # decide placement side (+ / − along `d`)
        sign = np.sign(np.dot(np.array(r_neigh['center']) - np.array(r_base['center']), d))
        assert sign != 0
        sign = 1 if sign >= 0 else -1  # guard zero

        front_edge  = _extreme_vertices(base_verts,  d, farthest=(sign > 0))
        rear_edge_n = _extreme_vertices(neigh_verts, d, farthest=(sign < 0))

        shift = np.mean(front_edge, axis=0) - np.mean(rear_edge_n, axis=0)
        placed[neigh_idx] = [v + shift for v in neigh_verts]

    # --- seed with first rhombus ------------------------------------------
    s0 = 0
    placed[s0] = _prep_vertices(rhombi[s0]['vertices'])

    queue, seen = [s0], {s0}
    while queue:
        idx = queue.pop(0)
        for nbr in neighbours[idx]:
            if nbr in seen:
                continue
            _place_neighbor(idx, nbr)
            seen.add(nbr)
            queue.append(nbr)

    # --- plot --------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 10))
    for idx, verts in placed.items():
        ax.add_patch(
            Polygon(
                verts,
                facecolor='lightblue' if rhombi[idx]['is_wide'] else 'lightcoral',
                edgecolor='black',
                linewidth=0.8,
            )
        )

        # Add label.
        # centroid = np.mean(verts, axis=0)
        # ax.text(
        #     centroid[0], centroid[1], str(idx),
        #     ha='center', va='center',
        #     fontsize=6, color='black', zorder=5
        # )

    pts = np.vstack([v for verts in placed.values() for v in verts])
    pad = 0.5 * scale
    ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad)
    ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Penrose Web – all neighbours touching')
    plt.savefig(outfile, dpi=150, bbox_inches='tight')
    plt.close()

neigh = compute_neighbors(rhombi)
print(neigh)
build_web(rhombi, neigh)

print(f"Generated {len(lines)} grid lines")
print(f"Found {len(intersections)} intersections")
print(f"Created {len(rhombi)} rhombi")
print(f"Wide rhombi: {sum(1 for r in rhombi if r['is_wide'])}")
print(f"Thin rhombi: {sum(1 for r in rhombi if not r['is_wide'])}")