import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
from itertools import combinations

def generate_grid_lines(xlim, ylim, n_lines=20, offsets=None):
    """Generate de Bruijn grid lines."""
    if offsets is None:
        # Use irrational offsets to ensure no triple intersections
        offsets = np.array([0, 0.1, 0.27, 0.41, 0.53])
    
    lines = []
    for j in range(5):
        angle = j * 2 * np.pi / 5
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        
        # Determine range of k values needed
        corners = [(xlim[0], ylim[0]), (xlim[1], ylim[0]), 
                   (xlim[0], ylim[1]), (xlim[1], ylim[1])]
        
        k_vals = []
        for x, y in corners:
            k_vals.append(x * cos_a + y * sin_a + offsets[j])
        
        k_min, k_max = int(np.floor(min(k_vals))), int(np.ceil(max(k_vals)))
        
        for k in range(k_min - 1, k_max + 2):
            # Find intersection with bounding box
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
                    'set': j,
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
            if line1['set'] == line2['set']:
                continue
            
            # Solve for intersection
            a1 = line1['angle']
            a2 = line2['angle']
            k1 = line1['k'] - offsets[line1['set']]
            k2 = line2['k'] - offsets[line2['set']]
            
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
                    'sets': (line1['set'], line2['set']),
                    'angles': (a1, a2)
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
        center,
        center + scale * d1,
        center + scale * d1 + scale * d2,
        center + scale * d2
    ]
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
    
    # Wide rhombus has angle diff of 2π/5, thin has 4π/5
    is_wide = abs(angle_diff - 2 * np.pi / 5) < abs(angle_diff - 4 * np.pi / 5)
    
    return vertices, is_wide

# Set up parameters
xlim = (-10, 10)
ylim = (-10, 10)
offsets = np.array([0, 0.1, 0.27, 0.41, 0.53])

# Generate grid lines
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
    rhombi.append({
        'vertices': vertices,
        'is_wide': is_wide,
        'center': inter['point']
    })

# Figure 1: Just the grid lines
fig1, ax1 = plt.subplots(1, 1, figsize=(10, 10))
for line in lines:
    if len(line['points']) >= 2:
        x_vals = [p[0] for p in line['points']]
        y_vals = [p[1] for p in line['points']]
        ax1.plot(x_vals, y_vals, 'k-', linewidth=0.5, alpha=0.7)
ax1.set_xlim(xlim)
ax1.set_ylim(ylim)
ax1.set_aspect('equal')
ax1.set_title('de Bruijn Grid Lines')
ax1.grid(True, alpha=0.3)
plt.savefig('debruijn_grid.png', dpi=150, bbox_inches='tight')
plt.close()

# Figure 2: Grid lines with rhombi overlaid
fig2, ax2 = plt.subplots(1, 1, figsize=(10, 10))
for line in lines:
    if len(line['points']) >= 2:
        x_vals = [p[0] for p in line['points']]
        y_vals = [p[1] for p in line['points']]
        ax2.plot(x_vals, y_vals, 'k-', linewidth=0.5, alpha=0.5)

for rhombus in rhombi:
    vertices = rhombus['vertices']
    color = 'lightblue' if rhombus['is_wide'] else 'lightcoral'
    poly = Polygon(vertices, facecolor=color, edgecolor='black', 
                   linewidth=0.8, alpha=0.7)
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

# Figure 4: The tiling
# TODO: Implement this based on following lines to find neighbors.

ax3.set_xlim(xlim)
ax3.set_ylim(ylim)
ax3.set_aspect('equal')
ax3.set_title('Penrose Tiling (Rhombus Pattern)')
ax3.grid(False)
ax3.axis('off')
plt.savefig('penrose_tiling.png', dpi=150, bbox_inches='tight')
plt.close()

print(f"Generated {len(lines)} grid lines")
print(f"Found {len(intersections)} intersections")
print(f"Created {len(rhombi)} rhombi")
print(f"Wide rhombi: {sum(1 for r in rhombi if r['is_wide'])}")
print(f"Thin rhombi: {sum(1 for r in rhombi if not r['is_wide'])}")