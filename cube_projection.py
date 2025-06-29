import numpy as np
import pandas as pd

# ------------------ PARAMETERS ------------------
np.random.seed(5)            # deterministic randomness; remove for fresh offsets
R = 5.0                       # bounding circle radius in the plane

# five 2-D direction vectors at 72° increments
angles = 2 * np.pi * np.arange(5) / 5
dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # shape (5,2)

# random offsets φ_k ∈ (0,1) for each family (strip position)
phi_offsets = np.random.rand(5)

# build index ranges for each family so that relevant lines cover the bounding circle
n_ranges = []
for k in range(5):
    n_min = int(np.floor(-R - phi_offsets[k])) - 1
    n_max = int(np.ceil(R - phi_offsets[k])) + 1
    n_ranges.append(range(n_min, n_max + 1))

# ------------------ RHOMBUS ENUMERATION ------------------
def line_intersection(k1, n1, k2, n2):
    """
    Solve d_k1 · x = n1 + φ_k1
          d_k2 · x = n2 + φ_k2
    for x ∈ ℝ².
    """
    A = np.stack([dirs[k1], dirs[k2]], axis=0)
    b = np.array([n1 + phi_offsets[k1], n2 + phi_offsets[k2]])
    return np.linalg.solve(A, b)

# store rhombs by hashing their sorted rounded vertices
thin_set = set()
thick_set = set()

for k1 in range(5):
    for k2 in range(k1 + 1, 5):
        # angle classification
        delta = (k2 - k1) % 5
        rhomb_type = "thin" if delta in (1, 4) else "thick"  # 36° vs 72°
        for n1 in n_ranges[k1]:
            for n2 in n_ranges[k2]:
                # vertices of the parallelogram cell (n1,n1+1) × (n2,n2+1)
                v00 = line_intersection(k1, n1,     k2, n2)
                v10 = line_intersection(k1, n1 + 1, k2, n2)
                v01 = line_intersection(k1, n1,     k2, n2 + 1)
                v11 = line_intersection(k1, n1 + 1, k2, n2 + 1)
                # quick circumscribed-circle test: keep rhomb if its centre is in the bounding disk
                centre = (v00 + v10 + v01 + v11) / 4
                if np.linalg.norm(centre) > R:
                    continue
                # canonical representation of the rhomb (sorted vertices, rounded for hashing)
                verts = np.stack([v00, v10, v11, v01])
                key = tuple(map(tuple, np.round(verts[np.lexsort(verts.T)], 8)))
                if rhomb_type == "thin":
                    thin_set.add(key)
                else:
                    thick_set.add(key)

counts = pd.DataFrame({
    "rhombus type": ["thin (36°/144°)", "thick (72°/108°)"],
    "count": [len(thin_set), len(thick_set)]
})

print(counts)
print(f"{len(thick_set) / len(thin_set)=}")
print(f"{len(thin_set) / len(thick_set)=}")
