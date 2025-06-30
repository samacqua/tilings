import numpy as np
import matplotlib.pyplot as plt

# ----------------------- parameters -----------------------
np.random.seed(11)      # remove for a fresh random tiling
R = 15.0                # disk radius of the visible patch

# five “star” directions 36° apart (edge orientations)
angles = 2 * np.pi * np.arange(5) / 5
stars  = np.stack([np.cos(angles), np.sin(angles)], axis=1)           # edges
norms  = np.stack([-stars[:,1],  stars[:,0]], axis=1)                 # line normals = +90°

phi = np.random.rand(5)                # random strip offsets ϕₖ ∈ (0,1)

# integer index ranges that cover the R-disk for each family
n_ranges = [range(int(np.floor(-R - p)) - 2, int(np.ceil(R - p)) + 3) for p in phi]

# ---------------- intersection solver ---------------------
def intersect(k1,n1, k2,n2):
    A = np.stack([norms[k1], norms[k2]])
    b = np.array([n1 + phi[k1], n2 + phi[k2]])
    return np.linalg.solve(A, b)

# ---------------- build the tiling ------------------------
edges = set()
for k1 in range(5):
    for k2 in range(k1+1, 5):
        for n1 in n_ranges[k1]:
            for n2 in n_ranges[k2]:
                # the little parallelogram (n1,n1+1)×(n2,n2+1)
                v00 = intersect(k1,n1,     k2,n2)
                v10 = intersect(k1,n1+1,   k2,n2)
                v01 = intersect(k1,n1,     k2,n2+1)
                v11 = intersect(k1,n1+1,   k2,n2+1)
                if np.linalg.norm((v00+v10+v01+v11)/4) > R:
                    continue          # centre outside disk → discard
                vs = [v00,v10,v11,v01]
                for i in range(4):    # four edges of the rhombus
                    p,q = vs[i], vs[(i+1)%4]
                    if (p[0],p[1]) > (q[0],q[1]):   # orientation-free key
                        p,q = q,p
                    edges.add( (round(p[0],8),round(p[1],8),
                                round(q[0],8),round(q[1],8)) )

# ---------------------------- plot ------------------------
fig, ax = plt.subplots(figsize=(9,9))
ax.set_aspect('equal'); ax.axis('off')
for x1,y1,x2,y2 in edges:
    ax.plot([x1,x2],[y1,y2], lw=0.6)   # default colour cycle; no explicit colours
ax.set_xlim(-R, R); ax.set_ylim(-R, R)
ax.set_title(f"Penrose rhombus tiling patch (R={R})")
plt.tight_layout(); plt.show()
