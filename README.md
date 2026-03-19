# De Bruijn Tilings

Generate aperiodic rhombus tilings of the plane using the de Bruijn grid method. Supports classic Penrose tilings (N=5), higher-order generalizations, random grids, and n-cube projections.

<p align="center">
  <img src="assets/regular.png" width="45%" />
  <img src="assets/regular_n12.png" width="45%" />
</p>
<p align="center">
  <em>Left: Penrose tiling (N=5) &nbsp;·&nbsp; Right: 12-fold symmetric tiling (N=12)</em>
</p>

## How it works

In 1981, N. G. de Bruijn showed that Penrose tilings can be constructed from the intersections of families of parallel lines. The idea:

1. **Draw N families of parallel lines** at evenly spaced angles (e.g. 5 families at 36° apart for a Penrose tiling). Small rational offsets ensure no three lines meet at a single point.
2. **At each intersection**, two line families cross at some angle — this defines a rhombus whose edges are perpendicular to those two families. With N=5, only two distinct rhombus shapes appear: a "wide" one (72°) and a "thin" one (36°).
3. **Assemble the tiling** by placing rhombi edge-to-edge via BFS along shared grid lines, producing a gap-free, overlap-free aperiodic tiling.

<p align="center">
  <img src="assets/grid.png" width="30%" />
  <img src="assets/grid_rhombi.png" width="30%" />
  <img src="assets/regular.png" width="30%" />
</p>
<p align="center">
  <em>Grid lines → rhombi at intersections → assembled tiling</em>
</p>

The beauty is that the grid lines encode *all* the combinatorial information needed to tile the plane — the assembly step is purely topological.

This generalizes beyond N=5. Any N≥3 produces a valid tiling with ⌊N/2⌋ distinct rhombus types. The repo also supports random line arrangements and projections of n-dimensional hypercubes to 2D, which produce tilings with different symmetry properties.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib tqdm imageio opencv-python Pillow cairosvg
```

## Usage

### Generate a tiling

```bash
python main.py -N 5 -B 5 -O out
```

| Flag | Long form | Description | Default |
|------|-----------|-------------|---------|
| `-N` | `--n-line-families` | Number of line families (5 = Penrose) | 5 |
| `-B` | `--box-scale` | Half-width of the bounding box | 5 |
| `-R` | `--rotation-angle` | Global rotation in units of π | 0 |
| `-L` | `--line-width` | Stroke width for rendered edges | 0.8 |
| `-O` | `--out-dir` | Output directory | `out` |
| `-G` | `--grid` | Grid type: `regular`, `random`, `random-ang`, `projection` | `regular` |
| `-S` | `--seed` | RNG seed (for random/projection grids) | 0 |
| | `--no-color` | Render all tiles white | off |

### Grid types

- **`regular`** — Classic de Bruijn grid. N families of parallel lines at angles jπ/N. Produces standard Penrose tilings when N=5.
- **`random`** — N completely random lines crossing the bounding box.
- **`random-ang`** — N families with random orientations but regular parallel spacing within each family.
- **`projection`** — Projects edges of the N-dimensional hypercube onto 2D via a random orthonormal basis. Line families emerge from parallel edges of the hypercube.

<p align="center">
  <img src="assets/regular.png" width="22%" />
  <img src="assets/random.png" width="22%" />
  <img src="assets/random_ang.png" width="22%" />
  <img src="assets/projection.png" width="22%" />
</p>
<p align="center">
  <code>regular</code> · <code>random</code> · <code>random-ang</code> · <code>projection</code>
</p>

### Batch generation

Generate tilings for N=3 through N=100:

```bash
./run_tilings.sh
```

### Rotation animation

Sweep through rotation angles and compile into a video:

```bash
./make_rotations_anim.sh
```

### Utilities

Convert SVGs to PNG:

```bash
python svg2png.py -p "out/*.svg" -s 1024
```

Create a video from a sequence of images:

```bash
python create_anim.py -i "out_rot_*/tiling.png" -o rotation_animation.mp4 -f 30
```

### Notebook

`projections.ipynb` provides an interactive visualization of n-cube projections with a slider to vary the projection basis.

## Output

Each run produces four files in the output directory:

| File | Contents |
|------|----------|
| `grid.svg` | The raw grid lines |
| `grid_rhombi.svg` | Grid lines with rhombi overlaid at intersections |
| `rhombi.svg` | Rhombi only (pre-assembly) |
| `tiling.svg` | The final assembled tiling |

Rhombi are colored by their smallest internal angle, so each distinct tile shape gets its own color.

## References

- de Bruijn, N. G. (1981). "Algebraic theory of Penrose's non-periodic tilings of the plane"
- [Penrose Tiling Explained](https://preshing.com/20110831/penrose-tiling-explained/) — Preshing
- [De Bruijn Tilings](https://www.adamponting.com/de-bruijn-tilings/) — Adam Ponting
- [MathPages: Penrose Tiles](https://www.mathpages.com/home/kmath621/kmath621.htm)
- [Cornell lecture notes](https://pi.math.cornell.edu/~klindsey/presentations/PenroseLifePresentation.pdf)
