# On de Bruijn Grids and Tilings

In a note on aperiodic tilings we discussed how the inflation and substitution method can be used to generate arbitrarily large Penrose tilings. A different – and very striking – approach was devised by the Dutch mathematician N. G. de Bruijn in 1981. It is most easily described in terms of the “rhombus” form of Penrose tiles, i.e., the two proto-tiles are both four-sided parallelograms with unit edge lengths and interior angles in the proportions 1:4 and 2:3 as shown below.

[img not shown]

Since all the edges have the same length, the edge lengths impose no restriction on how we may adjoin tiles. At this stage, the only requirement is that the vertex angles meeting at any point must sum to 2π = 10θ. In other words, only the angles of intersection are important, not the metrical distances, so any conformal mapping of the edges would be acceptable. This beautiful insight enables us to determine a complete aperiodic tiling of the plane simply by mapping from the intersections of five sets of parallel grid lines, at unit intervals, directed at angles of 2π/5, as illustrated below.

[img not shown]

$$
x_{jk} \cos\left( j \frac{2\pi}{5} \right) + y_{jk} \sin\left( j \frac{2\pi}{5} \right) + \sigma_j = k
$$

where $\sigma_j$ is an offset of the jth set of lines in the direction normal to the lines. In order to map the intersections of these lines to the joined edges of a tiling, we need to ensure that no more than two lines meet at any given point. This can be achieved by suitable choice of the offsets. To show this, we first note that every pair of lines (from two different sets) intersects at exactly one point, which can be found by simultaneously solving the equations

$$
\begin{aligned}
x \cos\left( j_1 \frac{2\pi}{5} \right) + y \sin\left( j_1 \frac{2\pi}{5} \right) &= k_1 - \sigma_{j_1} \\
x \cos\left( j_2 \frac{2\pi}{5} \right) + y \sin\left( j_2 \frac{2\pi}{5} \right) &= k_2 - \sigma_{j_2}
\end{aligned}
$$

Solving each of these for the x coordinate of the intersection point and setting the those values equal to each other, we get the following equation for the y coordinate of the intersection point

$$
y = \frac{c_2 \mu_1 - c_1 \mu_2}{s_{12}}
$$

where, for brevity, we have defined the symbols

$$
c_n = \cos\left( j_n \frac{2\pi}{5} \right) \qquad
s_{mn} = \sin\left( (j_m - j_n) \frac{2\pi}{5} \right) \qquad
\mu_n = k_n - \sigma_{j_n}
$$

Now, if a third line (not parallel to either of the first two), characterized by $k_3$ and $\sigma_3$,  intersects with these two lines at this same point, we would necessarily have

$$
\frac{c_2 \mu_1 - c_1 \mu_2}{s_{12}} = \frac{c_3 \mu_2 - c_2 \mu_3}{s_{23}} = \frac{c_1 \mu_3 - c_3 \mu_1}{s_{31}}
$$

It follows that $\mu_1$, $\mu_2$, $\mu_3$ are proportional to $c_1$, $c_2$, $c_3$. The values of $\cos(2\pi j/5)$ for $j = 0$ to $4$ are

$$
1 \quad \frac{\sqrt{5} - 1}{4} \quad -\frac{\sqrt{5} + 1}{4} \quad -\frac{\sqrt{5} + 1}{4} \quad \frac{\sqrt{5} - 1}{4}
$$

respectively, so each ratios of μ values must equal a ratio of two of these cosine values. The ratio of any two of these cosines is either irrational or unity. We can exclude the possibility of a unit ratio by simply making the $\sigma$ values distinct and non-complementary, so that the $\mu$ values are all distinct. We can also exclude the possibility of an irrational ratio by choosing rational values of $\sigma$ (and hence of $\mu$). Therefore, if the values of $\sigma_j$ are all rational and distinct, and no two of them sum to an integer, it is impossible for three of the grid lines to intersect at any point.

At each intersection between two grid lines we can construct a rhombus with faces normal to those grid lines. This is illustrated in the figure below for a typical region of the grid.

[img not shown]

Notice that there are just two kinds of intersections, corresponding to the wide rhombus and the thin rhombus discussed previously. The grid lines provide a complete mapping for a tiling of the plane, and we can now assemble the tiles in the indicated pattern to give the coherent cluster shown below.

[img not shown]