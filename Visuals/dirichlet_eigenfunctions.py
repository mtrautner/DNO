"""
Dirichlet Laplacian eigenfunctions on star and frog domains.

Approach:
  - Boundary shapes defined via polar parametrization
  - Meshed by Delaunay triangulation of grid + boundary points
  - P1 FEM stiffness and consistent mass matrices assembled
  - Dirichlet BCs enforced by removing boundary DOFs
  - Eigenproblem solved with scipy.sparse.linalg.eigsh
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.path import Path
from scipy.spatial import Delaunay
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh


# ---------------------------------------------------------------------------
# Domain boundary parametrizations
# ---------------------------------------------------------------------------

def star_boundary(n=400):
    """5-pointed star via polar r(t) = 0.4 + 0.6|cos(2.5t)|."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 0.38 + 0.62 * np.abs(np.cos(2.5 * t))
    return r * np.cos(t), r * np.sin(t)


def frog_boundary(n=500):
    """
    Frog silhouette via polar parametrization:
      - elliptical body squashed horizontally
      - two eye bumps near the top
      - two hind-leg bumps near the bottom sides
    """
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)

    # Base body: slightly wider than tall
    r = 0.75 + 0.18 * np.cos(2 * t) - 0.06 * np.cos(4 * t)

    # Eye bumps centred at t ~ pi/2 ± 0.45
    for t0 in [np.pi / 2 - 0.45, np.pi / 2 + 0.45]:
        r += 0.22 * np.exp(-18 * (t - t0) ** 2)
        # wrap-around term (eyes are near top, no wrap issue here)

    # Hind-leg bumps centred at t ~ 3pi/2 ± 0.8
    for t0 in [3 * np.pi / 2 - 0.8, 3 * np.pi / 2 + 0.8]:
        r += 0.18 * np.exp(-12 * (t - t0) ** 2)

    # Slight taper at the front (bottom of frog)
    r -= 0.07 * np.exp(-8 * (t - 3 * np.pi / 2) ** 2)

    x = r * np.cos(t)
    y = 0.82 * r * np.sin(t)   # squash vertically a little
    return x, y


# ---------------------------------------------------------------------------
# Meshing
# ---------------------------------------------------------------------------

def mesh_domain(bx, by, grid_n=60, extra_refine=True):
    """
    Build a triangular mesh inside the polygon (bx, by).

    Steps:
      1. Fill bounding box with a regular grid, keep interior points.
      2. Add the boundary polygon vertices.
      3. Delaunay-triangulate the combined point set.
      4. Discard triangles whose centroid lies outside the domain.

    Returns
    -------
    pts      : (N, 2) node coordinates
    tris     : (T, 3) triangle connectivity
    is_bndry : (N,) boolean, True for boundary nodes
    """
    path = Path(np.column_stack([bx, by]))

    xmin, xmax = bx.min(), bx.max()
    ymin, ymax = by.min(), by.max()

    xs = np.linspace(xmin, xmax, grid_n)
    ys = np.linspace(ymin, ymax, grid_n)
    gx, gy = np.meshgrid(xs, ys)
    grid_pts = np.column_stack([gx.ravel(), gy.ravel()])

    inside = path.contains_points(grid_pts)
    interior_pts = grid_pts[inside]

    bndry_pts = np.column_stack([bx, by])
    all_pts = np.vstack([interior_pts, bndry_pts])

    # Remove duplicates (tolerance-based)
    all_pts = np.unique(all_pts.round(8), axis=0)

    tri = Delaunay(all_pts)
    tris = tri.simplices

    # Keep only triangles whose centroid is inside
    centroids = all_pts[tris].mean(axis=1)
    keep = path.contains_points(centroids)
    tris = tris[keep]

    # Mark boundary nodes: any node within tolerance of the boundary polygon
    # Use the boundary index from bndry_pts
    bndry_path = Path(np.column_stack([bx, by]), closed=True)
    # A node is on the boundary if it is NOT strictly interior
    # We test with a tiny radius_tol: node is boundary if it's NOT
    # contained in a slightly shrunk version of the path.
    # Simpler: a node is interior if it was in interior_pts, else boundary.
    n = len(all_pts)
    is_bndry = np.ones(n, dtype=bool)

    # Mark interior grid points as non-boundary
    for pt in interior_pts:
        dists = np.linalg.norm(all_pts - pt, axis=1)
        idx = np.argmin(dists)
        if dists[idx] < 1e-7:
            is_bndry[idx] = False

    return all_pts, tris, is_bndry


# ---------------------------------------------------------------------------
# FEM assembly  (P1 elements)
# ---------------------------------------------------------------------------

def assemble_fem(pts, tris):
    """
    Assemble global P1 stiffness K and consistent mass M matrices.

    For a triangle with vertices p0, p1, p2:
      Area A = 0.5 |det([p1-p0, p2-p0])|
      Gradients: ∇φ_i = (b_i, c_i) / (2A)
        b0 = y1-y2,  c0 = x2-x1
        b1 = y2-y0,  c1 = x0-x2
        b2 = y0-y1,  c2 = x1-x0
      K_e[i,j] = (b_i b_j + c_i c_j) / (4A)
      M_e[i,j] = A/12 * (1 + delta_ij)
    """
    n = len(pts)
    K = lil_matrix((n, n))
    M = lil_matrix((n, n))

    for tri in tris:
        i0, i1, i2 = tri
        p0, p1, p2 = pts[i0], pts[i1], pts[i2]

        # Signed area (may be negative for CW orientation)
        A2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])
        A = abs(A2) / 2.0
        if A < 1e-14:
            continue

        b = np.array([p1[1] - p2[1], p2[1] - p0[1], p0[1] - p1[1]])
        c = np.array([p2[0] - p1[0], p0[0] - p2[0], p1[0] - p0[0]])

        Ke = np.outer(b, b) + np.outer(c, c)
        Ke /= (4 * A)

        Me = np.full((3, 3), A / 12.0)
        Me[0, 0] += A / 12.0
        Me[1, 1] += A / 12.0
        Me[2, 2] += A / 12.0

        idx = [i0, i1, i2]
        for a in range(3):
            for bb_ in range(3):
                K[idx[a], idx[bb_]] += Ke[a, bb_]
                M[idx[a], idx[bb_]] += Me[a, bb_]

    return csr_matrix(K), csr_matrix(M)


# ---------------------------------------------------------------------------
# Eigenvalue solver with Dirichlet BCs
# ---------------------------------------------------------------------------

def solve_dirichlet_laplacian(pts, tris, is_bndry, n_eigs=10):
    """
    Solve  K_int u = λ M_int u  on interior DOFs only.
    Returns eigenvalues and full-domain eigenvectors (zero on boundary).
    """
    K, M = assemble_fem(pts, tris)

    int_idx = np.where(~is_bndry)[0]
    Ki = K[np.ix_(int_idx, int_idx)]
    Mi = M[np.ix_(int_idx, int_idx)]

    # k+1 to be safe, then take first k
    vals, vecs = eigsh(Ki, k=n_eigs + 2, M=Mi, sigma=0, which='LM',
                       tol=1e-10, maxiter=10000)

    # Sort ascending
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    vals, vecs = vals[:n_eigs], vecs[:, :n_eigs]

    # Embed into full DOF vector
    full_vecs = np.zeros((len(pts), n_eigs))
    full_vecs[int_idx] = vecs

    return vals, full_vecs


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_eigenfunctions_3d(pts, tris, vals, vecs, title, filename, n_eigs=10):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    cols = 5
    rows = (n_eigs + cols - 1) // cols
    fig = plt.figure(figsize=(cols * 3.4, rows * 3.2))

    for k in range(n_eigs):
        ax = fig.add_subplot(rows, cols, k + 1, projection='3d')
        u = vecs[:, k]
        u = u / np.max(np.abs(u))

        # Build triangle vertex arrays for Poly3DCollection
        verts = []
        colors = []
        cmap = plt.cm.hot
        for tri in tris:
            xyz = np.column_stack([pts[tri, 0], pts[tri, 1], u[tri]])
            verts.append(xyz)
            abs_mean = np.abs(u[tri]).mean()
            colors.append(cmap(abs_mean))

        poly = Poly3DCollection(verts, facecolors=colors, edgecolors='none',
                                linewidths=0, antialiased=False)
        ax.add_collection3d(poly)

        # Set axis limits
        ax.set_xlim(pts[:, 0].min(), pts[:, 0].max())
        ax.set_ylim(pts[:, 1].min(), pts[:, 1].max())
        ax.set_zlim(-1.1, 1.1)

        ax.set_title(f'$\\lambda_{k+1} = {vals[k]:.3f}$', fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([-1, 0, 1])
        ax.tick_params(labelsize=6)
        ax.view_init(elev=30, azim=-60)

    for k in range(n_eigs, rows * cols):
        fig.add_subplot(rows, cols, k + 1).axis('off')

    fig.suptitle(title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f'Saved {filename}')
    plt.close()


def plot_eigenfunctions(pts, tris, vals, vecs, title, filename, n_eigs=10,
                        bx=None, by=None):
    cols = 5
    rows = (n_eigs + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.0))
    axes = axes.ravel()

    triang = mtri.Triangulation(pts[:, 0], pts[:, 1], tris)

    lim = 1.0
    tcf = None
    for k in range(n_eigs):
        ax = axes[k]
        u = vecs[:, k]
        u = u / np.max(np.abs(u))
        tcf = ax.tripcolor(triang, u, shading='gouraud', cmap='RdBu_r',
                           vmin=-lim, vmax=lim)
        if bx is not None and by is not None:
            ax.plot(np.append(bx, bx[0]), np.append(by, by[0]),
                    'k-', lw=1.2)
        # ax.set_title(f'$\\lambda_{k+1} = {vals[k]:.3f}$', fontsize=9)
        ax.set_aspect('equal')
        ax.axis('off')

    for k in range(n_eigs, len(axes)):
        axes[k].axis('off')

    fig.suptitle(title, fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 0.92, 1])
    fig.colorbar(tcf, ax=axes[:n_eigs].tolist(), fraction=0.02, pad=0.02,
                 label='u (normalised)')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f'Saved {filename}')
    plt.close()


def plot_domain(bx, by, pts, tris, title, filename):
    fig, ax = plt.subplots(figsize=(5, 5))
    triang = mtri.Triangulation(pts[:, 0], pts[:, 1], tris)
    ax.triplot(triang, color='steelblue', lw=0.4, alpha=0.6)
    ax.plot(np.append(bx, bx[0]), np.append(by, by[0]), 'k-', lw=1.5)
    ax.set_aspect('equal')
    ax.set_title(title)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(filename, dpi=120, bbox_inches='tight')
    print(f'Saved {filename}')
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_domain(name, bx, by, grid_n=70, n_eigs=10):  # noqa: too-many-args
    print(f'\n=== {name} ===')
    print(f'  Meshing ...', end=' ', flush=True)
    pts, tris, is_bndry = mesh_domain(bx, by, grid_n=grid_n)
    n_int = int((~is_bndry).sum())
    print(f'{len(pts)} nodes, {len(tris)} triangles, {n_int} interior DOFs')

    print(f'  Assembling FEM matrices ...', end=' ', flush=True)
    print('done')

    print(f'  Solving eigenvalue problem ...', end=' ', flush=True)
    vals, vecs = solve_dirichlet_laplacian(pts, tris, is_bndry, n_eigs=n_eigs)
    print('done')
    print(f'  First {n_eigs} eigenvalues: {np.round(vals, 3)}')

    base = name.lower().replace(' ', '_')
    plot_domain(bx, by, pts, tris,
                f'{name} mesh',
                f'/Users/margaret/Documents/Research/DNO/Visuals/{base}_mesh.png')
    plot_eigenfunctions(pts, tris, vals, vecs,
                        f'{name}: first {n_eigs} Dirichlet eigenfunctions',
                        f'/Users/margaret/Documents/Research/DNO/Visuals/{base}_eigenfunctions.png',
                        n_eigs=n_eigs, bx=bx, by=by)
    plot_eigenfunctions_3d(pts, tris, vals, vecs,
                           f'{name}: first {n_eigs} Dirichlet eigenfunctions (3D)',
                           f'/Users/margaret/Documents/Research/DNO/Visuals/{base}_eigenfunctions_3d.png',
                           n_eigs=n_eigs)
    return vals


if __name__ == '__main__':
    bx_star, by_star = star_boundary(n=400)
    run_domain('Star', bx_star, by_star, grid_n=80)

    bx_frog, by_frog = frog_boundary(n=500)
    run_domain('Frog', bx_frog, by_frog, grid_n=80)

    print('\nAll done.')
