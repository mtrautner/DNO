"""
Helmholtz equation solver on a circular domain using FEniCSx.

Solves:
  -Δu - ω² a(x,y) u = 0  in D (unit disk),
  u = b  on ∂D (Dirichlet),

where:
  - b ~ U[0.25, 5],
  - a = sum of random Gaussians, normalized to abar in [0,1]:
    a(x,y) = Σ_i A_i exp(-((x_i-x)² + (y_i-y)²) / (2 σ_i²)),
    abar = (a - min(a)) / (max(a) - min(a)).

Output: coeffs (N, 128, 128), bcs (N,), sols (N, 128, 128) on a square grid
covering [-1,1]×[-1,1]; values outside the disk are set to 0.
"""

from __future__ import annotations

import argparse
import numpy as np
from mpi4py import MPI

# FEniCSx
from dolfinx import fem
from dolfinx.fem import Function, Constant, dirichletbc, locate_dofs_geometrical
from dolfinx.fem.petsc import LinearProblem
from petsc4py import PETSc
from ufl import TrialFunction, TestFunction, dx, inner, grad
import dolfinx.geometry
import pdb


def create_disk_mesh(radius=0.5, cell_size=0.03, comm=MPI.COMM_WORLD):
    """Create a 2D disk mesh using Gmsh. Returns (mesh, facet_tags)."""
    try:
        import gmsh as gmsh_lib
    except ImportError:
        raise ImportError("Creating a disk mesh requires gmsh: pip install gmsh")

    try:
        from dolfinx.io import gmsh as gmsh_io
    except ImportError:
        from dolfinx.io import gmshio as gmsh_io

    gmsh_lib.initialize()
    gmsh_lib.model.add("disk")
    # addDisk(cx, cy, cz, rx, ry) -> surface tag
    disk = gmsh_lib.model.occ.addDisk(0.0, 0.0, 0.0, radius, radius)
    gmsh_lib.model.occ.synchronize()
    gmsh_lib.model.addPhysicalGroup(2, [disk], 1)
    gmsh_lib.option.setNumber("Mesh.CharacteristicLengthMin", cell_size * 0.5)
    gmsh_lib.option.setNumber("Mesh.CharacteristicLengthMax", cell_size)
    gmsh_lib.model.mesh.generate(2)
    gmsh_lib.model.mesh.setOrder(1)

    try:
        result = gmsh_io.model_to_mesh(gmsh_lib.model, comm, 0, gdim=2)
    except TypeError:
        result = gmsh_io.model_to_mesh(gmsh_lib.model, comm, 0)
    gmsh_lib.finalize()
    if hasattr(result, "mesh"):
        mesh, facet_tags = result.mesh, result.facet_tags
    else:
        mesh, cell_tags, facet_tags = result[0], result[1], result[2]
    return mesh, facet_tags


def compute_mesh_lumped_weights(domain, V):
    """
    Compute lumped mass (integration) weights for P1 DOFs on the mesh.
    For each vertex, weight = (1/3) * sum of areas of all triangles containing that vertex.
    ∫_Ω f ≈ sum_i w_i f(x_i). Returns array of shape (n_local_dofs,) on this rank.
    """
    dof_coords = V.tabulate_dof_coordinates()
    n_local = dof_coords.shape[0]
    weights = np.zeros(n_local, dtype=np.float64)
    dofmap = V.dofmap
    dim = domain.topology.dim
    num_cells = domain.topology.index_map(dim).size_local
    for cell in range(num_cells):
        dofs = np.asarray(dofmap.cell_dofs(cell))
        # Restrict to valid local indices (cell_dofs may be global in some dolfinx versions)
        dofs_local = dofs[(dofs >= 0) & (dofs < n_local)]
        if len(dofs_local) < 3:
            continue  # need all 3 vertices to compute area; skip if indices invalid
        pts = dof_coords[dofs_local, :2]  # (3, 2) xy
        # Triangle area = 0.5 | (p1-p0) x (p2-p0) |
        area = 0.5 * abs(
            (pts[1, 0] - pts[0, 0]) * (pts[2, 1] - pts[0, 1])
            - (pts[2, 0] - pts[0, 0]) * (pts[1, 1] - pts[0, 1])
        )
        for d in dofs_local:
            weights[d] += area / 3.0
    return weights


def _sample_uniform_in_disk(n, r=0.5, rng=None):
    """Sample n points uniformly inside the disk of radius r (rejection sampling)."""
    rng = rng or np.random.default_rng()
    out = []
    while len(out) < n:
        x = rng.uniform(-r, r, size=(2 * n, 2))
        inside = np.sum(x ** 2, axis=1) <= r ** 2
        out.extend(x[inside].tolist())
    return np.array(out[:n])


def make_coefficient_a(domain, V, n_gaussians=8):
    """
    Build coefficient a = sum of Gaussians, then normalize to abar in [0,1].
    Returns (a_func, params) where a_func is a dolfinx Function and params
    are the Gaussian parameters.
    """
    rng = np.random.default_rng()
    # Centers uniformly in disk
    centers = _sample_uniform_in_disk(n_gaussians, r=0.5, rng=rng)
    A = rng.uniform(2, 10.0, size=n_gaussians)
    sigma = rng.uniform(0.05, 0.1, size=n_gaussians)

    def a_raw(x):
        # x shape (3, n_pts) in 3D or (2, n_pts); we use x[0], x[1]
        val = np.zeros((x.shape[1],), dtype=PETSc.ScalarType)
        for i in range(n_gaussians):
            xi, yi = centers[i, 0], centers[i, 1]
            s2 = sigma[i] ** 2
            val += A[i] * np.exp(-((xi - x[0]) ** 2 + (yi - x[1]) ** 2) / (2 * s2))
        return val

    a_func = Function(V)
    a_func.interpolate(a_raw)
    a_func.x.scatter_forward()

    # Normalize: abar = (a - min) / (max - min)
    arr = a_func.x.array.real.copy()
    a_min, a_max = arr.min(), arr.max()
    if a_max > a_min:
        arr = (arr - a_min) / (a_max - a_min)
    else:
        arr = np.ones_like(arr)
    a_func.x.array[:] = arr
    a_func.x.scatter_forward()

    params = {"centers": centers, "A": A, "sigma": sigma}
    return a_func, params


def solve_single(domain, facet_tags, omega=5*np.pi/2, b=1.0, n_gaussian_range=[2, 7], degree=1, radius=0.5):
    """
    Solve -Δu - ω² a u = 0 in D, u = b on ∂D.
    Returns (u_func, a_func, mesh_coords, u_on_mesh, a_on_mesh, mesh_weights) where:
      - u_func, a_func: dolfinx Functions
      - mesh_coords: (n_points, 2) coordinates of mesh (DOF) points
      - u_on_mesh, a_on_mesh: (n_points,) values of u and a at those points
      - mesh_weights: (n_points,) lumped mass weights; ∫ f ≈ np.dot(weights, f_at_points)
    """
    V = fem.functionspace(domain, ("CG", degree))
    n_gaussians = np.random.randint(n_gaussian_range[0], n_gaussian_range[1])
    a_func, _ = make_coefficient_a(domain, V, n_gaussians=n_gaussians)
    pdb.set_trace()                             #####   
    u, v = TrialFunction(V), TestFunction(V)
    omega2 = Constant(domain, PETSc.ScalarType(omega ** 2))
    a = inner(grad(u), grad(v)) * dx - omega2 * a_func * u * v * dx
    L = Constant(domain, PETSc.ScalarType(0.0)) * v * dx

    # Dirichlet: u = b on the whole boundary (circle); use same radius as mesh
    def boundary(x):
        r = np.sqrt(x[0] ** 2 + x[1] ** 2)
        return np.isclose(r, radius, atol=1e-7)

    bcdofs = locate_dofs_geometrical(V, boundary)
    bc = dirichletbc(PETSc.ScalarType(b), bcdofs, V)
    bcs = [bc]

    problem = LinearProblem(a, L, bcs=bcs, petsc_options={"ksp_type": "preonly", "pc_type": "lu"}, petsc_options_prefix="helm_solver")
    u_sol = problem.solve()

    # Mesh (DOF) coordinates, values of u and a, and lumped integration weights
    dof_coords = V.tabulate_dof_coordinates()
    mesh_coords = np.asarray(dof_coords[:, :2], dtype=np.float64)
    mesh_weights = compute_mesh_lumped_weights(domain, V)
    u_sol.x.scatter_forward()
    a_func.x.scatter_forward()
    u_on_mesh = np.asarray(u_sol.x.array.real.copy(), dtype=np.float64)
    a_on_mesh = np.asarray(a_func.x.array.real.copy(), dtype=np.float64)

    return u_sol, a_func, mesh_coords, u_on_mesh, a_on_mesh, mesh_weights


def sample_on_grid(domain, u_func, a_func, nx=128, ny=128, x_min=-0.5, x_max=0.5, y_min=-0.5, y_max=0.5, comm=MPI.COMM_WORLD):
    """
    Evaluate u and a on a regular (ny, nx) grid. Points outside the mesh get 0.
    Returns (u_grid, a_grid) with shape (ny, nx). With MPI, partial results are
    summed so that rank 0 (and others if desired) get the full grid.
    """
    x_lin = np.linspace(x_min, x_max, nx)
    y_lin = np.linspace(y_min, y_max, ny)
    X, Y = np.meshgrid(x_lin, y_lin)
    points_2d = np.column_stack([X.ravel(), Y.ravel()])
    # dolfinx expects (n_points, 3)
    points_3d = np.column_stack([points_2d, np.zeros(len(points_2d))]).astype(np.float64)
    points_3d = np.ascontiguousarray(points_3d)

    try:
        bb_tree = dolfinx.geometry.bb_tree(domain, domain.topology.dim)
    except (AttributeError, TypeError):
        bb_tree = dolfinx.geometry.BoundingBoxTree(domain, domain.topology.dim)

    try:
        if hasattr(dolfinx.geometry, "compute_collisions_points"):
            cell_candidates = dolfinx.geometry.compute_collisions_points(bb_tree, points_3d)
        else:
            cell_candidates = dolfinx.geometry.compute_collisions(bb_tree, points_3d)
    except Exception:
        cell_candidates = dolfinx.geometry.compute_collisions_points(bb_tree, points_3d)

    colliding_cells = dolfinx.geometry.compute_colliding_cells(domain, cell_candidates, points_3d)

    u_vals = np.zeros(len(points_2d), dtype=np.float64)
    a_vals = np.zeros(len(points_2d), dtype=np.float64)

    points_on_proc = []
    cells_on_proc = []
    indices_on_proc = []
    for idx in range(len(points_3d)):
        cells = colliding_cells.links(idx)
        if len(cells) > 0:
            points_on_proc.append(points_3d[idx])
            cells_on_proc.append(int(cells[0]))
            indices_on_proc.append(idx)

    if points_on_proc:
        points_on_proc = np.array(points_on_proc, dtype=np.float64)
        cells_on_proc = np.array(cells_on_proc, dtype=np.int32)
        u_eval = u_func.eval(points_on_proc, cells_on_proc)
        a_eval = a_func.eval(points_on_proc, cells_on_proc)
        if u_eval.ndim > 1:
            u_eval = u_eval.squeeze()
        if a_eval.ndim > 1:
            a_eval = a_eval.squeeze()
        u_vals[indices_on_proc] = np.asarray(u_eval, dtype=np.float64).real
        a_vals[indices_on_proc] = np.asarray(a_eval, dtype=np.float64).real

    u_grid = u_vals.reshape(ny, nx)
    a_grid = a_vals.reshape(ny, nx)
    # With distributed mesh, only one rank owns each cell; sum partial grids to get full grid
    comm.Allreduce(MPI.IN_PLACE, u_grid, op=MPI.SUM)
    comm.Allreduce(MPI.IN_PLACE, a_grid, op=MPI.SUM)
    return u_grid, a_grid


def generate_dataset(
    n_samples,
    output_path="helmholtz_circle.npz",
    omega=5*np.pi/2,
    n_gaussian_range=[2,7],
    cell_size=0.03,
    grid_size=128,
    comm=MPI.COMM_WORLD,
):
    """Generate n_samples (coeff, bc, sol) and save to output_path.
    Uses a single mesh for all samples. Saves mesh_coords (n_points, 2), mesh_weights (n_points,)
    for integration (∫ f ≈ np.dot(mesh_weights, f_at_points)), and mesh_u, mesh_a as lists
    (one array per sample) with values at those mesh points.
    """
    rng = np.random.default_rng()
    coeffs_list = []
    bcs_list = []
    sols_list = []
    mesh_coords_saved = None  # saved once, same for all samples
    mesh_weights_saved = None
    mesh_u_list = []
    mesh_a_list = []

    # Create one mesh and reuse for all samples
    domain, facet_tags = create_disk_mesh(radius=0.5, cell_size=cell_size, comm=comm)

    for i in range(n_samples):
        resonant = True
        while resonant:
            b = float(rng.uniform(0.25, 5.0))
            u_func, a_func, mesh_coords, u_on_mesh, a_on_mesh, mesh_weights = solve_single(
                domain, facet_tags, omega=omega, b=b, n_gaussian_range=n_gaussian_range, radius=0.5
            )
            u_grid, a_grid = sample_on_grid(
                domain, u_func, a_func, nx=grid_size, ny=grid_size, comm=comm
            )
            u_max = np.abs(u_grid).max()
            amplification = u_max/b
            if amplification > 10:
                resonant = True
                print(f"Resonant: b={b:.3f}, amplification={amplification:.3f}")
            else:
                resonant = False

        coeffs_list.append(a_grid)
        bcs_list.append(b)
        sols_list.append(u_grid)
        # Gather mesh data to rank 0 for saving (with MPI, each rank has a subset)
        all_mesh = comm.gather((mesh_coords, u_on_mesh, a_on_mesh, mesh_weights), root=0)
        if comm.rank == 0:
            mesh_coords_full = np.vstack([x[0] for x in all_mesh])
            mesh_u_full = np.concatenate([x[1] for x in all_mesh])
            mesh_a_full = np.concatenate([x[2] for x in all_mesh])
            mesh_weights_full = np.concatenate([x[3] for x in all_mesh])
            if mesh_coords_saved is None:
                mesh_coords_saved = mesh_coords_full
                mesh_weights_saved = mesh_weights_full
            mesh_u_list.append(mesh_u_full)
            mesh_a_list.append(mesh_a_full)
            print(f"  Sample {i + 1}/{n_samples} done (b={b:.3f})")

    coeffs = np.array(coeffs_list, dtype=np.float64)
    bcs = np.array(bcs_list, dtype=np.float64)
    sols = np.array(sols_list, dtype=np.float64)

    if comm.rank == 0:
        # Save mesh_coords as list of same array (one per sample) for backward compatibility with loaders
        mesh_coords_list = [mesh_coords_saved] * n_samples
        np.savez(
            output_path,
            coeffs=coeffs,
            bcs=bcs,
            sols=sols,
            mesh_coords=mesh_coords_list,
            mesh_weights=mesh_weights_saved,
            mesh_u=mesh_u_list,
            mesh_a=mesh_a_list,
        )
        print(f"Saved {n_samples} samples to {output_path}")
        print(f"  coeffs: {coeffs.shape}, bcs: {bcs.shape}, sols: {sols.shape}")
        print(f"  mesh_coords/mesh_u/mesh_a: {len(mesh_coords_list)} entries; mesh_weights: {mesh_weights_saved.shape}")

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Generate Helmholtz (circle) data")
    parser.add_argument("-n", "--n-samples", type=int, default=10, help="Number of samples")
    parser.add_argument("-o", "--output", type=str, default="helmholtz_circle.npz", help="Output .npz path")
    parser.add_argument("--omega", type=float, default=5*np.pi/2, help="Frequency ω")
    parser.add_argument("--n-gaussian_range", type=int, default=[2,7], help="Number of Gaussians in a(x,y)")
    parser.add_argument("--cell-size", type=float, default=0.03, help="Mesh cell size (disk)")
    parser.add_argument("--grid-size", type=int, default=128, help="Output grid size (nx=ny)")
    args = parser.parse_args()

    generate_dataset(
        n_samples=args.n_samples,
        output_path=args.output,
        omega=args.omega,
        n_gaussian_range=args.n_gaussian_range,
        cell_size=args.cell_size,
        grid_size=args.grid_size,
    )


if __name__ == "__main__":
    main()
