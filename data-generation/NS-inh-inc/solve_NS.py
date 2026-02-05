"""
Kolmogorov Flow Solver using FEniCSx

Solves the incompressible Navier-Stokes equations for Kolmogorov flow
using the finite element method with FEniCSx.

The problem setup:
- Square domain [0,2π] x [0,2π] with periodic boundary conditions in x-direction
  and no-slip (Dirichlet) boundary conditions on top and bottom walls
- Forcing function f = (sin(ky), 0) where k is the wavenumber (typically k=1)
- Incompressible flow: ∇·u = 0
- Momentum equation: ∂u/∂t + (u·∇)u - ν∇²u + ∇p = f
"""

import numpy as np
from tqdm import tqdm
import os
from scipy.ndimage import gaussian_filter
from mpi4py import MPI


from dolfinx import mesh, fem, io
from dolfinx.fem import Function, Constant
from dolfinx.fem import dirichletbc, locate_dofs_topological, locate_dofs_geometrical, extract_function_spaces
from dolfinx.fem.petsc import LinearProblem, assemble_matrix, assemble_vector, create_vector, set_bc, apply_lifting
from dolfinx.fem import form
from petsc4py import PETSc
from ufl import (
    FacetNormal,
    Identity,
    TestFunction,
    TrialFunction,
    div,
    dot,
    ds,
    dx,
    inner,
    lhs,
    nabla_grad,
    rhs,
    sym,
)
import dolfinx.geometry
import time as time_module


def create_kolmogorov_mesh(nx: int = 64, ny: int = 64, Lx: float = 2.0*np.pi, Ly: float = 2.0*np.pi, comm=MPI.COMM_WORLD):
    """Create a rectangular mesh for Kolmogorov flow with periodic boundaries in x-direction."""
    # Create mesh on [0, Lx] x [0, Ly]
    domain = mesh.create_rectangle(comm, [[0.0, 0.0], [Lx, Ly]], [nx, ny], cell_type=mesh.CellType.triangle)
    return domain


def setup_periodic_function_spaces(domain, degree=2, Lx=2.0*np.pi, Ly=2.0*np.pi):
    """
    Set up Taylor-Hood function spaces (P2-P1) with periodic boundaries in x-direction.
    
    Parameters:
    -----------
    domain : dolfinx.mesh.Mesh
        The mesh
    degree : int
        Polynomial degree for velocity (pressure is degree-1)
    Lx : float
        Domain length in x-direction
    Ly : float
        Domain length in y-direction
        
    Returns:
    --------
    V : FunctionSpace
        Velocity function space (vector)
    Q : FunctionSpace
        Pressure function space (scalar)
    periodic_constraints_V : list
        List of (left_dof, right_dof) pairs for velocity space
    periodic_constraints_Q : list
        List of (left_dof, right_dof) pairs for pressure space
    """
    # Create vector function space for velocity: (CG, degree) with shape (2,) for 2D
    V = fem.functionspace(domain, ("CG", degree, (domain.geometry.dim,)))
    # Create scalar function space for pressure: (CG, degree-1)
    Q = fem.functionspace(domain, ("CG", degree - 1))
    
    # Create periodic boundary conditions in x-direction
    # Left boundary (x = 0) should match right boundary (x = Lx)
    # BUT exclude top/bottom boundaries where we have Dirichlet BCs
    def left_boundary(x):
        return np.isclose(x[0], 0.0) & ~np.isclose(x[1], 0.0) & ~np.isclose(x[1], Ly)
    
    def right_boundary(x):
        return np.isclose(x[0], Lx) & ~np.isclose(x[1], 0.0) & ~np.isclose(x[1], Ly)
    
    # Find DOFs on left and right boundaries for velocity (excluding top/bottom)
    left_dofs = locate_dofs_geometrical(V, left_boundary)
    right_dofs = locate_dofs_geometrical(V, right_boundary)
    
    # Get coordinates of DOFs
    all_coords_V = V.tabulate_dof_coordinates()
    
    # Match DOFs: for each DOF on left boundary, find corresponding DOF on right boundary
    # with same y-coordinate. For vector spaces, match by coordinate.
    periodic_constraints_V = []
    
    # Create a dictionary to map y-coordinates to right DOFs for faster lookup
    right_dofs_by_y = {}
    for right_dof in right_dofs:
        right_coord = all_coords_V[right_dof]
        y_key = round(right_coord[1], 10)  # Round to avoid floating point issues
        if y_key not in right_dofs_by_y:
            right_dofs_by_y[y_key] = []
        right_dofs_by_y[y_key].append(right_dof)
    
    for left_dof in left_dofs:
        left_coord = all_coords_V[left_dof]
        y_key = round(left_coord[1], 10)
        
        if y_key in right_dofs_by_y:
            # For vector spaces, we need to match the component
            # Try to match by finding the DOF with closest index (assuming similar ordering)
            # or match the first available
            if len(right_dofs_by_y[y_key]) > 0:
                # Simple approach: take the first match
                # In practice, for well-structured meshes, DOFs should align
                periodic_constraints_V.append((left_dof, right_dofs_by_y[y_key][0]))
    
    # Do the same for pressure space (scalar, so simpler)
    Q_left_dofs = locate_dofs_geometrical(Q, left_boundary)
    Q_right_dofs = locate_dofs_geometrical(Q, right_boundary)
    
    all_coords_Q = Q.tabulate_dof_coordinates()
    
    Q_right_dofs_by_y = {}
    for right_dof in Q_right_dofs:
        right_coord = all_coords_Q[right_dof]
        y_key = round(right_coord[1], 10)
        if y_key not in Q_right_dofs_by_y:
            Q_right_dofs_by_y[y_key] = []
        Q_right_dofs_by_y[y_key].append(right_dof)
    
    periodic_constraints_Q = []
    for left_dof in Q_left_dofs:
        left_coord = all_coords_Q[left_dof]
        y_key = round(left_coord[1], 10)
        if y_key in Q_right_dofs_by_y and len(Q_right_dofs_by_y[y_key]) > 0:
            periodic_constraints_Q.append((left_dof, Q_right_dofs_by_y[y_key][0]))
    
    return V, Q, periodic_constraints_V, periodic_constraints_Q


def boundary_conditions_kolmogorov(domain, V, Lx: float = 2.0*np.pi, Ly: float = 2.0*np.pi):
    """
    Define boundary conditions for Kolmogorov flow:
    - Periodic in x-direction (left and right boundaries)
    - No-slip (u = 0) on top and bottom boundaries
    
    Parameters:
    -----------
    domain : dolfinx.mesh.Mesh
        The mesh
    V : FunctionSpace
        Velocity function space (vector)
    Lx : float
        Domain length in x-direction
    Ly : float
        Domain length in y-direction
        
    Returns:
    --------
    bcs : list
        List of Dirichlet boundary conditions (only top and bottom)
    """
    # Top and bottom boundaries: u = (0, 0) (no-slip)
    def top_boundary(x):
        return np.isclose(x[1], Ly)
    
    def bottom_boundary(x):
        return np.isclose(x[1], 0.0)
    
    top_dofs = locate_dofs_geometrical(V, top_boundary)
    bottom_dofs = locate_dofs_geometrical(V, bottom_boundary)
    
    bc_top = dirichletbc(np.array([0.0, 0.0], dtype=PETSc.ScalarType), top_dofs, V)
    bc_bottom = dirichletbc(np.array([0.0, 0.0], dtype=PETSc.ScalarType), bottom_dofs, V)
    
    return [bc_top, bc_bottom]


def generate_isotropic_gaussian_random_field(nx, ny, length_scale=0.1, magnitude=1.0, seed=None):
    """
    Generate an isotropic Gaussian random field in 2D using Fourier method.
    
    This generates a smooth, isotropic random field with correlation length given by
    length_scale. The field is generated in Fourier space with a power spectrum
    that decays exponentially with wavenumber.
    
    Parameters:
    -----------
    nx, ny : int
        Grid resolution
    length_scale : float
        Correlation length scale (controls smoothness, larger = smoother)
    magnitude : float
        Magnitude/scaling of the field
    seed : int, optional
        Random seed for reproducibility
        
    Returns:
    --------
    field_x, field_y : arrays
        Two components of the vector field, each of shape (ny, nx)
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Create wavenumber grids (normalized by domain size)
    # Domain is [0,1] x [0,1], so wavenumbers are in units of 2π
    kx = np.fft.fftfreq(nx, 1.0/nx) * 2 * np.pi
    ky = np.fft.fftfreq(ny, 1.0/ny) * 2 * np.pi
    KX, KY = np.meshgrid(kx, ky)
    
    # Wavenumber magnitude
    K = np.sqrt(KX**2 + KY**2)
    
    # Power spectrum: exponential decay with length_scale
    # P(k) ~ exp(-k^2 * length_scale^2 / 2)
    # This gives a Gaussian correlation function in physical space
    power_spectrum = np.exp(-K**2 * length_scale**2 / 2.0)
    power_spectrum[0, 0] = 0.0  # Zero mean (DC component = 0)
    
    # Generate random complex coefficients for each component
    # Real and imaginary parts are independent Gaussian
    # Use different seeds for x and y components to ensure independence
    if seed is not None:
        rng_x = np.random.RandomState(seed)
        rng_y = np.random.RandomState(seed + 1000)
    else:
        rng_x = np.random
        rng_y = np.random
    
    coeffs_x_real = rng_x.randn(ny, nx)
    coeffs_x_imag = rng_x.randn(ny, nx)
    coeffs_y_real = rng_y.randn(ny, nx)
    coeffs_y_imag = rng_y.randn(ny, nx)
    
    # Apply power spectrum
    coeffs_x = (coeffs_x_real + 1j * coeffs_x_imag) * np.sqrt(power_spectrum)
    coeffs_y = (coeffs_y_real + 1j * coeffs_y_imag) * np.sqrt(power_spectrum)
    
    # Ensure Hermitian symmetry for real-valued output
    # For real fields: F(-k) = F*(k)
    # Shift to center, apply symmetry, then shift back
    coeffs_x = np.fft.fftshift(coeffs_x)
    coeffs_y = np.fft.fftshift(coeffs_y)
    
    # Apply Hermitian symmetry
    center_i, center_j = ny // 2, nx // 2
    for i in range(ny):
        for j in range(nx):
            # Skip DC component
            if i == center_i and j == center_j:
                continue
            # Find symmetric point
            i_sym = (2 * center_i - i) % ny
            j_sym = (2 * center_j - j) % nx
            # Set to complex conjugate
            if (i_sym, j_sym) != (i, j):
                coeffs_x[i_sym, j_sym] = np.conj(coeffs_x[i, j])
                coeffs_y[i_sym, j_sym] = np.conj(coeffs_y[i, j])
    
    # Ensure DC component is real
    coeffs_x[center_i, center_j] = np.real(coeffs_x[center_i, center_j])
    coeffs_y[center_i, center_j] = np.real(coeffs_y[center_i, center_j])
    
    coeffs_x = np.fft.ifftshift(coeffs_x)
    coeffs_y = np.fft.ifftshift(coeffs_y)
    
    # Transform to physical space
    field_x = np.real(np.fft.ifft2(coeffs_x)) * magnitude
    field_y = np.real(np.fft.ifft2(coeffs_y)) * magnitude
    
    return field_x, field_y


def interpolate_field_to_function(field_x, field_y, func, domain, V, Lx=2.0*np.pi, Ly=2.0*np.pi):
    """
    Interpolate a 2D field (given on a regular grid) to a FEniCSx function.
    
    Parameters:
    -----------
    field_x, field_y : arrays
        Field components of shape (ny, nx)
    func : Function
        FEniCSx function to interpolate into
    domain : dolfinx.mesh.Mesh
        The mesh
    V : FunctionSpace
        Velocity function space
    Lx : float
        Domain length in x-direction
    Ly : float
        Domain length in y-direction
    """
    dof_coords = V.tabulate_dof_coordinates()
    u_values = np.zeros((dof_coords.shape[0], 2))
    
    ny, nx = field_x.shape
    
    for i in range(dof_coords.shape[0]):
        coord = dof_coords[i]
        # Map from [0, Lx] x [0, Ly] to grid indices
        # Handle periodic boundary in x: wrap x coordinate
        x_norm = (coord[0] % Lx) / Lx
        y_norm = coord[1] / Ly
        x_idx = int(np.clip(x_norm * (nx - 1), 0, nx - 1))
        y_idx = int(np.clip(y_norm * (ny - 1), 0, ny - 1))
        u_values[i, 0] = field_x[y_idx, x_idx]
        u_values[i, 1] = field_y[y_idx, x_idx]
    
    func.x.array[:] = u_values.flatten()


def apply_periodic_constraints(func, periodic_constraints):
    """
    Apply periodic constraints to a function by copying values from right boundary to left boundary.
    Only applies to DOFs that are not on top/bottom boundaries (to avoid conflicts).
    
    Parameters:
    -----------
    func : Function
        The function to apply constraints to
    periodic_constraints : list
        List of (left_dof, right_dof) pairs
    """
    if len(periodic_constraints) == 0:
        return
    
    func.x.scatter_forward()
    # Get all DOF values
    values = func.x.array.copy()
    
    # Check for NaN or Inf before applying constraints
    if np.any(~np.isfinite(values)):
        print(f"Warning: Non-finite values detected before applying periodic constraints!")
        print(f"  Min: {np.nanmin(values)}, Max: {np.nanmax(values)}")
        return
    
    # Apply constraints: copy from right to left
    for left_dof, right_dof in periodic_constraints:
        # Only apply if both DOFs are valid (within array bounds)
        if (0 <= left_dof < len(values)) and (0 <= right_dof < len(values)):
            # Copy value from right DOF to left DOF
            values[left_dof] = values[right_dof]
    
    # Check for NaN or Inf after applying constraints
    if np.any(~np.isfinite(values)):
        print(f"Warning: Non-finite values detected after applying periodic constraints!")
        return
    
    # Update function
    func.x.array[:] = values
    func.x.scatter_forward()


def generate_kolmogorov_forcing(domain, V, k=1, magnitude=1.0, Lx=2.0*np.pi):
    """
    Generate Kolmogorov forcing: f = (magnitude * sin(k*y), 0)
    
    Parameters:
    -----------
    domain : dolfinx.mesh.Mesh
        The mesh
    V : FunctionSpace
        Velocity function space
    k : int
        Wavenumber (typically 1)
    magnitude : float
        Magnitude of forcing
    Lx : float
        Domain length in x-direction (for normalization)
        
    Returns:
    --------
    f : Function
        Forcing function
    """
    f = Function(V)
    
    def kolmogorov_force(x):
        # f = (magnitude * sin(k*y), 0)
        # Note: y is x[1] in 2D
        values = np.zeros((2, x.shape[1]), dtype=PETSc.ScalarType)
        values[0] = magnitude * np.sin(k * x[1])  # x-component: sin(ky)
        values[1] = 0.0  # y-component: 0
        return values
    
    f.interpolate(kolmogorov_force)
    return f


def solve_ns_inhomogeneous(nx=128, ny=128, Re=100, dt=0.001, T=0.5, 
                           initial_condition="zero", initial_u=None, initial_v=None,
                           save_every=10, comm=MPI.COMM_WORLD, degree=2,
                           force_length_scale=0.1, force_magnitude=1.0, force_seed=None,
                           init_length_scale=0.1, init_magnitude=0.1, init_seed=None,
                           kolmogorov_k=1, Lx=2.0*np.pi, Ly=2.0*np.pi):
    """
    Solve Kolmogorov flow: incompressible Navier-Stokes with periodic x-boundaries
    and no-slip top/bottom boundaries, with sinusoidal forcing.
    
    Parameters:
    -----------
    nx, ny : int
        Grid resolution
    Re : float
        Reynolds number
    dt : float
        Time step
    T : float
        Total simulation time
    initial_condition : str
        Type of initial condition ("zero", "vortex", or "grf")
    initial_u, initial_v : arrays, optional
        Initial velocity components
    save_every : int
        Save solution every N time steps
    comm : MPI communicator
    degree : int
        Polynomial degree for velocity
    force_length_scale : float
        Correlation length scale for forcing field
    force_magnitude : float
        Magnitude of forcing field
    force_seed : int, optional
        Random seed for forcing field generation
    init_length_scale : float
        Correlation length scale for GRF initial condition (if initial_condition="grf")
    init_magnitude : float
        Magnitude of GRF initial condition (if initial_condition="grf")
    init_seed : int, optional
        Random seed for GRF initial condition generation (if initial_condition="grf")
        
    Returns:
    --------
    t_list : array
        Time points
    u_history : array
        u-velocity history
    v_history : array
        v-velocity history
    p_history : array
        Pressure history
    f_history : array
        Forcing field history
    """
    # Create mesh and function spaces with periodic boundaries in x-direction
    domain = create_kolmogorov_mesh(nx, ny, Lx=Lx, Ly=Ly, comm=comm)
    V, Q, periodic_constraints_V, periodic_constraints_Q = setup_periodic_function_spaces(domain, degree, Lx=Lx, Ly=Ly)
    
    # Physical parameters
    nu = 1.0 / Re
    rho = 1.0
    mu = Constant(domain, nu * rho)
    dt_const = Constant(domain, dt)
    
    # Trial and test functions
    u_tent = TrialFunction(V)  # Tentative velocity (step 1)
    v = TestFunction(V)
    p_new = TrialFunction(Q)  # New pressure (step 2)
    q = TestFunction(Q)
    u_corr = TrialFunction(V)  # Corrected velocity (step 3)
    
    # Boundary conditions (periodic in x, no-slip on top/bottom)
    bcs = boundary_conditions_kolmogorov(domain, V, Lx=Lx, Ly=Ly)
    
    # Functions for current and previous time steps
    u_n = Function(V)  # Velocity at time n
    p_n = Function(Q)  # Pressure at time n
    u_tent_func = Function(V)  # Tentative velocity (solution of step 1)
    p_new_func = Function(Q)  # New pressure (solution of step 2)
    u_ = Function(V)  # Final velocity (solution of step 3)
    
    # Generate Kolmogorov forcing: f = (magnitude * sin(k*y), 0)
    f = generate_kolmogorov_forcing(domain, V, k=kolmogorov_k, magnitude=force_magnitude, Lx=Lx)
    # Apply periodic constraints to forcing
    apply_periodic_constraints(f, periodic_constraints_V)
    
    # Set initial conditions
    if initial_u is not None and initial_v is not None:
        interpolate_field_to_function(initial_u, initial_v, u_n, domain, V, Lx=Lx, Ly=Ly)
    elif initial_condition == "vortex":
        def vortex_velocity(x):
            u_val = 2 * np.sin(np.pi * x[0])**2 * np.sin(np.pi * x[1]) * np.cos(np.pi * x[1])
            v_val = -2 * np.sin(np.pi * x[1])**2 * np.sin(np.pi * x[0]) * np.cos(np.pi * x[0])
            return np.stack([u_val, v_val])
        u_n.interpolate(vortex_velocity)
    elif initial_condition == "grf":
        # Generate GRF initial condition
        u_init_x, u_init_y = generate_isotropic_gaussian_random_field(
            nx, ny, length_scale=init_length_scale,
            magnitude=init_magnitude, seed=init_seed
        )
        # Ensure boundary conditions: zero velocity on top/bottom (periodic in x)
        u_init_x[0, :] = 0.0   # bottom
        u_init_x[-1, :] = 0.0  # top
        u_init_y[0, :] = 0.0   # bottom
        u_init_y[-1, :] = 0.0  # top
        # Note: x-direction is periodic, so we don't set left/right boundaries
        interpolate_field_to_function(u_init_x, u_init_y, u_n, domain, V, Lx=Lx, Ly=Ly)
    else:
        # Zero initial condition
        u_n.x.array[:] = 0.0
    
    # Enforce boundary conditions on initial condition
    set_bc(u_n.x.petsc_vec, bcs)
    u_n.x.scatter_forward()
    # Apply periodic constraints to initial condition
    apply_periodic_constraints(u_n, periodic_constraints_V)
    
    p_n.x.array[:] = 0.0
    # Apply periodic constraints to initial pressure
    apply_periodic_constraints(p_n, periodic_constraints_Q)
    
    # ========== DEFINE FORMS (Chorin Projection Method with Forcing) ==========
    
    # Step 1: Tentative velocity (without pressure, but with forcing)
    # (u_tent - u_n)/dt + (u_n · ∇)u_tent - ν∇²u_tent = f
    a1 = (rho * inner(u_tent, v) / dt_const * dx
          + rho * inner(dot(u_n, nabla_grad(u_tent)), v) * dx
          + inner(mu * nabla_grad(u_tent), nabla_grad(v)) * dx)
    L1 = rho * inner(u_n, v) / dt_const * dx + inner(f, v) * dx
    
    # Step 2: Pressure Poisson equation
    # ∇²p_new = (ρ/dt)∇·u_tent
    a2 = inner(nabla_grad(p_new), nabla_grad(q)) * dx
    # L2 will be assembled in the loop since it depends on u_tent_func
    
    # Step 3: Velocity correction
    # u = u_tent - (dt/ρ)∇(p_new - p_n)
    a3 = rho * inner(u_corr, v) * dx
    # L3 will be assembled in the loop since it depends on u_tent_func and p_new_func
    
    # Assemble constant matrices
    A1 = assemble_matrix(form(a1), bcs=bcs)
    A1.assemble()
    A2 = assemble_matrix(form(a2), bcs=[])
    A2.assemble()
    A3 = assemble_matrix(form(a3), bcs=bcs)
    A3.assemble()
    
    # Create vectors
    b1 = create_vector(V)
    b2 = create_vector(Q)
    b3 = create_vector(V)

    # Setup solvers
    solver1 = PETSc.KSP().create(domain.comm)
    solver1.setOperators(A1)
    solver1.setType(PETSc.KSP.Type.PREONLY)
    pc1 = solver1.getPC()
    pc1.setType(PETSc.PC.Type.LU)

    solver2 = PETSc.KSP().create(domain.comm)
    solver2.setOperators(A2)
    solver2.setType(PETSc.KSP.Type.PREONLY)
    pc2 = solver2.getPC()
    pc2.setType(PETSc.PC.Type.LU)

    solver3 = PETSc.KSP().create(domain.comm)
    solver3.setOperators(A3)
    solver3.setType(PETSc.KSP.Type.PREONLY)
    pc3 = solver3.getPC()
    pc3.setType(PETSc.PC.Type.LU)
    
    # Setup output points (matching domain size)
    x_out = np.linspace(0, Lx, nx)
    y_out = np.linspace(0, Ly, ny)
    X_out, Y_out = np.meshgrid(x_out, y_out)
    points_2d = np.column_stack([X_out.flatten(), Y_out.flatten()])
    points_out = np.column_stack([points_2d, np.zeros(len(points_2d))]).astype(np.float64)
    points_out = np.ascontiguousarray(points_out)
    
    # Build bounding box tree
    try:
        bb_tree = dolfinx.geometry.bb_tree(domain, domain.topology.dim)
    except (AttributeError, TypeError):
        bb_tree = dolfinx.geometry.BoundingBoxTree(domain, domain.topology.dim)
    
    # Find cells
    try:
        if hasattr(dolfinx.geometry, 'compute_collisions_points'):
            cell_candidates = dolfinx.geometry.compute_collisions_points(bb_tree, points_out)
        else:
            cell_candidates = dolfinx.geometry.compute_collisions(bb_tree, points_out)
    except (AttributeError, TypeError) as e:
        raise RuntimeError(f"Could not find cells: {e}")
    
    colliding_cells = dolfinx.geometry.compute_colliding_cells(domain, cell_candidates, points_out)
    
    points_on_proc = []
    cells_on_proc = []
    point_indices = []
    
    for idx in range(len(points_out)):
        cells = colliding_cells.links(idx)
        if len(cells) > 0:
            points_on_proc.append(points_out[idx])
            cells_on_proc.append(int(cells[0]))
            point_indices.append(idx)
    
    # Convert to numpy arrays
    points_on_proc = np.array(points_on_proc) if points_on_proc else np.empty((0, 3))
    if len(points_on_proc) > 0:
        points_on_proc = np.ascontiguousarray(points_on_proc.astype(np.float64))
    cells_on_proc = np.array(cells_on_proc, dtype=np.int32) if cells_on_proc else np.empty(0, dtype=np.int32)
    point_indices = np.array(point_indices, dtype=np.int32) if point_indices else np.empty(0, dtype=np.int32)
    
    # Storage
    nt = int(T / dt)
    t_list = []
    u_history = []
    v_history = []
    p_history = []
    f_history = []
    
    print(f"Solving inhomogeneous, incompressible Navier-Stokes...")
    print(f"  Grid: {nx} x {ny} elements")
    print(f"  Reynolds number: {Re}")
    print(f"  Time step: {dt}")
    print(f"  Total steps: {nt}")
    print(f"  Forcing length scale: {force_length_scale}")
    print(f"  Forcing magnitude: {force_magnitude}")
    
    # ========== TIME LOOP ==========
    t_start = time_module.time()
    
    for i in tqdm(range(nt)):
        # Step 1: Solve for tentative velocity u_tent (without pressure, with forcing)
        # Reassemble A1 since it depends on u_n which changes each step
        A1.zeroEntries()
        assemble_matrix(A1, form(a1), bcs=bcs)
        A1.assemble()
        solver1.setOperators(A1)
        
        # Assemble RHS
        with b1.localForm() as b1_loc:
            b1_loc.set(0.0)
        assemble_vector(b1, form(L1))
        b1.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        # Apply lifting and set BCs on RHS
        apply_lifting(b1, [form(a1)], [bcs])
        b1.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        set_bc(b1, bcs)
        solver1.solve(b1, u_tent_func.x.petsc_vec)
        u_tent_func.x.scatter_forward()
        # Explicitly enforce BCs on solution vector
        set_bc(u_tent_func.x.petsc_vec, bcs)
        u_tent_func.x.scatter_forward()
        # Apply periodic constraints (after BCs to ensure consistency)
        apply_periodic_constraints(u_tent_func, periodic_constraints_V)
        
        # Step 2: Solve for new pressure p_new
        # ∇²p_new = (ρ/dt)∇·u_tent
        L2 = -(rho / dt_const) * div(u_tent_func) * q * dx
        with b2.localForm() as b2_loc:
            b2_loc.set(0.0)
        assemble_vector(b2, form(L2))
        b2.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        solver2.solve(b2, p_new_func.x.petsc_vec)
        p_new_func.x.scatter_forward()
        # Apply periodic constraints for pressure
        apply_periodic_constraints(p_new_func, periodic_constraints_Q)
        
        # Step 3: Correct velocity
        # u = u_tent - (dt/ρ)∇(p_new - p_n)
        L3 = (rho * inner(u_tent_func, v) * dx
              - dt_const * inner(nabla_grad(p_new_func - p_n), v) * dx)
        with b3.localForm() as b3_loc:
            b3_loc.set(0.0)
        assemble_vector(b3, form(L3))
        b3.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        # Apply lifting and set BCs on RHS
        apply_lifting(b3, [form(a3)], [bcs])
        b3.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        set_bc(b3, bcs)
        solver3.solve(b3, u_.x.petsc_vec)
        u_.x.scatter_forward()
        # Explicitly enforce BCs on solution vector
        set_bc(u_.x.petsc_vec, bcs)
        u_.x.scatter_forward()
        # Apply periodic constraints
        apply_periodic_constraints(u_, periodic_constraints_V)
        
        # Check for NaN/Inf before updating
        if np.any(~np.isfinite(u_.x.array)) or np.any(~np.isfinite(p_new_func.x.array)):
            print(f"Warning: Non-finite values detected at step {i}, stopping simulation!")
            break
        
        # Update for next time step
        u_n.x.array[:] = u_.x.array
        p_n.x.array[:] = p_new_func.x.array
        # Periodic constraints already applied to u_ and p_new_func, so u_n and p_n inherit them
        
        # Save solution
        if i % save_every == 0:
            t_list.append(i * dt)
            
            u_vals = np.zeros((len(points_out), 2))
            p_vals = np.zeros(len(points_out))
            f_vals = np.zeros((len(points_out), 2))
            
            if len(points_on_proc) > 0:
                u_eval = u_.eval(points_on_proc, cells_on_proc)
                p_eval = p_new_func.eval(points_on_proc, cells_on_proc)
                f_eval = f.eval(points_on_proc, cells_on_proc)
                
                if u_eval.ndim == 1:
                    u_eval = u_eval.reshape(-1, 2)
                if f_eval.ndim == 1:
                    f_eval = f_eval.reshape(-1, 2)
                if p_eval.ndim > 1:
                    p_eval = p_eval.squeeze()
                if p_eval.ndim == 0:
                    p_eval = np.atleast_1d(p_eval)
                
                u_vals[point_indices] = u_eval
                p_vals[point_indices] = p_eval
                f_vals[point_indices] = f_eval
            
            u_vals = u_vals.reshape(ny, nx, 2)
            f_vals = f_vals.reshape(ny, nx, 2)
            u_history.append(u_vals[:, :, 0])
            v_history.append(u_vals[:, :, 1])
            p_history.append(p_vals.reshape(ny, nx))
            f_history.append(f_vals)
    
    total_time = time_module.time() - t_start
    print(f"\nTotal time: {total_time:.1f}s ({total_time/nt:.4f}s per step)")
    print(f"Throughput: {nt/total_time:.1f} steps/sec")
    
    return (np.array(t_list), np.array(u_history), np.array(v_history), 
            np.array(p_history), np.array(f_history))


def generate_ns_data(n_samples=4, nx=128, ny=128, Re_list=None, 
                     dt=0.001, T=0.5, save_every=10, output_file='ns_incom_inhom_2d.npz',
                     initial_condition="zero", seed=None, degree=2,
                     force_length_scale=0.1, force_magnitude=1.0,
                     init_length_scale=0.1, init_magnitude=0.1,
                     kolmogorov_k=1, Lx=2.0*np.pi, Ly=2.0*np.pi):
    """
    Generate inhomogeneous, incompressible Navier-Stokes data with random forcing.
    
    Parameters:
    -----------
    n_samples : int
        Number of different simulations to run
    nx, ny : int
        Grid resolution (number of elements)
    Re_list : list, optional
        List of Reynolds numbers. If None, uses a default range.
    dt : float
        Time step size
    T : float
        Total simulation time
    save_every : int
        Save solution every N time steps
    output_file : str
        Output NumPy compressed filename (.npz)
    initial_condition : str
        Type of initial condition ("zero", "vortex", or "grf")
    seed : int, optional
        Random seed for reproducibility (for forcing fields and initial conditions)
    degree : int
        Polynomial degree for velocity space
    force_length_scale : float
        Correlation length scale for forcing field
    force_magnitude : float
        Magnitude of forcing field
    init_length_scale : float
        Correlation length scale for GRF initial condition (if initial_condition="grf")
    init_magnitude : float
        Magnitude of GRF initial condition (if initial_condition="grf")
    """
    if Re_list is None:
        Re_list = [100, 400, 1000, 3200]
    
    # Storage for all simulations
    all_velocity = []
    all_pressure = []
    all_time = []
    all_Re = []
    all_force = []
    
    print(f"Generating {n_samples} inhomogeneous Navier-Stokes simulations with FEniCSx...")
    print(f"Reynolds numbers: {Re_list}")
    print(f"Polynomial degree: {degree}")
    
    for sample_idx in range(n_samples):
        # Select Reynolds number (cycle through the list)
        Re = Re_list[sample_idx % len(Re_list)]
        
        # Generate unique seeds for forcing field and initial condition
        force_seed = seed + sample_idx if seed is not None else None
        init_seed = seed + sample_idx + 10000 if seed is not None else None
        
        # Solve
        t, u_history, v_history, p_history, f_history = solve_ns_inhomogeneous(
            nx=nx, ny=ny, Re=Re, dt=dt, T=T,
            initial_condition=initial_condition,
            save_every=save_every, degree=degree,
            force_length_scale=force_length_scale,
            force_magnitude=force_magnitude,
            force_seed=force_seed,
            init_length_scale=init_length_scale,
            init_magnitude=init_magnitude,
            init_seed=init_seed,
            kolmogorov_k=kolmogorov_k,
            Lx=Lx,
            Ly=Ly
        )
        
        # Combine u and v into velocity array (nt, ny, nx, 2)
        velocity = np.stack([u_history, v_history], axis=-1)
        
        # Store results
        all_velocity.append(velocity)
        all_pressure.append(p_history)
        all_time.append(t)
        all_Re.append(Re)
        all_force.append(f_history)
        
        print(f"  Sample {sample_idx+1}/{n_samples} (Re={Re}) completed: {velocity.shape}")
    
    # Convert to arrays
    nt = len(t)
    
    # Pad or truncate to same length
    velocity_array = np.zeros((n_samples, nt, ny, nx, 2), dtype=np.float32)
    pressure_array = np.zeros((n_samples, nt, ny, nx), dtype=np.float32)
    time_array = np.zeros((n_samples, nt), dtype=np.float32)
    Re_array = np.array(all_Re, dtype=np.float32)
    force_array = np.zeros((n_samples, ny, nx, 2), dtype=np.float32)  # Force is time-independent
    
    for i in range(n_samples):
        nt_i = all_velocity[i].shape[0]
        velocity_array[i, :nt_i] = all_velocity[i]
        pressure_array[i, :nt_i] = all_pressure[i]
        time_array[i, :nt_i] = all_time[i]
        # Force is the same for all time steps (only store first snapshot)
        force_array[i] = all_force[i][0] if len(all_force[i]) > 0 else np.zeros((ny, nx, 2))
    
    # Save to NumPy compressed file
    print(f"\nSaving data to {output_file}...")
    np.savez_compressed(
        output_file,
        velocity=velocity_array,
        pressure=pressure_array,
        t=time_array,
        Re=Re_array,
        force=force_array,
        # Store metadata as arrays (npz doesn't support attributes directly)
        nx=np.array(nx),
        ny=np.array(ny),
        dt=np.array(dt),
        T=np.array(T),
        save_every=np.array(save_every),
        n_samples=np.array(n_samples),
        degree=np.array(degree),
        force_length_scale=np.array(force_length_scale),
        force_magnitude=np.array(force_magnitude),
        init_length_scale=np.array(init_length_scale),
        init_magnitude=np.array(init_magnitude)
    )
    
    print(f"Data saved successfully!")
    print(f"  velocity shape: {velocity_array.shape}")
    print(f"  pressure shape: {pressure_array.shape}")
    print(f"  time shape: {time_array.shape}")
    print(f"  force shape: {force_array.shape}")
    print(f"  Re values: {Re_array}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate inhomogeneous Navier-Stokes data using FEniCSx')
    parser.add_argument('--n_samples', type=int, default=1,
                       help='Number of simulations (default: 1)')
    parser.add_argument('--nx', type=int, default=128,
                       help='Grid resolution in x (default: 128)')
    parser.add_argument('--ny', type=int, default=128,
                       help='Grid resolution in y (default: 128)')
    parser.add_argument('--Re', type=float, nargs='+', default=None,
                       help='Reynolds numbers (default: [100, 400, 1000, 3200])')
    parser.add_argument('--dt', type=float, default=0.001,
                       help='Time step (default: 0.001)')
    parser.add_argument('--T', type=float, default=0.5,
                       help='Total simulation time (default: 0.5)')
    parser.add_argument('--save_every', type=int, default=10,
                       help='Save every N time steps (default: 10)')
    parser.add_argument('--output', type=str, default='ns_incom_inhom_2d.npz',
                       help='Output filename (default: ns_incom_inhom_2d.npz)')
    parser.add_argument('--initial_condition', type=str, default='zero',
                       choices=['zero', 'vortex', 'grf'],
                       help='Initial condition type (default: zero)')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for reproducibility')
    parser.add_argument('--degree', type=int, default=2,
                       help='Polynomial degree for velocity (default: 2)')
    parser.add_argument('--force_length_scale', type=float, default=0.1,
                       help='Correlation length scale for forcing field (default: 0.1)')
    parser.add_argument('--force_magnitude', type=float, default=1.0,
                       help='Magnitude of forcing field (default: 1.0)')
    parser.add_argument('--init_length_scale', type=float, default=0.1,
                       help='Correlation length scale for GRF initial condition (default: 0.1)')
    parser.add_argument('--init_magnitude', type=float, default=0.1,
                       help='Magnitude of GRF initial condition (default: 0.1)')
    parser.add_argument('--kolmogorov_k', type=int, default=1,
                       help='Wavenumber for Kolmogorov forcing (default: 1)')
    parser.add_argument('--Lx', type=float, default=2.0*np.pi,
                       help='Domain length in x-direction (default: 2π)')
    parser.add_argument('--Ly', type=float, default=2.0*np.pi,
                       help='Domain length in y-direction (default: 2π)')
    
    args = parser.parse_args()
    
    generate_ns_data(
        n_samples=args.n_samples,
        nx=args.nx,
        ny=args.ny,
        Re_list=args.Re,
        dt=args.dt,
        T=args.T,
        save_every=args.save_every,
        output_file=args.output,
        initial_condition=args.initial_condition,
        seed=args.seed,
        degree=args.degree,
        force_length_scale=args.force_length_scale,
        force_magnitude=args.force_magnitude,
        init_length_scale=args.init_length_scale,
        init_magnitude=args.init_magnitude,
        kolmogorov_k=args.kolmogorov_k,
        Lx=args.Lx,
        Ly=args.Ly
    )
