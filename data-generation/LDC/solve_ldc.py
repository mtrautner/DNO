"""
Lid-Driven Cavity Flow Solver using FEniCSx

Solves the incompressible Navier-Stokes equations for the lid-driven cavity problem
using the finite element method with FEniCSx (C++ backend for performance).

The problem setup:
- Square domain [0,1] x [0,1]
- Top wall (y=1) moves with velocity U=1 in x-direction
- Other walls are stationary (no-slip boundary conditions)
- Varying initial conditions and Reynolds numbers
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





def create_cavity_mesh(nx: int = 64, ny: int = 64, comm=MPI.COMM_WORLD):
    """Create a unit square mesh for the cavity."""
    return mesh.create_unit_square(comm, nx, ny, cell_type=mesh.CellType.triangle)


def setup_function_spaces(domain, degree=2):
    """
    Set up Taylor-Hood function spaces (P2-P1).
    
    Parameters:
    -----------
    domain : dolfinx.mesh.Mesh
        The mesh
    degree : int
        Polynomial degree for velocity (pressure is degree-1)
        
    Returns:
    --------
    V : FunctionSpace
        Velocity function space (vector)
    Q : FunctionSpace
        Pressure function space (scalar)
    """
    # Create vector function space for velocity: (CG, degree) with shape (2,) for 2D
    V = fem.functionspace(domain, ("CG", degree, (domain.geometry.dim,)))
    # Create scalar function space for pressure: (CG, degree-1)
    Q = fem.functionspace(domain, ("CG", degree - 1))
    return V, Q


def boundary_conditions(domain, V, lid_velocity: float = 1.0):
    """
    Define boundary conditions for lid-driven cavity.
    
    Parameters:
    -----------
    domain : dolfinx.mesh.Mesh
        The mesh
    V : FunctionSpace
        Velocity function space (vector)
    lid_velocity : float
        Velocity of the moving lid (default: 1.0)
        
    Returns:
    --------
    bcs : list
        List of Dirichlet boundary conditions
    """
    # Find boundary facets
    fdim = domain.topology.dim - 1
    
    # Top boundary: u = (lid_velocity, 0)
    def top_boundary(x):
        return np.isclose(x[1], 1.0)
    
    # top_facets = mesh.locate_entities_boundary(domain, fdim, top_boundary)
    top_dofs = locate_dofs_geometrical(V, top_boundary)
    bc_top = dirichletbc(np.array([lid_velocity, 0.0], dtype = PETSc.ScalarType), top_dofs, V)
    
    # Other boundaries: u = (0, 0)
    def other_boundaries(x):
        return np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0) | np.isclose(x[1], 0.0)
    
    # other_facets = mesh.locate_entities_boundary(domain, fdim, other_boundaries)
    other_dofs = locate_dofs_geometrical(V, other_boundaries)
    bc_other = dirichletbc(np.array([0.0, 0.0], dtype = PETSc.ScalarType), other_dofs, V)
    
    return [bc_top, bc_other]

def epsilon(u):
    """Strain-rate tensor."""
    return sym(nabla_grad(u))


def sigma(u, p, mu):
    """Stress tensor."""
    return 2 * mu * epsilon(u) - p * Identity(len(u))

def u_exact(x):
    values = np.zeros((2, x.shape[1]), dtype=PETSc.ScalarType)
    values[0] = 4 * x[1] * (1.0 - x[1])
    return values

def solve_ldc(nx=128, ny=128, Re=100, dt=0.001, T=0.5, 
                        initial_condition="zero", initial_u=None, initial_v=None,
                        save_every=10, comm=MPI.COMM_WORLD, degree=2, lid_velocity=1.0):
    """
    Optimized FEniCSx solver for lid-driven cavity flow.
    """

    # Create mesh and function spaces
    domain = create_cavity_mesh(nx, ny, comm)
    V, Q = setup_function_spaces(domain, degree)
    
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
    
    # Boundary conditions
    bcs = boundary_conditions(domain, V, lid_velocity=lid_velocity)
    
    # Functions for current and previous time steps
    u_n = Function(V)  # Velocity at time n
    p_n = Function(Q)  # Pressure at time n
    u_tent_func = Function(V)  # Tentative velocity (solution of step 1)
    p_new_func = Function(Q)  # New pressure (solution of step 2)
    u_ = Function(V)  # Final velocity (solution of step 3)
    
    # Set initial conditions
    if initial_u is not None and initial_v is not None:
        def interpolate_to_function(u_array, v_array, func):
            dof_coords = V.tabulate_dof_coordinates()
            u_values = np.zeros((dof_coords.shape[0], 2))
            for i in range(dof_coords.shape[0]):
                coord = dof_coords[i]
                x_idx = int(np.clip(coord[0] * (u_array.shape[1] - 1), 0, u_array.shape[1] - 1))
                y_idx = int(np.clip(coord[1] * (u_array.shape[0] - 1), 0, u_array.shape[0] - 1))
                u_values[i, 0] = u_array[y_idx, x_idx]
                u_values[i, 1] = v_array[y_idx, x_idx]
            func.x.array[:] = u_values.flatten()
        interpolate_to_function(initial_u, initial_v, u_n)
    elif initial_condition == "vortex":
        def vortex_velocity(x):
            u_val = 2 * np.sin(np.pi * x[0])**2 * np.sin(np.pi * x[1]) * np.cos(np.pi * x[1])
            v_val = -2 * np.sin(np.pi * x[1])**2 * np.sin(np.pi * x[0]) * np.cos(np.pi * x[0])
            return np.stack([u_val, v_val])
        u_n.interpolate(vortex_velocity)
    else:
        # Zero initial condition
        u_n.x.array[:] = 0.0
    
    # Enforce boundary conditions on initial condition
    # This ensures u_n satisfies BCs: top wall has lid_velocity, other walls are zero
    set_bc(u_n.x.petsc_vec, bcs)
    u_n.x.scatter_forward()
    
    p_n.x.array[:] = 0.0
    
    # ========== DEFINE FORMS (Chorin Projection Method) ==========
    
    # Step 1: Tentative velocity (without pressure)
    # (u_tent - u_n)/dt + (u_n · ∇)u_tent - ν∇²u_tent = 0
    a1 = (rho * inner(u_tent, v) / dt_const * dx
          + rho * inner(dot(u_n, nabla_grad(u_tent)), v) * dx
          + inner(mu * nabla_grad(u_tent), nabla_grad(v)) * dx)
    L1 = rho * inner(u_n, v) / dt_const * dx
    
    # Step 2: Pressure Poisson equation
    # ∇²p_new = (ρ/dt)∇·u_tent
    a2 = inner(nabla_grad(p_new), nabla_grad(q)) * dx
    # L2 will be assembled in the loop since it depends on u_tent_func
    
    # Step 3: Velocity correction
    # u = u_tent - (dt/ρ)∇(p_new - p_n)
    # This is a projection: find u such that (u, v) = (u_tent, v) - (dt/ρ)(∇(p_new - p_n), v)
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
    
    # # Step 1: Tentative velocity (depends on u_n, so only LHS is constant)
    # a1 = (rho * ufl.inner(u_trial, v) / dt_const * ufl.dx
    #       + rho * ufl.inner(ufl.dot(u_n, ufl.grad(u_trial)), v) * ufl.dx
    #       + ufl.inner(mu * ufl.grad(u_trial), ufl.grad(v)) * ufl.dx)
    
    # L1 = rho * ufl.inner(u_n, v) / dt_const * ufl.dx
    
    # # Step 2: Pressure (LHS is constant, RHS depends on u_tent_func)
    # a2 = ufl.inner(ufl.grad(p_trial), ufl.grad(q)) * ufl.dx
    # L2 = -(rho / dt_const) * ufl.div(u_tent_func) * q * ufl.dx
    
    # # Step 3: Velocity correction (LHS is constant)
    # a3 = ufl.inner(u_trial, v) * ufl.dx
    # L3 = (ufl.inner(u_tent_func, v) * ufl.dx
    #       - (dt_const / rho) * ufl.inner(ufl.grad(p_new), v) * ufl.dx)
    
    # # ========== ASSEMBLE MATRICES (ONCE) ==========
    # print("Assembling matrices...")
    
    # # Assemble Step 1 matrix
    # A1 = fem.petsc.assemble_matrix(form(a1), bcs=[])
    # A1.assemble()
    
    # # Assemble Step 2 matrix  
    # A2 = fem.petsc.assemble_matrix(form(a2), bcs=[])
    # A2.assemble()
    
    # # Assemble Step 3 matrix
    # A3 = fem.petsc.assemble_matrix(form(a3), bcs=bcs)
    # A3.assemble()
    
    # # ========== CREATE SOLVERS (ONCE) ==========
    # print("Setting up solvers...")
    
    # # Solver 1: Tentative velocity
    # solver1 = PETSc.KSP().create(comm)
    # solver1.setOperators(A1)
    # solver1.setType(PETSc.KSP.Type.GMRES)
    # solver1.getPC().setType(PETSc.PC.Type.ILU)
    # solver1.setTolerances(rtol=1e-6, max_it=1000)
    
    # # Solver 2: Pressure
    # solver2 = PETSc.KSP().create(comm)
    # solver2.setOperators(A2)
    # solver2.setType(PETSc.KSP.Type.CG)
    # solver2.getPC().setType(PETSc.PC.Type.HYPRE)
    # solver2.setTolerances(rtol=1e-6, max_it=1000)
    
    # # Solver 3: Velocity correction
    # solver3 = PETSc.KSP().create(comm)
    # solver3.setOperators(A3)
    # solver3.setType(PETSc.KSP.Type.CG)
    # solver3.getPC().setType(PETSc.PC.Type.ILU)
    # solver3.setTolerances(rtol=1e-6, max_it=1000)
    
    # # Create PETSc vectors for RHS and solution (from function spaces, not forms)
    # b1 = fem.petsc.create_vector(V)  # Velocity space for L1
    # b2 = fem.petsc.create_vector(Q)  # Pressure space for L2
    # b3 = fem.petsc.create_vector(V)  # Velocity space for L3
    # x1 = fem.petsc.create_vector(V)  # Solution vector for step 1
    # x2 = fem.petsc.create_vector(Q)  # Solution vector for step 2
    # x3 = fem.petsc.create_vector(V)  # Solution vector for step 3
    
    # # Setup output points (same as before)
    x_out = np.linspace(0, 1, nx)
    y_out = np.linspace(0, 1, ny)
    X_out, Y_out = np.meshgrid(x_out, y_out)
    points_2d = np.column_stack([X_out.flatten(), Y_out.flatten()])
    points_out = np.column_stack([points_2d, np.zeros(len(points_2d))]).astype(np.float64)
    points_out = np.ascontiguousarray(points_out)
    
    # # Build bounding box tree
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
    
    # # Storage
    nt = int(T / dt)
    t_list = []
    u_history = []
    v_history = []
    p_history = []
    
    print(f"Solving lid-driven cavity flow (OPTIMIZED)...")
    print(f"  Grid: {nx} x {ny} elements")
    print(f"  Reynolds number: {Re}")
    print(f"  Time step: {dt}")
    print(f"  Total steps: {nt}")
    print(f"  CFL number: {dt * 1.0 / (1.0/nx):.3f}")
    
    # ========== TIME LOOP ==========
    t_start = time_module.time()
    
    for i in tqdm(range(nt)):
        # Step 1: Solve for tentative velocity u_tent (without pressure)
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
        
        # Step 2: Solve for new pressure p_new
        # ∇²p_new = (ρ/dt)∇·u_tent
        L2 = -(rho / dt_const) * div(u_tent_func) * q * dx
        with b2.localForm() as b2_loc:
            b2_loc.set(0.0)
        assemble_vector(b2, form(L2))
        b2.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        solver2.solve(b2, p_new_func.x.petsc_vec)
        p_new_func.x.scatter_forward()
        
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
        
        # Update for next time step
        u_n.x.array[:] = u_.x.array
        p_n.x.array[:] = p_new_func.x.array
        
        # # Progress report
        # if (i + 1) % 50 == 0:
        #     elapsed = time_module.time() - t_start
        #     rate = (i + 1) / elapsed
        #     eta = (nt - i - 1) / rate
        #     print(f"  Step {i+1}/{nt}, {rate:.1f} steps/sec, ETA: {eta:.0f}s")
        
        # Save solution
        if i % save_every == 0:
            t_list.append(i * dt)
            
            u_vals = np.zeros((len(points_out), 2))
            p_vals = np.zeros(len(points_out))
            
            if len(points_on_proc) > 0:
                u_eval = u_.eval(points_on_proc, cells_on_proc)
                p_eval = p_new_func.eval(points_on_proc, cells_on_proc)
                
                if u_eval.ndim == 1:
                    u_eval = u_eval.reshape(-1, 2)
                if p_eval.ndim > 1:
                    p_eval = p_eval.squeeze()
                if p_eval.ndim == 0:
                    p_eval = np.atleast_1d(p_eval)
                
                u_vals[point_indices] = u_eval
                p_vals[point_indices] = p_eval
            
            u_vals = u_vals.reshape(ny, nx, 2)
            u_history.append(u_vals[:, :, 0])
            v_history.append(u_vals[:, :, 1])
            p_history.append(p_vals.reshape(ny, nx))
    
    total_time = time_module.time() - t_start
    print(f"\nTotal time: {total_time:.1f}s ({total_time/nt:.4f}s per step)")
    print(f"Throughput: {nt/total_time:.1f} steps/sec")
    
    return np.array(t_list), np.array(u_history), np.array(v_history), np.array(p_history)

def generate_random_initial_conditions(nx, ny, n_samples, seed=None):
    """
    Generate random initial conditions for velocity field.
    
    Parameters:
    -----------
    nx, ny : int
        Grid resolution
    n_samples : int
        Number of different initial conditions to generate
    seed : int, optional
        Random seed
        
    Returns:
    --------
    initial_u, initial_v : arrays
        Arrays of shape (n_samples, ny, nx) with initial velocity fields
    """
    if seed is not None:
        np.random.seed(seed)
    
    initial_u = []
    initial_v = []
    
    for _ in range(n_samples):
        # Generate random initial velocity field
        # Use a smooth random field (low-pass filtered noise)
        u_noise = np.random.randn(ny, nx)
        v_noise = np.random.randn(ny, nx)
        
        # Apply Gaussian filter to make it smooth
        u_smooth = gaussian_filter(u_noise, sigma=5.0)
        v_smooth = gaussian_filter(v_noise, sigma=5.0)
        
        # Scale to reasonable magnitude
        u_smooth = 0.1 * u_smooth / (np.max(np.abs(u_smooth)) + 1e-10)
        v_smooth = 0.1 * v_smooth / (np.max(np.abs(v_smooth)) + 1e-10)
        
        # Ensure boundary conditions are satisfied
        u_smooth[-1, :] = 1.0  # Top wall
        u_smooth[0, :] = 0.0
        u_smooth[:, 0] = 0.0
        u_smooth[:, -1] = 0.0
        v_smooth[-1, :] = 0.0
        v_smooth[0, :] = 0.0
        v_smooth[:, 0] = 0.0
        v_smooth[:, -1] = 0.0
        
        initial_u.append(u_smooth)
        initial_v.append(v_smooth)
    
    return np.array(initial_u), np.array(initial_v)


def generate_ldc_data(n_samples=4, nx=128, ny=128, Re_list=None, 
                     dt=0.001, T=0.5, save_every=10, output_file='ldc_flow_2d.npz',
                     random_initial_conditions=True, seed=None,
                     stabilization='SUPG', degree=2, lid_velocity=1.0):
    """
    Generate lid-driven cavity flow data for multiple initial conditions and Reynolds numbers.
    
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
        Output HDF5 filename
    random_initial_conditions : bool
        If True, use random initial conditions. If False, start from rest.
    seed : int, optional
        Random seed for reproducibility
    stabilization : str
        Stabilization method: 'SUPG', 'PSPG', or None (not yet implemented)
    degree : int
        Polynomial degree for velocity space
    """

    if Re_list is None:
        Re_list = [100, 400, 1000, 3200]
    
    # Generate initial conditions if needed
    if random_initial_conditions:
        initial_u_list, initial_v_list = generate_random_initial_conditions(
            nx, ny, n_samples, seed=seed
        )
    else:
        initial_u_list = [None] * n_samples
        initial_v_list = [None] * n_samples
    
    # Storage for all simulations
    all_velocity = []
    all_pressure = []
    all_time = []
    all_Re = []
    
    print(f"Generating {n_samples} lid-driven cavity flow simulations with FEniCSx...")
    print(f"Reynolds numbers: {Re_list}")
    print(f"Polynomial degree: {degree}")
    
    for sample_idx in range(n_samples):
        # Select Reynolds number (cycle through the list)
        Re = Re_list[sample_idx % len(Re_list)]
        
        # Get initial conditions
        initial_u = initial_u_list[sample_idx] if random_initial_conditions else None
        initial_v = initial_v_list[sample_idx] if random_initial_conditions else None
        
        # Solve
        t, u_history, v_history, p_history = solve_ldc(
            nx=nx, ny=ny, Re=Re, dt=dt, T=T,
            initial_u=initial_u, initial_v=initial_v,
            save_every=save_every, degree=degree, lid_velocity=lid_velocity
        )
        
        # Combine u and v into velocity array (nt, ny, nx, 2)
        velocity = np.stack([u_history, v_history], axis=-1)
        
        # Store results
        all_velocity.append(velocity)
        all_pressure.append(p_history)
        all_time.append(t)
        all_Re.append(Re)
        
        print(f"  Sample {sample_idx+1}/{n_samples} (Re={Re}) completed: {velocity.shape}")
    
    # Convert to arrays
    nt = len(t)
    
    # Pad or truncate to same length
    velocity_array = np.zeros((n_samples, nt, ny, nx, 2), dtype=np.float32)
    pressure_array = np.zeros((n_samples, nt, ny, nx), dtype=np.float32)
    time_array = np.zeros((n_samples, nt), dtype=np.float32)
    Re_array = np.array(all_Re, dtype=np.float32)
    
    for i in range(n_samples):
        nt_i = all_velocity[i].shape[0]
        velocity_array[i, :nt_i] = all_velocity[i]
        pressure_array[i, :nt_i] = all_pressure[i]
        time_array[i, :nt_i] = all_time[i]
    
    # Save to NumPy compressed file
    print(f"\nSaving data to {output_file}...")
    np.savez_compressed(
        output_file,
        velocity=velocity_array,
        pressure=pressure_array,
        t=time_array,
        Re=Re_array,
        # Store metadata as arrays (npz doesn't support attributes directly)
        nx=np.array(nx),
        ny=np.array(ny),
        dt=np.array(dt),
        T=np.array(T),
        save_every=np.array(save_every),
        n_samples=np.array(n_samples),
        degree=np.array(degree)
    )
    
    print(f"Data saved successfully!")
    print(f"  velocity shape: {velocity_array.shape}")
    print(f"  pressure shape: {pressure_array.shape}")
    print(f"  time shape: {time_array.shape}")
    print(f"  Re values: {Re_array}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate lid-driven cavity flow data using FEniCSx')
    parser.add_argument('--n_samples', type=int, default=1,
                       help='Number of simulations (default: 10)')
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
    parser.add_argument('--output', type=str, default='ldc_flow_2d.npz',
                       help='Output filename (default: ldc_flow_2d.npz)')
    parser.add_argument('--no_random_init', action='store_true',
                       help='Start from rest instead of random initial conditions')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for reproducibility')
    parser.add_argument('--stabilization', type=str, default='SUPG',
                       choices=['SUPG', 'PSPG', 'None'],
                       help='Stabilization method (default: SUPG, not yet implemented)')
    parser.add_argument('--degree', type=int, default=2,
                       help='Polynomial degree for velocity (default: 2)')
    
    parser.add_argument('--lid_velocity', type=float, default=1.0,
                       help='Lid velocity (default: 1.0)')
    
    args = parser.parse_args()
    
    # Convert 'None' string to None
    stabilization = None if args.stabilization == 'None' else args.stabilization
    
    generate_ldc_data(
        n_samples=args.n_samples,
        nx=args.nx,
        ny=args.ny,
        Re_list=args.Re,
        dt=args.dt,
        T=args.T,
        save_every=args.save_every,
        output_file=args.output,
        random_initial_conditions=not args.no_random_init,
        seed=args.seed,
        stabilization=stabilization,
        degree=args.degree,
        lid_velocity=args.lid_velocity
    )
