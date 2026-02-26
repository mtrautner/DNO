#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Adapted from: https://github.com/zongyi-li/fourier_neural_operator/blob/master/utilities3.py
"""

import hashlib
import torch
import operator
from functools import reduce
import numpy as np
import scipy.io
import hdf5storage
import pdb
#################################################
#
# utilities
#
#################################################

def to_torch(x, to_float=True):
    """
    send input numpy array to single precision torch tensor
    """
    if to_float:
        if np.iscomplexobj(x):
            x = x.astype(np.complex64)
        else:
            x = x.astype(np.float32)
    return torch.from_numpy(x)


def validate(f, fhat):
    '''
    Helper function to compute relative L^2 error of approximations.
    Takes care of different array shape interpretations in numpy.

    INPUTS:
            f : array of high-fidelity function values
         fhat : array of approximation values

    OUTPUTS:
        error : float, relative error
    '''
    f, fhat = np.asarray(f).flatten(), np.asarray(fhat).flatten()
    return np.linalg.norm(f-fhat) / np.linalg.norm(f)


def dataset_with_indices(cls):
    """
    Modifies the given Dataset class to return a tuple data, target, index
    instead of just data, target.
    # Reference: https://discuss.pytorch.org/t/how-to-retrieve-the-sample-indices-of-a-mini-batch/7948/19
    """

    def __getitem__(self, index):
        data, target = cls.__getitem__(self, index)
        return data, target, index

    return type(cls.__name__, (cls,), {'__getitem__': __getitem__,})


class MatReader(object):
    """
    reading data
    """
    def __init__(self, file_path, to_torch=True, to_cuda=False, to_float=True,
                 variable_names=None):
        super(MatReader, self).__init__()

        self.file_path = file_path
        self.to_torch = to_torch
        self.to_cuda = to_cuda
        self.to_float = to_float
        self.variable_names = variable_names    # a list of strings (key values in mat file)

        self.data = None
        self.old_mat = None
        self._load_file()

    def _load_file(self):
        try:
            self.data = scipy.io.loadmat(self.file_path, variable_names=self.variable_names)
            self.old_mat = True
        except:
            self.data = hdf5storage.loadmat(self.file_path, variable_names=self.variable_names)
            self.old_mat = False

    def load_file(self, file_path):
        self.file_path = file_path
        self._load_file()

    def read_field(self, field):
        x = self.data[field]
        if self.to_float:
            if np.iscomplexobj(x):
                x = x.astype(np.complex64)
            else:
                x = x.astype(np.float32)
        if self.to_torch:
            x = torch.from_numpy(x)
            if self.to_cuda:
                x = x.cuda()
        return x

    def set_cuda(self, to_cuda):
        self.to_cuda = to_cuda

    def set_torch(self, to_torch):
        self.to_torch = to_torch

    def set_float(self, to_float):
        self.to_float = to_float


class UnitGaussianNormalizer(object):
    """
    normalization, pointwise gaussian
    """
    def __init__(self, x, eps=1e-6):
        super(UnitGaussianNormalizer, self).__init__()

        # x has sample/batch size as first dimension (could be ntrain*n or ntrain*T*n or ntrain*n*T)
        self.mean = torch.mean(x, 0)
        self.std = torch.std(x, 0)
        self.eps = eps

    def encode(self, x):
        x = (x - self.mean) / (self.std + self.eps)
        return x

    def decode(self, x, sample_idx=None):
        if sample_idx is None:
            std = self.std + self.eps # n
            mean = self.mean
        else:
            if len(self.mean.shape) == len(sample_idx[0].shape):
                std = self.std[sample_idx] + self.eps  # batch*n
                mean = self.mean[sample_idx]
            if len(self.mean.shape) > len(sample_idx[0].shape):
                std = self.std[:,sample_idx]+ self.eps # T*batch*n
                mean = self.mean[:,sample_idx]

        # x is in shape of batch*n or T*batch*n
        x = (x * std) + mean
        return x

    def cuda(self):
        self.mean = self.mean.cuda()
        self.std = self.std.cuda()

    def cpu(self):
        self.mean = self.mean.cpu()
        self.std = self.std.cpu()


class LpLoss(object):
    """
    loss function with rel/abs Lp norm loss
    """
    def __init__(self, d=2, p=2, size_average=True, reduction=True, eps=1e-6, weights = None):
        super(LpLoss, self).__init__()

        if not (d > 0 and p > 0):
            raise ValueError("Dimension d and Lp-norm type p must be postive.")

        self.d = d
        self.p = p
        self.reduction = reduction
        self.size_average = size_average
        self.eps =eps
        self.weights = weights

    def _weights_on_device(self, x):
        """Return weights as tensor on same device/dtype as x (for mesh quadrature)."""
        if self.weights is None:
            return None
        w = self.weights
        if not torch.is_tensor(w):
            w = torch.as_tensor(w, device=x.device, dtype=x.dtype)
        else:
            w = w.to(device=x.device, dtype=x.dtype)
        return w

    def abs(self, x, y):
        num_examples = x.size()[0]

        if self.weights is not None:
            w = self._weights_on_device(x)
            weights_power = w**(1/self.p)
            all_norms = torch.norm(weights_power*(x.view(num_examples,-1) - y.view(num_examples,-1)), self.p, 1)
        
        else: 
            #Assume uniform mesh
            h = 1.0 / (x.size()[-1] - 1.0)

            all_norms = (h**(self.d/self.p))*torch.norm(x.view(num_examples,-1) - y.view(num_examples,-1), self.p, 1)

        if self.reduction:
            if self.size_average:
                return torch.mean(all_norms)
            else:
                return torch.sum(all_norms)

        return all_norms

    def rel(self, x, y):
        num_examples = x.size()[0]

        if self.weights is None:
            diff_norms = torch.norm(x.reshape(num_examples,-1) - y.reshape(num_examples,-1), self.p, 1)
            y_norms = torch.norm(y.reshape(num_examples,-1), self.p, 1)
            y_norms += self.eps     # prevent divide by zero
        else:
            w = self._weights_on_device(x)
            weights_power = w**(1/self.p)
            diff_norms = torch.norm(weights_power*(x.view(num_examples,-1) - y.view(num_examples,-1)), self.p, 1)
            y_norms = torch.norm(weights_power*y.view(num_examples,-1), self.p, 1)
            y_norms += self.eps     # prevent divide by zero

        if self.reduction:
            if self.size_average:
                return torch.mean(diff_norms/y_norms)
            else:
                return torch.sum(diff_norms/y_norms)

        return diff_norms/y_norms

    def __call__(self, x, y):
        return self.rel(x, y)


class LpLossMasked(object):
    """
    Relative Lp loss computed only over positions where mask > 0.
    mask: (1, H, W) or (H, W), same device as x, y. Used for e.g. circle domain.
    """
    def __init__(self, mask, p=2, size_average=True, reduction=True, eps=1e-6):
        super(LpLossMasked, self).__init__()
        self.mask = mask.unsqueeze(0).unsqueeze(0)
        self.p = p
        self.reduction = reduction
        self.size_average = size_average
        self.eps = eps

    def rel(self, x, y):
        x_masked = x * self.mask
        y_masked = y * self.mask

        num_examples = x.size()[0]
        
        diff_norms = torch.norm(x_masked.reshape(num_examples,-1) - y_masked.reshape(num_examples,-1), self.p, 1)
        y_norms = torch.norm(y_masked.reshape(num_examples,-1), self.p, 1)
        y_norms += self.eps     # prevent divide by zero

        if self.reduction:
            if self.size_average:
                return torch.mean(diff_norms/y_norms)
            else:
                return torch.sum(diff_norms/y_norms)

        return diff_norms/y_norms

    def __call__(self, x, y):
        return self.rel(x, y)


class LppLoss(object):
    """
    loss function with rel/abs Lp norm to the p-th power loss
    """
    def __init__(self, d=2, p=2, size_average=True, reduction=True, eps=1e-6):
        super(LppLoss, self).__init__()

        if not (d > 0 and p > 0):
            raise ValueError("Dimension d and Lp-norm type p must be postive.")

        self.d = d
        self.p = p
        self.reduction = reduction
        self.size_average = size_average
        self.eps = eps

    def abs(self, x, y):
        num_examples = x.size()[0]

        #Assume uniform mesh
        h = 1.0 / (x.size()[-1] - 1.0)

        all_norms = (h**(self.d))*(torch.norm(x.view(num_examples,-1) - y.view(num_examples,-1), self.p, 1)**(self.p))

        if self.reduction:
            if self.size_average:
                return torch.mean(all_norms)
            else:
                return torch.sum(all_norms)

        return all_norms

    def rel(self, x, y):
        num_examples = x.size()[0]

        diff_norms = torch.norm(x.reshape(num_examples,-1) - y.reshape(num_examples,-1), self.p, 1)**(self.p)
        y_norms = torch.norm(y.reshape(num_examples,-1), self.p, 1)**(self.p)
        y_norms += self.eps     # prevent divide by zero

        if self.reduction:
            if self.size_average:
                return torch.mean(diff_norms/y_norms)
            else:
                return torch.sum(diff_norms/y_norms)

        return diff_norms/y_norms

    def __call__(self, x, y):
        return self.rel(x, y)


def count_params(model):
    """
    print the number of parameters
    """
    c = 0
    for p in list(model.parameters()):
        c += reduce(operator.mul,
                    list(p.size()+(2,) if p.is_complex() else p.size()))
    return c

# Cache for eigenfunctions to avoid recomputation
_eigfunc_cache = {}

def _get_eigfunc_basis(nx, ny, k1, k2, device):
    """
    Get cached eigenfunction basis (shape: k1, k2, nx, ny).
    Caches eigenfunctions by (nx, ny, k1, k2, device) to avoid recomputation.
    """
    cache_key = (nx, ny, k1, k2, str(device))
    if cache_key not in _eigfunc_cache:
        xx = torch.linspace(0, 1 - 1.0 / nx, nx, device=device)
        yy = torch.linspace(0, 1 - 1.0 / ny, ny, device=device)
        X, Y = torch.meshgrid(xx, yy, indexing='ij')  # shape (nx, ny)
        
        # Vectorized computation: shape (k1, k2, nx, ny)
        i_indices = torch.arange(1, k1 + 1, device=device).view(-1, 1, 1, 1)  # (k1, 1, 1, 1)
        j_indices = torch.arange(1, k2 + 1, device=device).view(1, -1, 1, 1)  # (1, k2, 1, 1)
        
        phi = 2 * torch.sin(np.pi * i_indices * X) * torch.sin(np.pi * j_indices * Y)  # (k1, k2, nx, ny)
        _eigfunc_cache[cache_key] = phi
    
    return _eigfunc_cache[cache_key]

def get_Lap_eigfunc_sq_proj_2d(x, k1, k2):
    """
    Input shape (of x):     (batch, channels, nx_in, ny_in)
    Optimized version with cached eigenfunctions and vectorized operations.
    """
    nx_in = x.shape[-2]
    ny_in = x.shape[-1]
    
    # Get cached eigenfunction basis: shape (k1, k2, nx_in, ny_in)
    phi = _get_eigfunc_basis(nx_in, ny_in, k1, k2, x.device)
    
    # Vectorized projection using einsum: 
    # x: (batch, channels, nx_in, ny_in)
    # phi: (k1, k2, nx_in, ny_in)
    # Result: (batch, channels, k1, k2)
    x_proj = torch.einsum('bcxy,kixy->bcki', x, phi) * (1.0 / (nx_in * ny_in))
    
    return x_proj

def Lap_eigfunc_sum_sq_2d(x, out_ft):
    '''
    Input shape (of x):     (batch, channels, len(k1), len(k2))
    Output shape (of x): out_ft   (batch, channels, nx_out, ny_out)
    Optimized version with cached eigenfunctions and vectorized operations.
    '''
    nx_out = out_ft[-2]
    ny_out = out_ft[-1]
    k1 = x.shape[-2]
    k2 = x.shape[-1]

    # Get cached eigenfunction basis: shape (k1, k2, nx_out, ny_out)
    phi = _get_eigfunc_basis(nx_out, ny_out, k1, k2, x.device)
    
    # Vectorized summation using einsum:
    # x: (batch, channels, k1, k2)
    # phi: (k1, k2, nx_out, ny_out)
    # Result: (batch, channels, nx_out, ny_out)
    x_out = torch.einsum('bcki,kixy->bcxy', x, phi)
    
    return x_out


# -----------------------------------------------------------------------------
# Dirichlet Laplacian eigenfunctions on the disk (circle)
# -----------------------------------------------------------------------------
# Eigenfunctions: u_{n,k}^{(c)}(r,θ) = C_{n,k} J_n(λ_{n,k} r/R) cos(nθ),
#                 u_{n,k}^{(s)}(r,θ) = C_{n,k} J_n(λ_{n,k} r/R) sin(nθ),
# with λ_{n,k} = k-th positive zero of J_n. For n=0 only the cos term (no θ dependence).
# Normalization: for n=0, ∫0^{2π} dθ = 2π  => C = 1/(R sqrt(π) |J_1(λ)|);
#               for n≥1, ∫0^{2π} cos²(nθ) dθ = π  => C = sqrt(2)/(R sqrt(π) |J_{n+1}(λ)|) for L^2 norm 1.
# Grid: Cartesian (x,y) over [-extent, extent]^2; points with r > R are masked (0).

_eigfunc_circle_cache = {}
# Point-mode: unweighted phi keyed by (modes1, modes2, radius, n_points) [numpy] and + device_str [tensor].
# Weighted phi (phi * w) keyed by (modes1, modes2, radius, n_points, device_str, weight_hash) for projection.
_eigfunc_circle_points_cache = {}  # (modes1, modes2, radius, n_points) -> np.ndarray (unweighted)
_eigfunc_circle_points_tensor_cache = {}  # (modes1, modes2, radius, n_points, device_str) -> torch.Tensor (unweighted)
_eigfunc_circle_points_weighted_tensor_cache = {}  # (modes1, modes2, radius, n_points, device_str, weight_hash) -> torch.Tensor (phi * w)


def _weight_hash(weights):
    """Stable hash of weight array for cache key."""
    if torch.is_tensor(weights):
        a = weights.detach().cpu().numpy()
    else:
        a = np.asarray(weights, dtype=np.float64)
    return hashlib.sha256(a.astype(np.float64).tobytes()).hexdigest()


def _get_eigfunc_circle_at_points(colloc_xy, modes1, modes2, radius=0.5, device=None, weights=None):
    """
    Evaluate Dirichlet Laplacian eigenfunctions on the disk at arbitrary (x,y) points.
    colloc_xy: (n_points, 2) Cartesian coordinates; can be numpy or torch, will be used on CPU for Bessel.
    weights: optional (n_points,) for quadrature. If None, returns unweighted phi; if provided, returns phi * w (cached by weight hash).
    Returns tensor of shape (modes1, 2*modes2, n_points). Cached (unweighted and weighted separately).
    """
    from scipy.special import jn_zeros, jv
    if torch.is_tensor(colloc_xy):
        xy = colloc_xy.detach().cpu().numpy()
    else:
        xy = np.asarray(colloc_xy, dtype=np.float64)
    n_points = xy.shape[0]
    cache_key = (modes1, modes2, radius, n_points)
    device_str = str(device) if device is not None else 'cpu'
    tensor_key = cache_key + (device_str,)

    # Build/cache unweighted phi (numpy then per-device tensor)
    if cache_key not in _eigfunc_circle_points_cache:
        R = np.sqrt(xy[:, 0]**2 + xy[:, 1]**2)
        Theta = np.arctan2(xy[:, 1], xy[:, 0])
        inside = R <= radius + 1e-6
        if not np.all(inside):
            raise ValueError("Some points are outside the disk")
        phi = np.zeros((modes1, 2 * modes2, n_points), dtype=np.float32)
        for n in range(modes1):
            zeros_n = jn_zeros(n, modes2)
            for ik, lam in enumerate(zeros_n):
                r_scaled = np.where(inside, R / radius, 0.0)
                J_vals = np.where(inside, jv(n, lam * r_scaled), 0.0)
                J_np1 = jv(n + 1, lam)
                if np.abs(J_np1) < 1e-10:
                    J_np1 = 1e-10
                C = 1.0 / (radius * np.sqrt(np.pi) * np.abs(J_np1))
                if n >= 1:
                    C *= np.sqrt(2.0)
                J_vals = C * J_vals
                if n == 0:
                    phi[n, ik, :] = J_vals
                else:
                    phi[n, ik, :] = J_vals * np.cos(n * Theta)
                    phi[n, modes2 + ik, :] = J_vals * np.sin(n * Theta)
        _eigfunc_circle_points_cache[cache_key] = phi

    if weights is None:
        # Return unweighted phi (for Lap_eigfunc_sum_circle_2d)
        if tensor_key not in _eigfunc_circle_points_tensor_cache:
            phi_np = _eigfunc_circle_points_cache[cache_key]
            phi = torch.from_numpy(phi_np)
            if device is not None:
                phi = phi.to(device)
            _eigfunc_circle_points_tensor_cache[tensor_key] = phi
        return _eigfunc_circle_points_tensor_cache[tensor_key]

    # Return weighted phi (phi * w) for get_Lap_eigfunc_circle_proj_2d
    wh = _weight_hash(weights)
    weighted_key = tensor_key + (wh,)
    if weighted_key not in _eigfunc_circle_points_weighted_tensor_cache:
        phi = _get_eigfunc_circle_at_points(colloc_xy, modes1, modes2, radius=radius, device=device, weights=None)
        w = weights.to(phi.device) if torch.is_tensor(weights) else torch.as_tensor(weights, device=phi.device, dtype=phi.dtype)
        phi_w = phi * w.reshape(1, 1, -1)
        _eigfunc_circle_points_weighted_tensor_cache[weighted_key] = phi_w
    return _eigfunc_circle_points_weighted_tensor_cache[weighted_key]


def _get_eigfunc_circle_basis(nx, ny, modes1, modes2, radius=0.5, extent=0.5, device=None):
    """
    Get cached eigenfunction basis for Dirichlet Laplacian on disk of given radius.
    Returns phi of shape (modes1, 2*modes2, nx, ny). For n=0 only first modes2 columns are
    non-zero (radial-only); for n>0, columns 0:modes2 are cos(nθ), modes2:2*modes2 are sin(nθ).
    Grid covers [−extent, extent]^2; points with r > radius are zero.
    """
    from scipy.special import jn_zeros, jv
    cache_key = (nx, ny, modes1, modes2, radius, extent)
    
    if cache_key not in _eigfunc_circle_cache:
        # Build grid in numpy then convert to torch (Bessel in scipy).
        # Use default endpoint=True to match data grids (e.g. process_data_fno uses linspace(-0.5, 0.5, n)).
        x = np.linspace(-extent, extent, nx)
        y = np.linspace(-extent, extent, ny)
        X, Y = np.meshgrid(x, y, indexing='ij')
        R = np.sqrt(X**2 + Y**2)
        Theta = np.arctan2(Y, X)
        inside = R <= radius
        # (modes1, 2*modes2, nx, ny)
        phi = np.zeros((modes1, 2 * modes2, nx, ny), dtype=np.float32)
        for n in range(modes1):
            zeros_n = jn_zeros(n, modes2)  # λ_{n,1}, ..., λ_{n,modes2}
            for ik, lam in enumerate(zeros_n):
                # J_n(λ r/R) on grid; 0 outside disk
                r_scaled = np.where(inside, R / radius, 0.0)
                J_vals = np.where(inside, jv(n, lam * r_scaled), 0.0)
                # Normalization: ∫ (C J_n cos(nθ))^2 r dθ dr = 1. For n=0: C = 1/(R sqrt(π)|J_1|); for n≥1: C = sqrt(2)/(R sqrt(π)|J_{n+1}|)
                J_np1 = jv(n + 1, lam)
                if np.abs(J_np1) < 1e-10:
                    J_np1 = 1e-10
                C = 1.0 / (radius * np.sqrt(np.pi) * np.abs(J_np1))
                if n >= 1:
                    C *= np.sqrt(2.0)  # angular ∫ cos²(nθ) dθ = π for n≥1
                J_vals = C * J_vals
                if n == 0:
                    phi[n, ik, :, :] = J_vals
                    # phi[n, modes2:, :, :] left zero
                else:
                    phi[n, ik, :, :] = J_vals * np.cos(n * Theta)
                    phi[n, modes2 + ik, :, :] = J_vals * np.sin(n * Theta)
        _eigfunc_circle_cache[cache_key] = phi
    phi_np = _eigfunc_circle_cache[cache_key]
    phi = torch.from_numpy(phi_np)
    if device is not None:
        phi = phi.to(device)
    return phi


def get_Lap_eigfunc_circle_proj_2d(x, modes1, modes2, radius=0.5, extent=0.5, colloc_xy=None, weights=None):
    """
    Project function(s) into Dirichlet Laplacian eigenfunctions on the disk.

    Two modes:
    1) Uniform grid: pass x of shape (batch, channels, nx_in, ny_in); grid covers [-extent, extent]^2.
       Integration uses rectangle rule dx*dy; only points with r <= radius contribute.
    2) Collocation points: pass x of shape (batch, channels, n_points), colloc_xy (n_points, 2),
       and weights (n_points,) for quadrature. Projection = sum_n w_n * f(x_n) * phi_k(x_n).
    Output shape: (batch, channels, modes1, 2*modes2)
    """

    if colloc_xy is not None and weights is not None:
        # Point-based: use cached phi * w so projection is sum_n (phi*w)_kin * x_bcn
        n_points = x.shape[-1]
        phi_w = _get_eigfunc_circle_at_points(colloc_xy, modes1, modes2, radius=radius, device=x.device, weights=weights)
        x_proj = torch.einsum('bcn,kin->bcki', x, phi_w)
        return x_proj
    # Grid-based
    nx_in = x.shape[-2]
    ny_in = x.shape[-1]
    phi = _get_eigfunc_circle_basis(nx_in, ny_in, modes1, modes2, radius, extent, x.device)
    dx = (2 * extent) / nx_in
    dy = (2 * extent) / ny_in
    area = dx * dy
    x_proj = torch.einsum('bcxy,kixy->bcki', x, phi) * area
    return x_proj


def Lap_eigfunc_sum_circle_2d(x, out_ft, radius=0.5, extent=0.5, eval_xy=None):
    """
    Synthesize function from Dirichlet Laplacian eigenfunction coefficients on the disk.

    Two modes:
    1) Output on uniform grid: out_ft gives (nx_out, ny_out) or shape with last two (nx_out, ny_out).
       Output shape: (..., nx_out, ny_out).
    2) Output at evaluation points: pass eval_xy (n_eval, 2). out_ft is ignored for grid size.
       Output shape: (..., n_eval).
    """
    modes1 = x.shape[-2]
    modes2 = x.shape[-1] // 2
    device = x.device
    if eval_xy is not None:
        phi = _get_eigfunc_circle_at_points(eval_xy, modes1, modes2, radius=radius, device=device, weights=None)
        # x: (..., modes1, 2*modes2), phi: (modes1, 2*modes2, n_eval) -> (..., n_eval)
        x_out = torch.einsum('...ki,kie->...e', x, phi)
        return x_out
    nx_out = out_ft[-2]
    ny_out = out_ft[-1]
    phi = _get_eigfunc_circle_basis(int(nx_out), int(ny_out), modes1, modes2, radius, extent, device)
    x_out = torch.einsum('bcki,kixy->bcxy', x, phi)
    return x_out
