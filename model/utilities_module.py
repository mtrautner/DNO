#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Adapted from: https://github.com/zongyi-li/fourier_neural_operator/blob/master/utilities3.py
"""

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
    def __init__(self, d=2, p=2, size_average=True, reduction=True, eps=1e-6):
        super(LpLoss, self).__init__()

        if not (d > 0 and p > 0):
            raise ValueError("Dimension d and Lp-norm type p must be postive.")

        self.d = d
        self.p = p
        self.reduction = reduction
        self.size_average = size_average
        self.eps =eps

    def abs(self, x, y):
        num_examples = x.size()[0]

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

        diff_norms = torch.norm(x.reshape(num_examples,-1) - y.reshape(num_examples,-1), self.p, 1)
        y_norms = torch.norm(y.reshape(num_examples,-1), self.p, 1)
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
