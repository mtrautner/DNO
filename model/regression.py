"""
Takes the data, projects input and output functions onto eigenfunctions of the Laplacian,
then learns a mapping between the coefficients of the input and output functions through linear regression only.
"""

import torch
import torch.nn as nn

from model.utilities_module import (
    get_Lap_eigfunc_sq_proj_2d,
    Lap_eigfunc_sum_sq_2d,
    get_Lap_eigfunc_circle_proj_2d,
    Lap_eigfunc_sum_circle_2d,
    LpLoss,
)


class Regression2d(nn.Module):
    """
    Linear regression operator for mapping functions to functions.

    Projects the input functions onto the eigenfunctions of the Dirichlet Laplacian
    (on the square or the disk), applies a single linear map between the input and
    output eigenfunction coefficients, then synthesizes the output function from the
    predicted coefficients. There are no nonlinearities, lifting layers, hidden
    channels, or padding -- just linear regression in the truncated eigenbasis.
    """
    def __init__(self,
                 modes1=12,
                 modes2=12,
                 s_outputspace=None,
                 d_in=1,
                 d_out=1,
                 bias=False,
                 domain='Square',
                 circle_radius=0.5,
                 circle_extent=0.5,
                 ):
        """
        modes1, modes2  (int): number of eigenfunction modes in each direction
                               (square: modes1 x modes2; circle: modes1 angular x modes2 radial)
        s_outputspace   (list or tuple, length 2): desired spatial resolution (s,s) in output space
        d_in            (int): number of input channels (co-domain dimension of input space functions)
        d_out           (int): number of output channels (co-domain dimension of output space functions)
        bias            (bool): whether the linear regression map includes a bias term
        domain          (str): 'Square' or 'Circle' -- Dirichlet Laplacian eigenbasis (square vs disk)
        circle_radius   (float): disk radius when domain='Circle'
        circle_extent   (float): half-width of grid [-extent, extent]^2 when domain='Circle'
        """
        super(Regression2d, self).__init__()

        self.modes1 = modes1
        self.modes2 = modes2
        self.d_in = d_in
        self.d_out = d_out
        self.bias = bias
        self.circle_radius = circle_radius
        self.circle_extent = circle_extent
        self.domain = str(domain).strip().lower().capitalize()
        if self.domain not in ('Square', 'Circle'):
            raise ValueError(f"domain must be 'Square' or 'Circle', got {domain!r}")

        self.set_outputspace_resolution(s_outputspace)

        # Number of eigenfunction coefficients per channel.
        # Square: (modes1, modes2); Circle: (modes1, 2*modes2) (cos/sin per angular mode).
        if self.domain == 'Square':
            self.n_modes = self.modes1 * self.modes2
        else:
            self.n_modes = self.modes1 * 2 * self.modes2

        self.n_in = self.d_in * self.n_modes
        self.n_out = self.d_out * self.n_modes

        # Single linear map between flattened input and output coefficient vectors
        self.regression = nn.Linear(self.n_in, self.n_out, bias=bias)

    def forward(self, x, colloc_xy=None, weights=None):
        """
        Input shape (of x):     (batch, channels_in, nx_in, ny_in)
        Output shape:           (batch, channels_out, nx_out, ny_out)

        The input resolution is determined by x.shape[-2:].
        The output resolution is determined by self.s_outputspace (falls back to the input resolution).

        colloc_xy, weights:     (Circle domain only) optional collocation points (n_points, 2) and
                                quadrature weights (n_points,). When supplied, x is a point cloud of
                                shape (batch, channels_in, n_points) [or (batch, channels_in, 1, n_points)]
                                and the output is evaluated at colloc_xy.
        """
        point_mode = (self.domain == 'Circle' and colloc_xy is not None and weights is not None)

        # Accept (batch, ch, 1, n_points) from the 4D pipeline in point mode
        if point_mode and x.dim() == 4 and x.shape[2] == 1:
            x = x.squeeze(2)

        x_res = x.shape[-2:]

        # Project onto the Dirichlet Laplacian eigenbasis, then apply the linear map
        coeff = self.project(x, colloc_xy=colloc_xy, weights=weights)  # (batch, n_in)
        batch = coeff.shape[0]
        coeff = self.regression(coeff)

        # Synthesize the output function from the predicted coefficients
        out_res = self.s_outputspace if self.s_outputspace is not None else tuple(x_res)
        if self.domain == 'Square':
            coeff = coeff.reshape(batch, self.d_out, self.modes1, self.modes2)
            x = Lap_eigfunc_sum_sq_2d(coeff, tuple(out_res))
        else:
            coeff = coeff.reshape(batch, self.d_out, self.modes1, 2 * self.modes2)
            if point_mode:
                x = Lap_eigfunc_sum_circle_2d(coeff, None, radius=self.circle_radius, eval_xy=colloc_xy)
                if x.dim() == 3:
                    x = x.unsqueeze(2)  # (batch, d_out, n_points) -> (batch, d_out, 1, n_points)
            else:
                x = Lap_eigfunc_sum_circle_2d(
                    coeff, tuple(out_res), radius=self.circle_radius, extent=self.circle_extent,
                )

        return x

    def project(self, x, colloc_xy=None, weights=None):
        """
        Project function(s) onto the Dirichlet Laplacian eigenbasis and flatten the
        coefficients across channels and modes.

        Input shape (of x):     (batch, channels, nx_in, ny_in)  [grid mode]
                                (batch, channels, n_points)      [Circle point mode]
                                (batch, channels, 1, n_points)   [Circle point mode, 4D pipeline]
        Output shape:           (batch, channels * n_modes)
        """
        point_mode = (self.domain == 'Circle' and colloc_xy is not None and weights is not None)
        if point_mode and x.dim() == 4 and x.shape[2] == 1:
            x = x.squeeze(2)

        if self.domain == 'Square':
            coeff = get_Lap_eigfunc_sq_proj_2d(x, self.modes1, self.modes2)  # (batch, ch, modes1, modes2)
        else:
            coeff = get_Lap_eigfunc_circle_proj_2d(
                x, self.modes1, self.modes2, radius=self.circle_radius,
                extent=self.circle_extent, colloc_xy=colloc_xy, weights=weights,
            )  # (batch, ch, modes1, 2*modes2)

        return coeff.reshape(coeff.shape[0], -1)

    @torch.no_grad()
    def optimize(self, x, y, lam=0.0, colloc_xy=None, weights=None):
        """
        Fit the linear map deterministically by solving regularized (ridge) least squares
        in the eigenfunction-coefficient space, rather than by SGD.

        Let X be the (N, n_in) matrix of projected input coefficients and Y the (N, n_out)
        matrix of projected output coefficients over the N training samples. This solves

            min_B  || X B - Y ||_F^2 + lam * || B ||_F^2

        via the regularized normal equations  B = (X^T X + lam I)^-1 X^T Y, and writes the
        result into self.regression (weight = B^T). When self.bias is True, X is augmented
        with a column of ones and the bias row is left unregularized.

        Args
            x       (tensor): input functions, (N, d_in, nx, ny) [or point cloud in Circle point mode]
            y       (tensor): target functions, (N, d_out, nx, ny) [or point cloud in Circle point mode]
            lam     (float):  ridge regularization strength (>= 0)
            colloc_xy, weights: (Circle point mode only) collocation points and quadrature weights,
                                applied to both x and y when projecting.

        Returns
            self (for chaining).
        """
        # Project inputs and targets to flattened coefficient matrices, solve in double precision
        X = self.project(x, colloc_xy=colloc_xy, weights=weights).double()   # (N, n_in)
        Y = self.project(y, colloc_xy=colloc_xy, weights=weights).double()   # (N, n_out)

        if X.shape[1] != self.n_in or Y.shape[1] != self.n_out:
            raise ValueError(
                f"projected shapes {tuple(X.shape)} / {tuple(Y.shape)} are inconsistent with "
                f"n_in={self.n_in}, n_out={self.n_out}; check d_in/d_out and modes."
            )

        n_feat = self.n_in
        if self.bias:
            ones = torch.ones(X.shape[0], 1, dtype=X.dtype, device=X.device)
            X = torch.cat((X, ones), dim=1)                                 # (N, n_in + 1)

        if lam > 0:
            # Regularized normal equations: (X^T X + lam * R) B = X^T Y, R = I but 0 on the bias row
            A = X.transpose(0, 1) @ X                                        # (n_feat[+1], n_feat[+1])
            reg = lam * torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
            if self.bias:
                reg[n_feat, n_feat] = 0.0                                    # do not penalize the bias
            A = A + reg
            rhs = X.transpose(0, 1) @ Y                                      # (n_feat[+1], n_out)
            beta = torch.linalg.solve(A, rhs)                               # (n_feat[+1], n_out)
        else:
            # Ordinary least squares (lam = 0). lstsq returns the minimum-norm solution when
            # the system is underdetermined (N < n_features), where the normal equations are
            # singular. Solved on CPU so the rank-revealing 'gelsd' driver is available
            # regardless of the model's device.
            beta = torch.linalg.lstsq(X.cpu(), Y.cpu(), driver='gelsd').solution
            beta = beta.to(X.device)                                        # (n_feat[+1], n_out)

        # Write into the nn.Linear (which computes x @ weight^T + bias)
        w_dtype = self.regression.weight.dtype
        weight = beta[:n_feat].transpose(0, 1).contiguous().to(w_dtype)      # (n_out, n_in)
        self.regression.weight.copy_(weight)
        if self.bias:
            self.regression.bias.copy_(beta[n_feat].to(w_dtype))            # (n_out,)

        return self

    @torch.no_grad()
    def relative_error(self, x, y, loss_func=None, colloc_xy=None, weights=None, bcs=None):
        """
        Average relative L2 error of the model on (x, y), computed the same way as
        train_fno.py / train_dno.py: an LpLoss relative L2 norm, averaged over samples.

        Args
            x, y    (tensor): inputs and targets, shaped as the training scripts expect
                              ((N, d_in, nx, ny) / (N, d_out, nx, ny), or Circle point clouds).
            loss_func:        an LpLoss / LpLossMasked instance (so the caller can supply mesh
                              quadrature weights or an interior mask, matching train_dno.py).
                              Defaults to a plain uniform-grid LpLoss.
            colloc_xy, weights: (Circle point mode) collocation points and quadrature weights.
            bcs     (tensor): optional boundary values added to the prediction before comparison
                              (out + bcs vs y), matching the BC convention in the training scripts.

        Returns
            float: the mean relative L2 error.
        """
        out = self.forward(x, colloc_xy=colloc_xy, weights=weights)
        if bcs is not None:
            out = out + bcs
        if loss_func is None:
            loss_func = LpLoss(size_average=True, reduction=True)
        return loss_func(out, y).item()

    def set_outputspace_resolution(self, s=None):
        """
        Helper to set desired output space resolution of the model at any time.
        Unlike the FNO/DNO, the regression model synthesizes directly at the target
        resolution, so no torus padding is applied.
        """
        if s is None:
            self.s_outputspace = None
        else:
            self.s_outputspace = tuple(s)
