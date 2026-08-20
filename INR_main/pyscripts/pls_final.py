"""
PLS implementation for weight space classification.
PLS iteratively finds a specified number of orthogonal axes that best correlate with the labels. The data can then be projected onto those orthogonal axes.
"""

import torch
import matplotlib.pyplot as plt
from contrastive_subspace_final import to_data_basis
import numpy as np
chunkSize = 2000

def pls(X, y, k):
    """X (N, D) raw features, y (N,) in {0, 1}. Returns R (D, k).

    Project new data with  Z = (X_new - X_mean) @ R.
    Scores T = X R have orthogonal columns; R itself is not orthonormal
    (QR it if you need an orthonormal frame).
    """
    Xm = X.mean(0)
    Xd = X - Xm

    # Rotate into the span of the data to reduce its dimensionality and make it full rank
    _, preprocess_rotation, Xd = to_data_basis(Xd)

    yd = y.float() - y.float().mean()

    W = torch.zeros(Xd.shape[1], k, dtype=Xd.dtype, device=Xd.device) # (D, k)
    P = torch.zeros_like(W) # (D, k)

    x_totalVar = torch.norm(Xd).item() ** 2
    y_totalVar = torch.norm(yd).item() ** 2

    x_expvars = []
    y_expvars = []

    for a in range(k):
        w = Xd.T @ yd                      # direction of max covariance with y (D, )
        w = w / w.norm()
        t = Xd @ w                         # scores (N, )
        p = Xd.T @ t / (t @ t)             # X loadings (D, )
        q = yd.T @ t / (t @ t)             # y loadings (1, )

        # Deflate the input to remove what this component explains
        Xd -= torch.outer(t, p)      # t @ p.T gives the reconstruction in the image space of t, the subtraction gives the orthogonal residual
        yd -= t * q

        expVar_x = torch.norm(Xd).item() ** 2  # least squares error, i.e. norm of the orthogonal component across all weights
        expVar_y = torch.norm(yd).item() ** 2
        x_expvars.append(100 * (x_totalVar - expVar_x)/x_totalVar)
        y_expvars.append(100 * (y_totalVar - expVar_y)/y_totalVar)

        W[:, a], P[:, a] = w, p


    # rotate weights so they apply to the ORIGINAL X, not the deflated one
    R = W @ torch.linalg.inv(P.T @ W)

    R, _ = torch.linalg.qr(R)

    # Plot the explained variance spectrum for x and y
    plt.plot(np.arange(1, k + 1), np.array(x_expvars), label="X")
    plt.plot(np.arange(1, k + 1), np.array(y_expvars), label="Y")
    plt.xlabel("Component Number")
    plt.ylabel("Explained variance proportion")
    plt.title("Explained variance spectrum for PLS on INR Weights")
    plt.legend(loc='best')
    plt.savefig("screeplot_pls.png")

    return Xm, preprocess_rotation, R