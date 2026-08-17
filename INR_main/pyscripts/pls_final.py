"""
PLS implementation for weight space classification.
PLS iteratively finds a specified number of orthogonal axes that best correlate with the labels. The data can then be projected onto those orthogonal axes.
"""

import torch
chunkSize = 2000

def pls(X, y, k):
    """X (N, D) raw features, y (N,) in {0, 1}. Returns R (D, k).

    Project new data with  Z = (X_new - X_mean) @ R.
    Scores T = X R have orthogonal columns; R itself is not orthonormal
    (QR it if you need an orthonormal frame).
    """
    Xm = X.mean(0)
    Xd = X - Xm
    yd = y.float() - y.float().mean()

    W = torch.zeros(X.shape[1], k, dtype=Xd.dtype, device=Xd.device) # (D, k)
    P = torch.zeros_like(W) # (D, k)

    for a in range(k):
        w = Xd.T @ yd                      # direction of max covariance with y (D, )
        w = w / w.norm()
        t = Xd @ w                         # scores (N, )
        p = Xd.T @ t / (t @ t)             # loadings (D, )

        # Deflate the input to remove what this component explains
        for i in range(0, Xd.shape[0], chunkSize):
            # For each chunk, compute the outer product
            chunkOuterProduct = torch.outer(t[i:i+chunkSize], p) # (chunkSize, D)
            Xd[i:i+chunkSize, :] -= chunkOuterProduct

        yd = yd - (yd @ t) / (t @ t) * t
        W[:, a], P[:, a] = w, p


    # rotate weights so they apply to the ORIGINAL X, not the deflated one
    R = W @ torch.linalg.inv(P.T @ W)

    R, _ = torch.linalg.qr(R)

    return Xm, R