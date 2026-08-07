"""
Contrastive subspace for two-group classification in very high dimensions.

Assumes anatomical (nuisance) variability is the same in both groups:

    Sigma_h = Sigma_anat + Sigma_h,spec
    Sigma_d = Sigma_anat + Sigma_d,spec
    Delta   = Sigma_d - Sigma_h = Sigma_d,spec - Sigma_h,spec

Anatomy cancels exactly, whatever its magnitude. Delta is symmetric, so eigh
gives an orthonormal basis whose eigenvalue is the variance discrepancy along
each direction:

    ~ 0   both groups spread alike -> no second-order signal -> discard (bulk)
    > 0   disease spreads more     -> keep (upper tail)
    < 0   healthy spreads more     -> keep (lower tail)

Tail directions have equal means, so a LINEAR head cannot use them -- the
optimal boundary there is quadratic. They are for the MLP.

Covariances are mean-subtracted, so Delta is blind to a mean shift. That is
added as the LDA direction Sigma_bar^-1 (mu_d - mu_h), rank 1 for a binary
label. Use severity grades for more.

Standing assumption: the groups differ only in their first two moments. A
direction with equal mean AND equal variance is taken to carry no signal.
Violated by e.g. a bimodal diseased group at matched variance.

Caveat: INR weights carry permutation/scaling symmetries. Unless the INRs were
fitted from a shared init, much of the apparent variance is symmetry noise and
every covariance here estimates the wrong object (so does plain PCA).
"""

import torch
import utils_local
from dataset_generator import DatasetDB

# def dual_pca(Wtr, Wheld, n_components): # PCA via the dual Gram (avoids the D x D cov)
#     mu = Wtr.mean(0); Xtr = Wtr - mu
#     ev, U = torch.linalg.eigh(Xtr @ Xtr.T)
#     ev, U = torch.clip(ev.flip(-1), 0, None), U.flip(-1)
#     A = U / torch.sqrt(ev + 1e-12)
#     V = (Xtr.T @ A)
#
#     scores_tr = U[:, :n_components] * torch.sqrt(ev[:n_components] + 1e-12)
#     scores_held = {
#         c: (Wheld[c] - mu) @ V[:, :n_components] for c in Wheld
#     }
#
#     explained_var_prop = (ev[:n_components] * 100)/ev.sum()
#
#     return explained_var_prop, scores_tr, scores_held, V[:, :n_components]


def dual_pca(Wtr_cpu, Wheld_cpu, n_components, chunk_size=2000):
    # 1. Center the data on the CPU
    mu = Wtr_cpu.mean(0)
    Xtr_cpu = Wtr_cpu - mu

    N, D = Xtr_cpu.shape

    # 2. Compute the (N, N) Gram Matrix efficiently on the GPU
    print("Computing Gram matrix on GPU...")
    G_gpu = torch.zeros((N, N), device="cuda")

    for i in range(0, N, chunk_size):
        X_chunk_1 = Xtr_cpu[i: i + chunk_size].to("cuda", non_blocking=True)
        for j in range(0, N, chunk_size):
            X_chunk_2 = Xtr_cpu[j: j + chunk_size].to("cuda", non_blocking=True)
            G_gpu[i: i + chunk_size, j: j + chunk_size] = X_chunk_1 @ X_chunk_2.T
            del X_chunk_2
        del X_chunk_1
    torch.cuda.empty_cache()

    # 3. Eigendecomposition on the GPU (Gram matrix is small enough to fit)
    ev, U = torch.linalg.eigh(G_gpu)
    ev, U = torch.clip(ev.flip(-1), 0, None), U.flip(-1)
    A_gpu = U / torch.sqrt(ev + 1e-12)

    # 4. Compute V (Right Singular Vectors) by streaming to GPU
    print("Computing V on GPU...")
    V_gpu = torch.zeros((D, n_components), device="cuda")
    A_sliced = A_gpu[:, :n_components]

    for i in range(0, N, chunk_size):
        X_chunk = Xtr_cpu[i: i + chunk_size].to("cuda", non_blocking=True)
        A_chunk = A_sliced[i: i + chunk_size]
        V_gpu += X_chunk.T @ A_chunk
        del X_chunk
    torch.cuda.empty_cache()

    # 5. Project Training Scores
    scores_tr = U[:, :n_components] * torch.sqrt(ev[:n_components] + 1e-12)

    # 6. Project Held-out Scores
    scores_held = {}
    for c in Wheld_cpu:
        Wheld_c_cpu = Wheld_cpu[c] - mu
        # Multiply on GPU
        scores_held[c] = (Wheld_c_cpu.to("cuda") @ V_gpu).cpu()

    explained_var_prop = (ev[:n_components] * 100) / ev.sum()

    return explained_var_prop.cpu(), scores_tr.cpu(), scores_held, V_gpu.cpu()

def to_data_basis(X):
    """Rotate into the span of the data. LOSSLESS -- this is a change of basis,
    not a selection. The dropped directions have exactly zero variance across
    every sample. Exists only because Delta would otherwise be D x D.

    X (N, D) -> (mean (D,), V (D, r), Xr (N, r)) with r = N - 1.
    """
    mean = X.mean(0)
    Xc = X - mean
    r = min(len(X) - 1, X.shape[1]) # extract as many components as the rank


    _, _, _, V = dual_pca(Xc, {}, r)

    # _, _, V = torch.pca_lowrank(Xc, q=r, center=False, niter=4)
    return mean, V, Xc @ V


def cov(X):
    Xc = X - X.mean(0)
    S = Xc.T @ Xc / (len(X) - 1)
    return 0.5 * (S + S.T)


def build_frame(Xr, y, k=50, ridge=1e-3):
    """Xr (N, r) in the data basis, y in {0 healthy, 1 diseased}.

    Returns (W (k, r) orthonormal rows, eigvals (r,) ascending).
    Encode with  Z = Xr @ W.T.  Map back to input space with  W @ V.T.
    """
    Xh, Xd = Xr[y == 0], Xr[y == 1]
    if len(Xh) != len(Xd):  # unequal sizes bias the covariance comparison
        m = min(len(Xh), len(Xd))
        g = torch.Generator(device=Xr.device).manual_seed(0)
        Xh = Xh[torch.randperm(len(Xh), generator=g, device=Xr.device)[:m]]
        Xd = Xd[torch.randperm(len(Xd), generator=g, device=Xr.device)[:m]]

    Sh, Sd = cov(Xh), cov(Xd)
    eigvals, V = torch.linalg.eigh(Sd - Sh)     # ascending, V orthonormal

    # Mean shift, whitened so the gap is measured in units of local spread --
    # otherwise it points along whichever high-variance direction the two
    # sample means happened to differ on. Sbar is rank-deficient (r = N-1 from
    # N points in two groups), hence the ridge.
    Sbar = 0.5 * (Sh + Sd)
    Sbar += ridge * torch.diagonal(Sbar).mean() * torch.eye(
        len(Sbar), dtype=Sbar.dtype, device=Sbar.device)
    w = torch.linalg.solve(Sbar, Xd.mean(0) - Xh.mean(0))[:, None]

    n_low = (k - 1) // 2
    W = torch.cat([w, V[:, :n_low], V[:, len(V) - (k - 1 - n_low):]], dim=1)
    Q, _ = torch.linalg.qr(W)                   # w first, so QR preserves it exactly
    return Q.T.contiguous(), eigvals


if __name__ == "__main__":
    torch.manual_seed(0)

    # Data loading boilerplate code
    # Dataset and directory setup
    pickleDir = utils_local.getFilePath("high", False, "INR", "DB", None, "pickle", "local")
    metricsDir = "/home/hayagjey/Desktop/INR_CFPs/INR_main/PCA_assets"
    datasetObject = DatasetDB.from_pkl(str(pickleDir / "dbConfig.pkl"))

    # Use the API to get INR feature vectors for train, and test.
    dataloaderDict = datasetObject.getDataLoaders(
        pipelineConfig={
            "pipelineType": "INR",
            "modality": "featureVectors",
            "activationType": "wire",
            "modelType": None,
            "upsamplingType": None,
            "pretrained": None
        },
        batchSize=16,
        device="cpu"
    )

    X, y, _, _ = dataloaderDict["train"].values()
    X = torch.from_numpy(X.T).to("cpu")  # (N, D)
    y = torch.from_numpy(y).to("cpu") # (N, ) N is samples and D is features here



    D, N, k = 3000, 400, 20

    mean, V, Xr = to_data_basis(X)
    W, eigvals = build_frame(Xr, y, k=k)
    Z = Xr @ W.T                                # (N, k) -> classifier head

    scale = eigvals.abs().max()
    print("rank r = %d, eigvals in [%.1f, %.1f]" % (Xr.shape[1], eigvals.min(), eigvals.max()))
    print("bulk (|eig| < 1%% of max): %.1f%%" % ((eigvals.abs() < 0.01 * scale).float().mean() * 100))
    print("orth err %.1e, codes %s" % ((W @ W.T - torch.eye(k)).abs().max(), tuple(Z.shape)))

# Check the eigenvalue spectrum before trusting the frame: you want a dense bulk
# near zero with two separated tails. A smoothly decaying spectrum with no bulk
# means the shared/specific split isn't there and the anatomy assumption fails
# (in which case use the ratio form, Sigma_d v = lam Sigma_h v, which is
# scale-free but needs shrinkage).
#
# Set k from the noise floor rather than by hand: permute y, rebuild, and take
# the largest |eigenvalue| that arises by chance as the threshold.
