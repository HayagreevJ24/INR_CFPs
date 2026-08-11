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

import numpy as np
import matplotlib.pyplot as plt
import torch

metricsDir = "/home/hayagjey/INR_CFPs/INR_main/PCA_assets"


def dual_pca(Wtr, Wheld, n_components): # PCA via the dual Gram (avoids the D x D cov)
    mu = Wtr.mean(0)
    Xtr = Wtr.sub_(mu)
    ev, U = torch.linalg.eigh(Xtr @ Xtr.T)
    ev, U = torch.clip(ev.flip(-1), 0, None), U.flip(-1)
    A = U / torch.sqrt(ev + 1e-12)
    V = (Xtr.T @ A[:, :n_components])
    del A

    scores_tr = U[:, :n_components] * torch.sqrt(ev[:n_components] + 1e-12)
    scores_held = {
        c: (Wheld[c] - mu) @ V[:, :n_components] for c in Wheld
    }

    explained_var_prop = (ev[:n_components] * 100)/ev.sum()

    return explained_var_prop, scores_tr, scores_held, V, mu


def to_data_basis(X):
    """Rotate into the span of the data. LOSSLESS -- this is a change of basis,
    not a selection. The dropped directions have exactly zero variance across
    every sample. Exists only because Delta would otherwise be D x D.

    X (N, D) -> (mean (D,), V (D, r), Xr (N, r)) with r = N - 1.
    """
    r = min(len(X) - 1, X.shape[1]) # extract as many components as the rank

    _, rotated_X, _, V, mean = dual_pca(X, {}, r)

    # _, _, V = torch.pca_lowrank(Xc, q=r, center=False, niter=4)
    return mean, V, rotated_X


def cov(X):
    Xc = X.sub_(X.mean(0), 0)
    S = Xc.T @ Xc / (len(X) - 1)
    return 0.5 * (S + S.T)


def _balance(Xh, Xd, seed=0):
    """Equal group sizes -- unequal ones bias the covariance comparison."""
    if len(Xh) == len(Xd):
        return Xh, Xd
    m = min(len(Xh), len(Xd))
    dev = Xh.device
    g = torch.Generator(device=dev).manual_seed(seed)
    return (Xh[torch.randperm(len(Xh), generator=g, device=dev)[:m]],
            Xd[torch.randperm(len(Xd), generator=g, device=dev)[:m]])

def noise_floor(Xr, y, alpha=0.0, n_perm=10):
    """Largest |eigenvalue| of Delta arising from PERMUTED labels.

    Anatomy cancels from E[Delta] but not from its sampling fluctuation: the
    error in Sigma_hat scales with the variance level itself, so the tails of
    Delta are filled by exactly the nuisance the method assumes away. Directions
    below this floor are noise fitted to the sample -- they will look
    discriminative in training and generalize at chance. THIS IS THE GATE.
    """
    floors = []
    for i in range(n_perm):
        g = torch.Generator(device=Xr.device).manual_seed(i)
        yp = y[torch.randperm(len(y), generator=g, device=Xr.device)]
        Xh, Xd = _balance(Xr[yp == 0], Xr[yp == 1])
        e = torch.linalg.eigvalsh(cov(Xd) - cov(Xh))
        print(f"Permutation {i}: Max eigenvalue: {e.max()}; Min eigenvalue: {e.min()}")
        floors.append(e.abs().max())
    return torch.stack(floors).max().item()


def build_frame(Xr, y, k=50, ridge=1e-3, alpha=0.0, gate=True):
    """Xr (N, r) in the data basis, y in {0 healthy, 1 diseased}.

    Returns (W (n_kept, r) orthonormal rows, eigvals (r,) ascending).

    k is a CAP, not a target: tail directions below the permutation noise floor
    are dropped, so W may have fewer than k rows. If it comes back with only the
    mean direction, the second-order signal is not recoverable at this sample
    size -- use regularized LDA or PLS with small k instead of forcing 50.

    Encode with  Z = Xr @ W.T.  Map back to input space with  W @ V.T.
    """
    Xd, Xh = _balance(Xr[y == 0], Xr[y == 1]) # 0 is disease, 1 is normal

    Sh, Sd = cov(Xh), cov(Xd)
    eigvals, V = torch.linalg.eigh(Sd - Sh)  # ascending, V orthonormal

    # Mean shift, whitened so the gap is measured in units of local spread --
    # otherwise it points along whichever high-variance direction the two
    # sample means happened to differ on. Sbar is rank-deficient (r = N-1 from
    # N points in two groups), hence the ridge.
    Sbar = 0.5 * (Sh + Sd)
    Sbar += ridge * torch.diagonal(Sbar).mean() * torch.eye(
        len(Sbar), dtype=Sbar.dtype, device=Sbar.device)
    w = torch.linalg.solve(Sbar, Xd.mean(0) - Xh.mean(0))[:, None]

    tau = noise_floor(Xr, y, alpha) if gate else 0.0
    print(f"|noise floor| = {tau}")
    n_low = min((k - 1) // 2, int((eigvals < -tau).sum()))
    n_high = min(k - 1 - n_low, int((eigvals > tau).sum()))

    cols = [w]
    if n_low:
        cols.append(V[:, :n_low])
    if n_high:
        cols.append(V[:, len(V) - n_high:])
    W = torch.cat(cols, dim=1)

    Q, _ = torch.linalg.qr(W)  # w first, so QR preserves it exactly

    # Eigenvalue visualization
    #----------------------------------------------------------------------------------------------------------
    import matplotlib.pyplot as plt
    import numpy as np
    import os

    # 1. Convert to numpy for analysis and plotting
    ev_np = eigvals.detach().cpu().numpy()
    total_ev = len(ev_np)

    # 2. Define the bulk threshold (1% of the maximum absolute eigenvalue)
    scale = np.abs(ev_np).max()
    threshold = 0.01 * scale

    # 3. Create masks for the tails and the bulk
    neg_thresh = ev_np < -threshold # for all eigenvalues outside the 1% threshold
    pos_thresh = ev_np > threshold
    neg_mask = ev_np < -tau # Final, chosen eigenvalues
    pos_mask = ev_np > +tau
    zero_mask = (ev_np >= -threshold) & (ev_np <= threshold)

    # Summary statistics
    n_zero = zero_mask.sum()
    n_neg_thresh = neg_thresh.sum()
    n_pos_thresh = pos_thresh.sum()
    n_neg_chosen = neg_mask.sum()
    n_pos_chosen = pos_mask.sum()

    min_ev = ev_np[0]
    max_ev = ev_np[-1]

    # 4. Print stats to console
    print(f"\n--- Contrastive PCA Eigenvalue Spectrum ---")
    print(f"Most negative EV (Healthy > DR): {min_ev:.4f}")
    print(f"Most positive EV (DR > Healthy): {max_ev:.4f}")
    print(f"Negative tail: {n_neg_thresh} features ({n_neg_thresh/total_ev*100:.1f}%)")
    print(f"Negative chosen: {n_neg_chosen} features ({n_neg_chosen / total_ev * 100:.1f}%)")
    print(f"Positive tail: {n_pos_thresh} features ({n_pos_thresh/total_ev*100:.1f}%)")
    print(f"Positive chosen: {n_pos_chosen} features ({n_pos_chosen / total_ev * 100:.1f}%)")
    print(f"Zero bulk:     {n_zero} features ({n_zero/total_ev*100:.1f}%)")
    print(f"-------------------------------------------\n")

    # 5. Build the visualization
    plt.figure(figsize=(12, 7))

    # Scatter plot the regions
    plt.scatter(np.where(zero_mask)[0], ev_np[zero_mask], color='gray', s=10, alpha=0.3, label=f'Bulk (~0 variance diff)')
    plt.scatter(np.where(neg_thresh)[0], ev_np[neg_thresh], color='blue', s=15, alpha=0.1, label=f'Lower Tail')
    plt.scatter(np.where(pos_thresh)[0], ev_np[pos_thresh], color='red', s=15, alpha=0.1, label=f'Upper Tail')
    plt.scatter(np.where(neg_mask)[0], ev_np[neg_mask], color='blue', s=15, alpha=0.9, label=f'Lower selected')
    plt.scatter(np.where(pos_mask)[0], ev_np[pos_mask], color='red', s=15, alpha=0.9, label=f'Upper selected')

    # Draw thresholds
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    plt.axhline(y=threshold, color='gray', linestyle='--', linewidth=0.5)
    plt.axhline(y=-threshold, color='gray', linestyle='--', linewidth=0.5)
    plt.axhline(y=tau, color='gray', linestyle='-.', linewidth=0.5, label='Maximum permutation eigenvalues')
    plt.axhline(y=-tau, color='gray', linestyle='-.', linewidth=0.5)


    # Highlight the boundaries of the selected 'k' components
    # Based on your slicing: V[:, :n_low + 1] and V[:, len(V) - (k - 1 - n_low):]
    n_bottom_selected = n_low + 1
    n_top_selected = k - 1 - n_low
    plt.axvline(x=n_bottom_selected, color='black', linestyle=':', alpha=0.8, label='Selection Boundary')
    plt.axvline(x=total_ev - n_top_selected, color='black', linestyle=':', alpha=0.8)

    plt.title("Contrastive Subspace Scree Plot (Sd - Sh)")
    plt.xlabel("Component Index (Sorted Ascending)")
    plt.ylabel("Eigenvalue (Variance Discrepancy)")
    plt.legend(loc='upper left')

    # Add a text box with the raw data
    stats_text = (f"Total Dimensions: {total_ev}\n"
                  f"Min EV: {min_ev:.4f}\n"
                  f"Max EV: {max_ev:.4f}\n"
                  f"- Threshold: {n_neg_thresh} ({n_neg_thresh/total_ev*100:.1f}%)\n"
                  f"(Chosen: {n_neg_chosen})\n"
                  f"+ Threshold: {n_pos_thresh} ({n_pos_thresh/total_ev*100:.1f}%)\n"
                  f"(Chosen: {n_pos_chosen})\n"
                  f"Bulk: {n_zero} ({n_zero/total_ev*100:.1f}%)\n"
                  f"Total features chosen: {n_neg_chosen + n_pos_chosen}")

    plt.text(0.95, 0.05, stats_text, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='bottom', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))

    # 6. Save the plot
    save_dir = metricsDir
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, "screeplot_contrastive.png"), dpi=300, bbox_inches='tight')
    plt.close()

    return Q.T.contiguous(), eigvals, V, w, tau


def getKDEPlots(Xr, y, eigvals, w, V, tau):
    # Ensure the eigenvalues are sorted
    import random
    import seaborn as sns
    from scipy.stats import kurtosis, skew
    eigvals, _ = torch.sort(eigvals)

    bulkThreshold = 0.01 * eigvals.abs().max()

    plotDict = {
        "lowTail_aboveNoiseFloor": {
            "idx": random.choice(torch.where(eigvals < -tau)[0].tolist())
        },
        "lowTail_belowNoiseFloor": {
            "idx": random.choice(torch.where((eigvals >= -tau) & (eigvals < -bulkThreshold))[0].tolist())
        },
        "bulk": {
            "idx": random.choice(torch.where((eigvals >= -bulkThreshold) & (eigvals < bulkThreshold))[0].tolist())
        },
        "highTail_belowNoiseFloor": {
            "idx": random.choice(torch.where((eigvals >= bulkThreshold) & (eigvals < tau))[0].tolist())
        },
        "highTail_aboveNoiseFloor": {
            "idx": random.choice(torch.where(eigvals >= tau)[0].tolist())
        }
    }
    # Gather the components and form an orthogonal basis
    basis = [w]
    for eigType in plotDict:
        eigenvector = V[:, plotDict[eigType]["idx"]]
        basis.append(eigenvector.unsqueeze(-1))
    basis = torch.cat(basis, dim=1)
    basis_orth, _ = torch.linalg.qr(basis)

    ldaScores = (Xr @ basis_orth[:, 0]).cpu().numpy()  # (m, )
    scores_d = ldaScores[y == 0]
    scores_h = ldaScores[y == 1]
    class_labels = ["DR" if label == 0 else "Healthy" for label in y]
    sns.kdeplot(
        x=ldaScores,
        hue=class_labels,
        fill=True,
        common_norm=False,  # norm them class wise, otherwise DR will dominate
        alpha=0.5,
        palette={"Healthy": "blue", "DR": "red"}
    )

    plt.title(f"KDE Plot: LDA component")
    plt.xlabel("Projected Scores")
    plt.ylabel("Density")


    stats_text = (
        f"Metric   | Healthy | DR\n"
        f"---------------------------\n"
        f"Mean     | {np.mean(scores_h):>7.4f} | {np.mean(scores_d):>7.4f}\n"
        f"Variance | {np.var(scores_h):>7.4f} | {np.var(scores_d):>7.4f}\n"
        f"Skewness | {skew(scores_h):>7.4f} | {skew(scores_d):>7.4f}\n"
        f"Kurtosis | {kurtosis(scores_h):>7.4f} | {kurtosis(scores_d):>7.4f}"
    )

    plt.text(0.02, 0.96, stats_text, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', horizontalalignment='left',
             family='monospace',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.85, edgecolor='gray'))

    # Save and clear
    plt.savefig(f"{metricsDir}/LDA_KDE.png", dpi=300, bbox_inches='tight')
    plt.clf()


    for i, eigType in enumerate(plotDict):
        idx = plotDict[eigType]["idx"]
        eigenvector = basis_orth[:, i + 1]

        scores = (Xr @ eigenvector).cpu().numpy()
        scores_d = scores[y == 0]
        scores_h = scores[y == 1]

        sns.kdeplot(
            x=scores,
            hue=class_labels,
            fill=True,
            common_norm=False, # norm them class wise, otherwise DR will dominate
            alpha=0.5,
            palette={"Healthy": "blue", "DR": "red"}
        )

        plt.title(f"KDE Plot: {eigType} (Eigenvalue: {eigvals[idx]:.4f})")
        plt.xlabel("Projected Scores")
        plt.ylabel("Density")

        stats_text = (
            f"Metric   | Healthy | DR\n"
            f"---------------------------\n"
            f"Mean     | {np.mean(scores_h):>7.4f} | {np.mean(scores_d):>7.4f}\n"
            f"Variance | {np.var(scores_h):>7.4f} | {np.var(scores_d):>7.4f}\n"
            f"Skewness | {skew(scores_h):>7.4f} | {skew(scores_d):>7.4f}\n"
            f"Kurtosis | {kurtosis(scores_h):>7.4f} | {kurtosis(scores_d):>7.4f}"
        )

        plt.text(0.02, 0.96, stats_text, transform=plt.gca().transAxes, fontsize=10,
                 verticalalignment='top', horizontalalignment='left',
                 family='monospace',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.85, edgecolor='gray'))

        # Save and clear
        plt.savefig(f"{metricsDir}/{eigType}_KDE.png", dpi=300, bbox_inches='tight')
        plt.clf()


def contrastive_pca_main(Xtr: torch.Tensor,ytr: torch.Tensor, Xheld: dict, yheld: dict, k:int):
    # Main function
    # Xtr is (m_tr, n) with m_tr << n
    # ytr is (m_tr, n)
    torch.manual_seed(42)
    # Rotate into the span of the training data
    trainingMeans, rotation_eigenvectors, training_rotated = to_data_basis(Xtr)
    # training_rotated.shape is (m_tr, m_tr - 1)
    # rotation_eigenvectors.shape is (n, m_tr - 1)
    projection_eigenvectors, training_eigenvalues, raw_eigenvectors, raw_LDA, training_tau = build_frame(training_rotated, ytr, k)

    # projection_eigenvectors has shape (k, m_tr - 1)

    # Project the training rotated training data
    training_proj = training_rotated @ projection_eigenvectors.T
    # shape (m_tr, k) --> classifier

    # Preprocess the holdout sets: center, rotate, and project
    held_proj = {
        dictKey: ((Xheld[dictKey].to("cuda") - trainingMeans) @ rotation_eigenvectors) @ projection_eigenvectors.T
        for dictKey in Xheld
    }

    getKDEPlots((Xheld["test"].to("cuda") - trainingMeans) @ rotation_eigenvectors, yheld["test"], training_eigenvalues, raw_LDA, raw_eigenvectors, training_tau)

    return training_proj, held_proj