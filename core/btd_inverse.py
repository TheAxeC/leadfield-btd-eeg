"""
Flavor B: Lead-field-constrained Block-Term Decomposition for EEG source imaging.

The forward model is  M = L S + noise, with
    L : (C, N)   lead field   (C channels, N candidate source locations, fixed orientation)
    S : (N, T)   source amplitudes.

Instead of solving the inverse one time sample at a time (eLORETA / MNE / LCMV),
we exploit that evoked / multi-trial EEG is naturally a 3-way tensor

    M : (C, T, K)    channels x time x trials(/segments/frequencies)

and model it as a sum of R rank-(L_r, L_r, 1) block terms whose *spatial* factor is
forced to live in source space through the lead field and to be row-sparse:

    M  ~  sum_r   [ (L G_r) B_r^T ]  o  c_r            (o = outer product on mode 3)

      G_r : (N, L_r)   row-sparse source distribution of block r   <-- the reconstruction
      B_r : (T, L_r)   temporal subspace of block r
      c_r : (K,)       trial / profile loading of block r

Why this and not a per-sample inverse:
  * the temporal subspace B_r and trial loading c_r act as an unsupervised "anchor":
    only scalp patterns that are consistent across time and trials get a source map,
    which denoises the ill-posed inverse before it is solved;
  * rank-(L_r, L_r, 1) BTD is essentially unique (De Lathauwer) under mild conditions,
    so blocks are separated WITHOUT the independence (ICA) or orthogonality assumptions
    that other source-separation-then-localize pipelines rely on;
  * row-sparsity over G_r gives the sparse solution that motivated the Sparse eLORETA work,
    here obtained jointly with the temporal model rather than as a screening pre-step.

Estimation is greedy/deflationary (one block at a time), mirroring the BTTR algorithm
(Faes, Camarrone & Van Hulle, IEEE TNNLS 2022): extract the dominant block, subtract it,
repeat. Within a block we run constrained ALS:
    c_r        : least squares on the mode-3 unfolding
    B_r        : least squares given the spatial factor
    G_r        : ISTA / proximal gradient with row (group) soft-thresholding given B_r
"""

import numpy as np


# ----------------------------------------------------------------------------- helpers
def _weighted_average_matrix(M, c):
    """Collapse the trial mode with weights c -> C x T matrix  sum_k c_k M[:,:,k] / ||c||^2."""
    denom = float(c @ c)
    if denom < 1e-300:
        return np.zeros(M.shape[:2])
    return np.tensordot(M, c, axes=([2], [0])) / denom


def _row_soft_threshold(G, thresh):
    """Group soft-threshold each row of G (group = the L_r columns of one source)."""
    norms = np.linalg.norm(G, axis=1, keepdims=True)
    scale = np.maximum(0.0, 1.0 - thresh / np.maximum(norms, 1e-300))
    return G * scale


# ----------------------------------------------------------------------------- one block
def _fit_block(M, L, LtL, Lr, lam, n_als=60, n_ista=25, tol=1e-6, seed=0,
               LtL_norm=None, mask=None):
    """
    Fit a single rank-(Lr, Lr, 1) block to tensor M (C,T,K) with spatial factor L @ G,
    G row-sparse.  Returns G (N,Lr), B (T,Lr), c (K,), and the reconstruction tensor.
    """
    C, T, K = M.shape
    N = L.shape[1]
    rng = np.random.default_rng(seed)
    # spectral norm of LtL is constant across ALS iterations -- compute once
    # (the SVD of an N x N matrix is the dominant cost when N is large, e.g. BEM)
    if LtL_norm is None:
        LtL_norm = np.linalg.norm(LtL, 2)

    # init c from dominant trial direction, B random, G zero
    M3 = M.reshape(C * T, K, order="F")          # mode-3 unfolding (C*T x K)
    _, _, Vt = np.linalg.svd(M3, full_matrices=False)
    c = Vt[0]
    c = c / (np.linalg.norm(c) + 1e-12)
    B = rng.standard_normal((T, Lr))
    G = np.zeros((N, Lr))

    # Lipschitz step for the G update: grad has operator (LtL) x (B^T B)
    Mbar = _weighted_average_matrix(M, c)         # C x T
    prev = np.inf
    for it in range(n_als):
        Mbar = _weighted_average_matrix(M, c)     # C x T  (target for A B^T, A = L G)

        # ---- update G (source maps) by proximal gradient on  ||Mbar - L G B^T||^2 + lam*sum_n||G_n||
        BtB = B.T @ B
        # step size from spectral norms (LtL_norm precomputed; BtB is Lr x Lr, cheap)
        step = 1.0 / (LtL_norm * (np.linalg.norm(BtB, 2) + 1e-12) + 1e-12)
        LtMb = L.T @ (Mbar @ B)                   # N x Lr  (data term, constant during ISTA)
        for _ in range(n_ista):
            grad = LtL @ G @ BtB - LtMb
            G = _row_soft_threshold(G - step * grad, step * lam)
            if mask is not None:                  # anti-reselection: forbid claimed sources
                G[mask] = 0.0
        A = L @ G                                 # C x Lr spatial factor

        # ---- update B given A:  min ||Mbar - A B^T||  -> B = Mbar^T A (A^T A)^-1
        AtA = A.T @ A
        if np.linalg.norm(AtA) < 1e-300:
            break
        B = Mbar.T @ A @ np.linalg.pinv(AtA)

        # ---- update c on mode-3:  block C x T matrix is A B^T ; c_k = <M[:,:,k], ABt>/||ABt||^2
        ABt = A @ B.T
        nrm = float(np.sum(ABt * ABt))
        if nrm < 1e-300:
            break
        c = np.tensordot(M, ABt, axes=([0, 1], [0, 1])) / nrm

        # ---- convergence on relative residual
        recon = np.multiply.outer(ABt, c)         # C x T x K
        res = np.linalg.norm(M - recon) / (np.linalg.norm(M) + 1e-12)
        if abs(prev - res) < tol:
            break
        prev = res

    A = L @ G
    recon = np.multiply.outer(A @ B.T, c)
    return G, B, c, recon


def _block_als_step(M, L, LtL, LtL_norm, G, B, c, lam, n_ista=25):
    """One warm-started constrained-ALS sweep on M for a single block (G, B, c)."""
    Mbar = _weighted_average_matrix(M, c)
    BtB = B.T @ B
    step = 1.0 / (LtL_norm * (np.linalg.norm(BtB, 2) + 1e-12) + 1e-12)
    LtMb = L.T @ (Mbar @ B)
    for _ in range(n_ista):
        G = _row_soft_threshold(G - step * (LtL @ G @ BtB - LtMb), step * lam)
    A = L @ G
    AtA = A.T @ A
    if np.linalg.norm(AtA) < 1e-300:
        return G, B, c
    B = Mbar.T @ A @ np.linalg.pinv(AtA)
    ABt = A @ B.T
    nrm = float(np.sum(ABt * ABt))
    if nrm < 1e-300:
        return G, B, c
    c = np.tensordot(M, ABt, axes=([0, 1], [0, 1])) / nrm
    return G, B, c


def _joint_refit(M, L, LtL, LtL_norm, blocks, lams, n_outer=25, n_ista=25):
    """
    Joint refit of all R blocks by block-coordinate descent, initialised from the
    deflation result.  Deflation alone is greedy and can leave two blocks on the same
    (dominant) source; refitting each block against the residual of *all the others*
    lets the blocks redistribute onto distinct generators.  This is the joint-BTD step
    that the deflation only approximates.
    """
    R = len(blocks)
    Gs = [b["G"].copy() for b in blocks]
    Bs = [b["B"].copy() for b in blocks]
    cs = [b["c"].copy() for b in blocks]

    def recon(r):
        return np.multiply.outer((L @ Gs[r]) @ Bs[r].T, cs[r])

    recons = [recon(r) for r in range(R)]
    for _ in range(n_outer):
        for r in range(R):
            resid = M - sum(recons[q] for q in range(R) if q != r)
            Gs[r], Bs[r], cs[r] = _block_als_step(
                resid, L, LtL, LtL_norm, Gs[r], Bs[r], cs[r], lams[r], n_ista=n_ista)
            recons[r] = recon(r)
    return [dict(G=Gs[r], B=Bs[r], c=cs[r]) for r in range(R)]


# ----------------------------------------------------------------------------- public API
class LeadfieldBTD:
    """
    Lead-field-constrained rank-(L,L,1) BTD source imaging.

    Parameters
    ----------
    L : (C, N) ndarray         lead field (fixed orientation)
    n_blocks : int | "auto"    number of block terms R to extract (deflation); "auto"
                               stops at the variance-explained elbow (see fit_tol)
    block_rank : int           L_r, temporal/spatial rank within each block (1 = CPD-like)
    sparsity : float           controls row-sparsity (0..1, fraction of the data-driven
                               lambda_max); higher = sparser source maps
    """

    def __init__(self, L, n_blocks=3, block_rank=1, sparsity=0.1,
                 n_als=60, n_ista=25, seed=0, fit_tol=0.02, max_blocks=8,
                 pos=None, exclude_mm=25.0, refit=25):
        self.L = np.asarray(L, float)
        self.LtL = self.L.T @ self.L
        self.LtL_norm = np.linalg.norm(self.LtL, 2)   # constant; computed once
        self.n_blocks = n_blocks                       # int, or "auto"
        self.block_rank = block_rank
        self.sparsity = sparsity
        self.n_als = n_als
        self.n_ista = n_ista
        self.seed = seed
        self.fit_tol = fit_tol     # "auto": stop when a block adds < fit_tol variance
        self.max_blocks = max_blocks
        # diversification: forbid a new block from re-selecting an already-claimed
        # source neighbourhood during deflation (needs source positions); then a joint
        # refit lets blocks settle onto distinct generators.
        self.pos = None if pos is None else np.asarray(pos, float)
        self.exclude_mm = exclude_mm
        self.refit = refit         # joint block-coordinate ALS sweeps after deflation
        self.blocks_ = []          # list of dicts: G, B, c, recon
        self.fit_ratio_ = []       # variance explained added per block

    def fit(self, M):
        """M : (C, T, K) sensor tensor."""
        M = np.asarray(M, float)
        C, T, K = M.shape
        total = np.linalg.norm(M)
        residual = M.copy()
        self.blocks_ = []
        self.fit_ratio_ = []

        # "auto": keep deflating until a block explains < fit_tol of the data
        # (an elbow on the cumulative variance-explained curve), up to max_blocks;
        # otherwise extract exactly n_blocks. Default benchmarks use a fixed count.
        auto = (self.n_blocks == "auto")
        n_max = self.max_blocks if auto else self.n_blocks
        prev_fit = 0.0
        claimed = np.zeros(self.L.shape[1], dtype=bool)   # anti-reselection mask
        lams = []

        for r in range(n_max):
            if np.linalg.norm(residual) <= 1e-12 * total:
                break
            # data-driven lambda_max for this residual, scaled by self.sparsity
            Mbar0 = _weighted_average_matrix(residual,
                                             np.ones(K) / np.sqrt(K))
            lam_max = np.max(np.linalg.norm(self.L.T @ Mbar0, axis=1)) + 1e-12
            lam = self.sparsity * lam_max

            mask = claimed if (self.pos is not None and claimed.any()) else None
            G, B, c, recon = _fit_block(
                residual, self.L, self.LtL, self.block_rank, lam,
                n_als=self.n_als, n_ista=self.n_ista, seed=self.seed + r,
                LtL_norm=self.LtL_norm, mask=mask)

            added = np.linalg.norm(recon) / (total + 1e-12)
            if added < 1e-8:
                break
            residual = residual - recon
            cum_fit = 1.0 - np.linalg.norm(residual) / (total + 1e-12)
            # variance-explained gain of this block (cumulative fit is on the norm
            # scale, so square to read it as an explained-variance fraction)
            gain = cum_fit ** 2 - prev_fit ** 2
            self.blocks_.append(dict(G=G, B=B, c=c))
            self.fit_ratio_.append(cum_fit)
            lams.append(lam)
            if auto and r > 0 and gain < self.fit_tol:
                # this block was not worth keeping -> drop it and stop
                self.blocks_.pop()
                self.fit_ratio_.pop()
                lams.pop()
                break
            prev_fit = cum_fit
            # mark this block's peak neighbourhood as claimed (diverse next block)
            if self.pos is not None:
                pk = int(np.argmax(np.linalg.norm(G, axis=1)))
                claimed |= (np.linalg.norm(self.pos - self.pos[pk], axis=1)
                            < self.exclude_mm)

        # joint refit: let the greedily-placed blocks redistribute onto distinct sources
        if self.refit and len(self.blocks_) > 1:
            self.blocks_ = _joint_refit(M, self.L, self.LtL, self.LtL_norm,
                                        self.blocks_, lams, n_outer=self.refit,
                                        n_ista=self.n_ista)
        return self

    # -------- source-space readouts
    def source_power(self):
        """Per-source power summed over all blocks -> (N,) activity map."""
        N = self.L.shape[1]
        p = np.zeros(N)
        for blk in self.blocks_:
            G = blk["G"]                          # N x Lr
            # power of source n in this block = ||G[n,:]||^2 * energy of (B c)
            energy = (np.linalg.norm(blk["B"]) ** 2) * (np.linalg.norm(blk["c"]) ** 2)
            p += (np.sum(G * G, axis=1)) * energy
        return p

    def detection_map(self, block_thresh=0.5):
        """
        Per-source *detection* map: each block's magnitude map is normalised to its own
        maximum and reduced to its focal part (values below `block_thresh` of that
        block's max are zeroed), then the blocks are pooled by taking the maximum.

        Because each block is a separately identified component, this gives every
        recovered source comparable weight regardless of amplitude -- the tensor-method
        analogue of a beamformer's per-location normalisation -- so weaker simultaneous
        sources are not buried under the strongest one (as they are in a raw energy map),
        while the per-block focal thresholding keeps the pooled map sparse. This is the
        readout for *locating* multiple sources; `source_power` remains the readout for
        relative amplitude.
        """
        N = self.L.shape[1]
        det = np.zeros(N)
        for blk in self.blocks_:
            m = np.linalg.norm(blk["G"], axis=1)
            mx = m.max()
            if mx > 0:
                mm = m / mx
                mm[mm < block_thresh] = 0.0
                det = np.maximum(det, mm)
        return det

    def block_source_maps(self):
        """List of (N,) per-block source magnitude maps (||row||_2)."""
        return [np.linalg.norm(blk["G"], axis=1) for blk in self.blocks_]

    def block_time_courses(self):
        """List of (T,) dominant temporal signatures per block."""
        return [blk["B"][:, 0] if blk["B"].shape[1] else blk["B"].ravel()
                for blk in self.blocks_]

    def reconstruct_sources(self):
        """
        Full source x time estimate S_hat (N, T), trial-averaged.
        S_hat = sum_r G_r B_r^T  (mean trial loading folded in).
        """
        N = self.L.shape[1]
        T = self.blocks_[0]["B"].shape[0] if self.blocks_ else 0
        S = np.zeros((N, T))
        for blk in self.blocks_:
            cbar = float(np.mean(blk["c"]))
            S += cbar * (blk["G"] @ blk["B"].T)
        return S
