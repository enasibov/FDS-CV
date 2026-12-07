"""
Validity indices for fuzzy density-based partitions.

F-DBCV : membership-weighted generalisation of DBCV integrated over alpha-cuts (f_dbcv)

Input: an n x n distance matrix D and an n x k membership matrix U (row sums <= 1;
the remainder is the noise degree). No coordinates are needed; the dimension m is a parameter.

Edge-case rules follow hdbscan.validity (the implementation of Moulavi et al., 2014),
so that the comparison is exact:
  * Zero distances do not enter the core-distance sum (duplicate points).
  * If the MST has no internal node (degree > 1), DSC is the largest MST edge
    and the first node is used for DSPC.
"""
import numpy as np


# ---------------------------------------------------------------- helpers
def prim_mst(W):
    """Prim MST of the complete graph, O(n^2). Returns an array of (i, j, w) edges."""
    n = W.shape[0]
    if n < 2:
        return np.zeros((0, 3))
    in_tree = np.zeros(n, bool)
    in_tree[0] = True
    best = W[0].copy()
    parent = np.zeros(n, int)
    best[0] = np.inf
    edges = []
    for _ in range(n - 1):
        cand = np.where(in_tree, np.inf, best)
        v = int(np.argmin(cand))
        edges.append((parent[v], v, cand[v]))
        in_tree[v] = True
        upd = (~in_tree) & (W[v] < best)
        best[upd] = W[v][upd]
        parent[upd] = v
    return np.array(edges, dtype=float)


def weighted_core_distance(D, w, m):
    """core(x) = ( sum_{y!=x} w_y d(x,y)^-m / sum_{y!=x} w_y )^(-1/m).
    Zero distances do not contribute to the numerator (same rule as hdbscan)."""
    with np.errstate(divide="ignore"):
        inv = np.where(D > 0, D, np.inf) ** (-float(m))
    num = inv @ w - np.diag(inv) * w          # diagonal is 0 already
    den = w.sum() - w
    out = np.full(D.shape[0], np.inf)
    ok = (den > 0) & (num > 0)
    out[ok] = (num[ok] / den[ok]) ** (-1.0 / m)
    out[(den > 0) & (num == 0)] = 0.0
    return out


def _internal(edges, size):
    if size < 2:
        return np.arange(size), np.zeros((0, 3))
    deg = np.bincount(edges[:, :2].astype(int).ravel(), minlength=size)
    nodes = np.where(deg > 1)[0]
    if len(nodes) == 0:
        nodes = np.array([0])
    sel = np.isin(edges[:, 0], nodes) & np.isin(edges[:, 1], nodes)
    int_edges = edges[sel] if sel.any() else edges
    return nodes, int_edges


# ---------------------------------------------------------------- DBCV core
def _mst_edges(mr, Draw, mst):
    """mst='lex'  : Prim, ties in d_mr broken lexicographically by the raw distance (R_lex)
       mst='prim' : Prim, ties broken by index order
       mst='hdbscan': re-implementation of the MST and internal-node rule of hdbscan.validity
                      (default; agrees with the common reference implementation)"""
    if mst == "prim":
        return prim_mst(mr)
    if mst == "lex":
        scale = Draw.max() if Draw.size and Draw.max() > 0 else 1.0
        W = mr + 1e-9 * mr.max() * (Draw / scale)
        e = prim_mst(W)
        if len(e):
            e[:, 2] = mr[e[:, 0].astype(int), e[:, 1].astype(int)]
        return e
    raise ValueError(mst)


def _level_score(D, members, cores, n, mst="hdbscan"):
    """members: list of point indices per cluster; cores: (n,) core distances per cluster.
    Level score in DBCV form (denominator n)."""
    clusters = [j for j, idx in enumerate(members) if len(idx) >= 2]
    if len(clusters) < 2:
        return 0.0
    info = {}
    for j in clusters:
        idx = members[j]
        c = cores[j][idx]
        Dj = D[np.ix_(idx, idx)]
        mr = np.maximum(Dj, np.maximum(c[:, None], c[None, :]))
        np.fill_diagonal(mr, 0.0)
        if mst == "hdbscan":
            from hdbscan.validity import internal_minimum_spanning_tree
            mr_h = mr.copy(); np.fill_diagonal(mr_h, c)
            nodes, int_edges = internal_minimum_spanning_tree(mr_h)
            nodes = np.asarray(nodes)
        else:
            edges = _mst_edges(mr, Dj, mst)
            nodes, int_edges = _internal(edges, len(idx))
        dsc = int_edges[:, 2].max()
        info[j] = (idx[nodes], c[nodes], dsc)
    total = 0.0
    for j in clusters:
        a_idx, a_core, dsc = info[j]
        dspc = np.inf
        for l in clusters:
            if l == j:
                continue
            b_idx, b_core, _ = info[l]
            mr = np.maximum(D[np.ix_(a_idx, b_idx)],
                            np.maximum(a_core[:, None], b_core[None, :]))
            dspc = min(dspc, mr.min())
        denom = max(dspc, dsc)
        v = 0.0 if denom == 0 else (dspc - dsc) / denom
        total += len(members[j]) / n * v
    return total


def dbcv_crisp(D, labels, m, mst="hdbscan"):
    """DBCV for crisp labels (noise = -1). Our own implementation; the crisp case of F-DBCV."""
    n = len(labels)
    ks = [k for k in np.unique(labels) if k >= 0]
    members = [np.where(labels == k)[0] for k in ks]
    cores = []
    for idx in members:
        w = np.zeros(n); w[idx] = 1.0
        cores.append(weighted_core_distance(D, w, m))
    return _level_score(D, members, cores, n, mst)


# ---------------------------------------------------------------- F-DBCV
def f_dbcv(D, U, m, alpha0=0.5, grid=None, return_curve=False, mst="hdbscan"):
    """F-DBCV. grid=None: exact integral (all distinct membership levels);
    grid=L: L equally spaced levels in (alpha0, 1] (right-endpoint rule)."""
    U = np.asarray(U, float)
    n, k = U.shape
    assert alpha0 >= 0.5, "alpha0 must be >= 1/2 (disjoint cuts)"
    cores = [weighted_core_distance(D, U[:, j], m) for j in range(k)]
    if grid is None:
        levels = np.unique(U[(U > alpha0) & (U <= 1.0)])
    else:
        levels = alpha0 + (1 - alpha0) * np.arange(1, grid + 1) / grid
    if len(levels) == 0:
        return (0.0, [], []) if return_curve else 0.0
    prev = alpha0
    total = 0.0
    vals = []
    for a in levels:
        members = [np.where(U[:, j] >= a - 1e-12)[0] for j in range(k)]
        v = _level_score(D, members, cores, n, mst)
        vals.append(v)
        total += (a - prev) * v
        prev = a
    res = total / (1 - alpha0)
    return (res, levels, np.array(vals)) if return_curve else res


def coverage(U, alpha0=0.5):
    mx = np.asarray(U).max(axis=1)
    return np.mean(np.clip(mx - alpha0, 0, None) / (1 - alpha0))


# ---------------------------------------------------------------- minimax distance (for the FJP-like candidates)
def minimax_distance(W):
    """d*(x,y): minimum over all paths of the largest edge = largest edge on the MST path
    = cophenetic distance of the single-linkage hierarchy. O(n^2)."""
    from scipy.cluster.hierarchy import linkage, cophenet
    from scipy.spatial.distance import squareform
    n = W.shape[0]
    if n < 2:
        return np.zeros((n, n))
    W = np.array(W, float)
    fin = np.isfinite(W)
    if not fin.all():
        W[~fin] = (W[fin].max() if fin.any() else 1.0) * 1e6
    np.fill_diagonal(W, 0.0)
    W = np.maximum(W, W.T)
    return squareform(cophenet(linkage(squareform(W, checks=False), method="single")))


# ---------------------------------------------------------------- baseline indices
def fuzzy_silhouette_euclid(D, U, gamma=1.0):
    """Campello-Hruschka fuzzy silhouette (raw distance, argmax labels)."""
    U = np.asarray(U, float)
    lab = U.argmax(axis=1)
    from sklearn.metrics import silhouette_samples
    s = silhouette_samples(D, lab, metric="precomputed")
    srt = np.sort(U, axis=1)
    w = (srt[:, -1] - srt[:, -2]) ** gamma
    return (w * s).sum() / w.sum()


def defuzzify(U, tau=0.0):
    """argmax label; a point whose largest membership is below tau is noise (-1)."""
    U = np.asarray(U, float)
    lab = U.argmax(axis=1)
    lab[U.max(axis=1) < tau] = -1
    lab[U.max(axis=1) == 0] = -1
    return lab


def crisp_to_U(labels):
    ks = [k for k in np.unique(labels) if k >= 0]
    U = np.zeros((len(labels), len(ks)))
    for j, k in enumerate(ks):
        U[labels == k, j] = 1.0
    return U


# ---------------------------------------------------------------- FDS (fuzzy density silhouette)
def minimax_distance_prim(W):
    """Same d* computed independently: Prim MST + tree traversal (used to verify minimax_distance)."""
    n = W.shape[0]
    edges = prim_mst(W)
    adj = [[] for _ in range(n)]
    for a, b, w in edges:
        adj[int(a)].append((int(b), w)); adj[int(b)].append((int(a), w))
    out = np.zeros((n, n))
    for s in range(n):
        stack = [s]; seen = np.zeros(n, bool); seen[s] = True
        while stack:
            v = stack.pop()
            for u, w in adj[v]:
                if not seen[u]:
                    seen[u] = True
                    out[s, u] = max(out[s, v], w)
                    stack.append(u)
    return out


def silhouette_values(ds, lab):
    """Classical silhouette of every point for crisp labels `lab` under the distance matrix `ds`
    (points alone in their cluster get 0)."""
    ks, inv = np.unique(lab, return_inverse=True)
    if len(ks) < 2:
        return np.zeros(len(lab))
    O = np.zeros((len(lab), len(ks))); O[np.arange(len(lab)), inv] = 1.0
    S = ds @ O
    cnt = O.sum(axis=0)
    r = np.arange(len(lab))
    own = cnt[inv] - 1
    a = np.where(own > 0, S[r, inv] / np.maximum(own, 1), 0.0)
    M = S / cnt[None, :]
    M[r, inv] = np.inf
    b = M.min(axis=1)
    mx = np.maximum(a, b)
    return np.where((own > 0) & (mx > 0), (b - a) / np.where(mx > 0, mx, 1), 0.0)


def fds(D, U, m, alpha0=0.5, grid=20, return_curve=False):
    """FDS, the fuzzy density silhouette (alpha-cut minimax silhouette, Definition 1 / Algorithm 1).
    For each level a: S_a = {i : max_j u_ij >= a} (cuts are disjoint for a > 1/2), label = argmax.
    Core distances are the membership-weighted ones of Eq. (1) (cluster-specific, alpha-independent);
    the mutual-reachability graph and its minimax distance are built on S_a only (points outside are removed).
    W^a = (1/n) sum_{i in S_a} s_i^a ;  FDS = (1/(1-alpha0)) * integral W^a da.
    grid=None: exact integral over the distinct membership levels; grid=L: L equally spaced levels."""
    U = np.asarray(U, float)
    n, k = U.shape
    cores = np.column_stack([weighted_core_distance(D, U[:, j], m) for j in range(k)])
    mx = U.max(axis=1); lab = U.argmax(axis=1)
    if grid is None:
        levels = np.unique(mx[(mx > alpha0) & (mx <= 1.0)])
    else:
        levels = alpha0 + (1 - alpha0) * np.arange(1, grid + 1) / grid
    prev, total, vals = alpha0, 0.0, []
    for a in levels:
        S = np.where(mx >= a - 1e-12)[0]
        v = 0.0
        if len(S) >= 2 and len(np.unique(lab[S])) >= 2:
            c = cores[S, lab[S]]
            mr = np.maximum(D[np.ix_(S, S)], np.maximum(c[:, None], c[None, :]))
            np.fill_diagonal(mr, 0.0)
            v = silhouette_values(minimax_distance(mr), lab[S]).sum() / n
        vals.append(v)
        total += (a - prev) * v
        prev = a
    res = total / (1 - alpha0)
    return (res, levels, np.array(vals)) if return_curve else res


def fds_crisp(D, U, m, tau=0.5):
    """Crisp counterpart of FDS (minimax mutual-reachability silhouette, Proposition 2), computed on the
    labels obtained by thresholding U at tau (points with max membership < tau become noise)."""
    U = np.asarray(U, float)
    lab = defuzzify(U, tau)
    C = np.zeros_like(U)
    ok = lab >= 0
    C[np.where(ok)[0], lab[ok]] = 1.0
    return fds(D, C, m, grid=1)


def fds_v1(D, U, m, gamma=1.0, return_parts=False):
    """FDS-v1 (baseline of Section IV-C): minimax distance built once on all points; memberships are used
    only as weights (u_p - u_q)^gamma; the result is multiplied by the mean total membership."""
    U = np.asarray(U, float)
    n, k = U.shape
    eta = 1 - U.sum(axis=1)
    core = weighted_core_distance(D, 1 - eta, m)
    mr = np.maximum(D, np.maximum(core[:, None], core[None, :]))
    np.fill_diagonal(mr, 0.0)
    ds = minimax_distance(mr)
    num = ds @ U
    den = U.sum(axis=0)[None, :] - U
    with np.errstate(invalid="ignore", divide="ignore"):
        delta = np.where(den > 0, num / den, np.inf)
    order = np.argsort(-U, axis=1)
    p, q = order[:, 0], order[:, 1]
    r = np.arange(n)
    a = delta[r, p]
    dd = delta.copy(); dd[r, p] = np.inf
    b = dd.min(axis=1)
    mxab = np.maximum(a, b)
    s = np.where((mxab > 0) & np.isfinite(mxab), (b - a) / mxab, 0.0)
    w = (U[r, p] - U[r, q]) ** gamma
    fs = (w * s).sum() / w.sum() if w.sum() > 0 else 0.0
    cov = np.mean(1 - eta)
    return (fs * cov, fs, cov) if return_parts else fs * cov
