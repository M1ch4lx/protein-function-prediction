"""CAFA-style evaluation of protein function predictors on an ontology (here: the EC tree).

Metrics: protein-centric Fmax (+ coverage), IC-weighted Fmax, Smin, term-centric AUC,
all with paired bootstrap over benchmark proteins.
"""
import re

import numpy as np
import pandas as pd

THRESHOLDS = np.round(np.arange(0.01, 1.0001, 0.01), 2)   # CAFA: 0.01 … 1.00


# ----------------------------------------------------------------------------- ontology
class Ontology:
    """Terms with parent links, CAFA style. The root is never scored."""

    def __init__(self, parents, root):
        self.root = root
        self.parents = {t: set(p) for t, p in parents.items()}
        self.terms = sorted(t for t in self.parents if t != root)
        self.index = {t: i for i, t in enumerate(self.terms)}
        self._anc = {}
        # A[i, j] = True if terms[j] is an ancestor of terms[i] or terms[i] itself (root excluded)
        self.A = np.zeros((len(self.terms), len(self.terms)), dtype=bool)
        for t in self.terms:
            for a in self.ancestors(t):
                self.A[self.index[t], self.index[a]] = True

    def ancestors(self, t):
        if t not in self._anc:
            out = {t}
            for p in self.parents[t]:
                if p != self.root:
                    out |= self.ancestors(p)
            self._anc[t] = out
        return self._anc[t]

    def labels(self, annotations):
        """List of term sets → propagated boolean matrix [n_proteins, n_terms]."""
        Y = np.zeros((len(annotations), len(self.terms)), dtype=bool)
        for i, terms in enumerate(annotations):
            for t in terms:
                Y[i] |= self.A[self.index[t]]
        return Y

    def propagate(self, S):
        """Scores [n, n_terms] → each term gets the max of its own and its descendants' scores."""
        S = np.asarray(S, dtype=float)
        out = S.copy()
        for i in range(len(self.terms)):
            out[:, i] = S[:, self.A[:, i]].max(axis=1)
        return out

    def information_accretion(self, Y):
        """ia(t) = -log2 P(t | all parents of t) from propagated labels, add-one smoothed."""
        ia = np.zeros(len(self.terms))
        for t, i in self.index.items():
            par = [self.index[p] for p in self.parents[t] if p != self.root]
            has_par = Y[:, par].all(axis=1) if par else np.ones(len(Y), dtype=bool)
            ia[i] = -np.log2((Y[has_par, i].sum() + 1) / (has_par.sum() + 2))
        return ia


def ec_ontology(ec_numbers, root='EC'):
    """EC numbers ('3', '2.7.11.1', '1.1.-.-') → Ontology; each term's parent is its prefix."""
    parents = {root: set()}
    for ec in ec_numbers:
        parts = [p for p in str(ec).split('.') if p not in ('-', '')]
        for k in range(1, len(parts) + 1):
            parents['.'.join(parts[:k])] = {'.'.join(parts[:k - 1]) if k > 1 else root}
    return Ontology(parents, root)


# ----------------------------------------------------------------------------- metrics
def protein_curves(S, Y, ia, thresholds=THRESHOLDS):
    """Per-protein precision / recall / ru / mi at every threshold. Arrays [n, k]."""
    P = S[:, :, None] >= thresholds[None, None, :]
    Yk = Y[:, :, None]
    out = {'cov': P.any(axis=1)}
    for key, w in (('', np.ones(S.shape[1])), ('w', ia)):
        wk = w[None, :, None]
        tp = ((P & Yk) * wk).sum(axis=1)
        npred = (P * wk).sum(axis=1)
        ntrue = (Y * w).sum(axis=1)[:, None]
        out[key + 'prec'] = np.divide(tp, npred, out=np.zeros_like(tp), where=npred > 0)
        out[key + 'rec'] = np.divide(tp, ntrue, out=np.zeros_like(tp), where=ntrue > 0)
        if key == 'w':
            out['ru'] = ntrue - tp
            out['mi'] = npred - tp
    return out


def summarize(pc, W, thresholds=THRESHOLDS):
    """Aggregate per-protein curves with protein weights W [B, n] → scalars and curves per row."""
    W = np.atleast_2d(W).astype(float)
    n = W.sum(axis=1, keepdims=True)
    ncov = W @ pc['cov']
    rows = np.arange(len(W))
    res = {'coverage_curve': ncov / n}
    for key in ('', 'w'):
        pr = np.divide(W @ (pc[key + 'prec'] * pc['cov']), ncov,
                       out=np.full(ncov.shape, np.nan), where=ncov > 0)
        rc = (W @ pc[key + 'rec']) / n
        with np.errstate(invalid='ignore', divide='ignore'):
            f = np.where(pr + rc > 0, 2 * pr * rc / (pr + rc), 0.0)
        f = np.where(np.isnan(pr), np.nan, f)
        best = np.argmax(np.where(np.isnan(f), -1, f), axis=1)
        res[key + 'pr'], res[key + 'rc'] = pr, rc
        res[key + 'Fmax'] = f[rows, best]
        res[key + 'tau'] = thresholds[best]
        if key == '':
            res['coverage'] = res['coverage_curve'][rows, best]
    ru, mi = (W @ pc['ru']) / n, (W @ pc['mi']) / n
    s = np.sqrt(ru ** 2 + mi ** 2)
    res['ru'], res['mi'] = ru, mi
    res['Smin'] = s.min(axis=1)
    res['Smin_tau'] = thresholds[s.argmin(axis=1)]
    return res


def weighted_auc(s, y, W):
    """ROC AUC of scores s vs binary y for every row of protein weights W [B, n] (ties count 1/2)."""
    W = np.atleast_2d(W).astype(float)
    uniq, g = np.unique(s, return_inverse=True)
    G = np.zeros((len(s), len(uniq)))
    G[np.arange(len(s)), g] = 1                  # protein → score group
    pos = (W * y) @ G                            # [B, groups], groups in ascending score
    neg = (W * ~y) @ G
    neg_below = np.cumsum(neg, axis=1) - neg
    num = (pos * (neg_below + 0.5 * neg)).sum(axis=1)
    den = pos.sum(axis=1) * neg.sum(axis=1)
    return np.divide(num, den, out=np.full(len(W), np.nan), where=den > 0)


def term_auc(S, Y, W):
    """Term-centric AUC: mean over terms of the per-term AUC, for each row of W."""
    aucs = np.stack([weighted_auc(S[:, j], Y[:, j], W) for j in range(Y.shape[1])], axis=1)
    return np.nanmean(aucs, axis=1), aucs


def bootstrap_weights(n, n_boot, seed):
    """Bootstrap resamples as count matrix [n_boot, n]."""
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    W = np.zeros((n_boot, n))
    np.add.at(W, (np.repeat(np.arange(n_boot), n), idx.ravel()), 1)
    return W


def evaluate(Y, predictors, ia, n_boot=1000, seed=42, thresholds=THRESHOLDS):
    """Score every predictor on one benchmark with shared (paired) bootstrap resamples.

    Y: propagated truth [n, m]; predictors: {name: propagated scores [n, m]}.
    Returns (table, curves, boots): one table row per predictor, point-estimate curves,
    and bootstrap arrays per predictor (Fmax, wFmax, Smin, AUC).
    """
    n = len(Y)
    ones, W = np.ones((1, n)), bootstrap_weights(n, n_boot, seed)
    rows, curves, boots = [], {}, {}
    for name, S in predictors.items():
        pc = protein_curves(S, Y, ia, thresholds)
        point, bs = summarize(pc, ones, thresholds), summarize(pc, W, thresholds)
        auc_point, per_term = term_auc(S, Y, ones)
        bs['AUC'] = term_auc(S, Y, W)[0]
        curves[name] = {**point, 'term_auc': per_term[0]}
        boots[name] = {k: bs[k] for k in ('Fmax', 'wFmax', 'Smin', 'AUC')}
        row = {'Predictor': name, 'n': n}
        for k, v in (('Fmax', point['Fmax'][0]), ('wFmax', point['wFmax'][0]),
                     ('Smin', point['Smin'][0]), ('AUC', auc_point[0])):
            lo, hi = np.nanpercentile(bs[k], [2.5, 97.5])
            row.update({k: v, f'{k} lo': lo, f'{k} hi': hi})
        row.update({'τ (Fmax)': point['tau'][0], 'Coverage': point['coverage'][0]})
        rows.append(row)
    return pd.DataFrame(rows), curves, boots


def win_probability(boots, metric='Fmax', higher_is_better=True):
    """Share of bootstrap resamples in which each predictor is the best one on this benchmark."""
    names = list(boots)
    M = np.stack([boots[k][metric] for k in names], axis=1)
    M = np.where(np.isnan(M), -np.inf if higher_is_better else np.inf, M)
    best = M.argmax(axis=1) if higher_is_better else M.argmin(axis=1)
    return pd.Series(np.bincount(best, minlength=len(names)) / len(M), index=names, name=f'P(best {metric})')


# ----------------------------------------------------------------------------- new-enzyme benchmark
def load_unseen_pool(fasta_dir, seen_ids, seen_seqs, max_residues=1022):
    """All UniProt FASTA records not among the seen proteins, QC as in clustering.ipynb.

    One row per unique sequence; `ec` holds every EC class the sequence is listed under (multi-label).
    """
    from Bio import SeqIO

    records = []
    for path in sorted(fasta_dir.glob('uniprotkb_ec_*_AND_reviewed_true_*.fasta')):
        ec_class = int(re.search(r'uniprotkb_ec_([1-7])_AND_', path.name).group(1))
        for rec in SeqIO.parse(path, 'fasta'):
            records.append({'id': rec.id, 'sequence': str(rec.seq).upper().replace(' ', ''),
                            'ec_class': ec_class})
    pool = pd.DataFrame(records)
    allowed = set('ACDEFGHIKLMNPQRSTVWYUBZOX')
    pool = pool[pool['sequence'].map(lambda s: bool(s) and len(s) <= max_residues and set(s) <= allowed)]
    pool = (pool.groupby('sequence')
                .agg(id=('id', 'first'), ec=('ec_class', lambda s: tuple(sorted(set(s)))))
                .reset_index())
    return pool[~pool['id'].isin(seen_ids) & ~pool['sequence'].isin(seen_seqs)]
