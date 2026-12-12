"""Photometry-only extinction fit for giants (HGE Problem 1, v0).

For each star the colors J-H, H-Ks, H-W1, H-W2 are modelled as

    c = C_c(Teff, [M/H]) + A_K * k_c

with C_c the calibrated intrinsic loci (data/loci_v0.fits) and k_c the mean
extinction ratios (data/photfit_v0.json). A_K is solved analytically at every
(Teff, [M/H]) grid point; the most likely grid point (MAP, with a Gaussian
[M/H] prior) is returned. No spectroscopic input is needed.

Colors with a missing or unusable band are dropped per star (J missing ->
no J-H, W1 brighter than w1_min or missing -> no H-W1, ...). H and W2 are
required; W2 is corrected for the unWISE bright-star bias for 7 < W2 < 8.4.

Blind-test performance on APOGEE giants (W2 > 7, W1 > 8.5, errors < 0.05):
A_K bias <= 0.005 mag above 3700 K, +0.016 at 3500-3700 K, +0.035..0.042 below
3500 K; 4.6% of stars off by > 0.1 mag (RJCE: 26%). Faint photometry and
missing J are not yet tested. Giants only: dwarfs are not modelled.
"""
import json
import os

import numpy as np
from astropy.table import Table

from .loci import DATA_DIR, load_loci

FLAGS = {
    'W2_BRIGHT': 1,        # W2 < w2_min: not fit
    'NO_W1': 2,            # H-W1 dropped (W1 missing or brighter than w1_min)
    'NO_J': 4,             # J-H dropped
    'NO_KS': 8,            # H-Ks dropped
    'TEFF_LOW_EDGE': 16,   # fit at the cool edge of the grid: star may be cooler than calibrated
    'TEFF_HIGH_EDGE': 32,  # fit at the warm edge of the grid
    'DUST_EXCESS': 64,     # (W1-W2)0 > 0: circumstellar dust likely; A_K includes it
    'BAD_CHI2': 128,       # chi2_min / n_colors > 5: colors not fit by a reddened giant
    'NOT_FIT': 256,        # fewer than 2 usable colors, or H/W2 missing
}


class PhotFit:
    def __init__(self, loci_path=None, config_path=None):
        cfg_path = config_path or os.path.join(DATA_DIR, 'photfit_v0.json')
        with open(cfg_path) as fh:
            self.cfg = cfg = json.load(fh)
        self.loci = load_loci(loci_path) if loci_path else load_loci()
        self.colors = cfg['colors']
        self.K = np.array([cfg['excess_ratio_to_hw2'][c] for c in self.colors]) / cfg['rjce_coef']
        self.sig_int = np.array([cfg['sig_int'][c] for c in self.colors])
        t0, t1, dt = cfg['teff_grid']
        m0, m1, dm = cfg['mh_grid']
        TT, MM = np.meshgrid(np.arange(t0, t1 + dt / 2, dt), np.round(np.arange(m0, m1 + dm / 2, dm), 2),
                             indexing='ij')
        TT, MM = TT.ravel(), MM.ravel()
        C = np.array([self.loci[c](TT, MM) for c in self.colors])
        ok = np.isfinite(C).all(0)
        self.TT, self.MM, self.C = TT[ok], MM[ok], C[:, ok]
        mu, sd = cfg['mh_prior']
        self.lnprior = -0.5 * ((self.MM - mu) / sd) ** 2
        self.tmin, self.tmax = self.TT.min(), self.TT.max()

    # ------------------------------------------------------------------
    def correct_w2(self, w2):
        b = np.array(self.cfg['w2_bias_table'])
        w2 = np.asarray(w2, float)
        out = w2 + np.interp(w2, b[:, 0], b[:, 1], left=b[0, 1], right=0.)
        out[~(w2 >= self.cfg['w2_min'])] = np.nan
        return out

    def _colors(self, j, h, ks, w1, w2, ej, eh, eks, ew1, ew2):
        f = lambda x: np.asarray(x, float)
        j, h, ks, w1, w2 = map(f, (j, h, ks, w1, w2))
        ej, eh, eks, ew1, ew2 = map(f, (ej, eh, eks, ew1, ew2))
        bad = lambda m: ~np.isfinite(m) | (m < -100) | (m > 50)
        for m in (j, h, ks, w1, w2):
            m[bad(m)] = np.nan
        w2c = self.correct_w2(w2)
        w1u = np.where(w1 > self.cfg['w1_min'], w1, np.nan)
        X = np.array([j - h, h - ks, h - w1u, h - w2c])
        E2 = np.array([ej ** 2 + eh ** 2, eh ** 2 + eks ** 2, eh ** 2 + ew1 ** 2, eh ** 2 + ew2 ** 2])
        E2 = np.where(np.isfinite(E2), E2, np.nan)
        use = np.isfinite(X) & np.isfinite(E2)
        flags = np.zeros(len(h), int)
        flags |= np.where(np.isfinite(w2) & (w2 < self.cfg['w2_min']), FLAGS['W2_BRIGHT'], 0)
        flags |= np.where(~use[2], FLAGS['NO_W1'], 0)
        flags |= np.where(~use[0], FLAGS['NO_J'], 0)
        flags |= np.where(~use[1], FLAGS['NO_KS'], 0)
        return X, E2, use, flags, w1u, w2c

    def _fit_chunk(self, X, E2, use, ak0):
        K, C = self.K, self.C
        s2 = E2 + self.sig_int[:, None] ** 2 + (self.cfg['law_frac'] * K[:, None] * ak0[None, :]) ** 2
        w = np.where(use, 1 / np.where(use, s2, 1), 0.)
        Xz = np.where(use, X, 0.)
        R = Xz[:, :, None] - C[:, None, :]
        den = np.einsum('cn,c->n', w, K ** 2)
        A = np.einsum('cn,c,cng->ng', w, K, R) / den[:, None]
        chi2 = np.einsum('cn,cng->ng', w, (R - A[None] * K[:, None, None]) ** 2)
        lp = -0.5 * chi2 + self.lnprior[None, :]
        lp -= lp.max(1, keepdims=True)
        p = np.exp(lp)
        p /= p.sum(1, keepdims=True)
        jm = np.argmax(lp, 1)
        n = np.arange(X.shape[1])
        am = (p * A).sum(1)
        asd = np.sqrt(np.maximum((p * A ** 2).sum(1) - am ** 2, 0))
        tmn = p @ self.TT
        tsd = np.sqrt(np.maximum(p @ self.TT ** 2 - tmn ** 2, 0))
        return self.TT[jm], self.MM[jm], A[n, jm], asd, tsd, chi2[n, jm]

    def fit(self, j, h, ks, w1, w2, ej, eh, eks, ew1, ew2, chunk=3000):
        """Fit arrays of 2MASS J, H, Ks and unWISE W1, W2 (Vega mags) with errors.

        Missing values: NaN (or the -9999 / 99.99 sentinels). Returns an astropy
        Table with teff, mh, ak (MAP), ak_err (posterior sd of A_K), teff_err,
        ak_sys (locus systematic by Teff), chi2, ncolors, flags, ak_rjce.
        """
        X, E2, use, flags, w1u, w2c = self._colors(j, h, ks, w1, w2, ej, eh, eks, ew1, ew2)
        n = X.shape[1]
        ak_rjce = self.cfg['rjce_coef'] * (X[3] - self.cfg['rjce_c0_hw2'])
        ncol = use.sum(0)
        fitme = use[3] & (ncol >= 2)
        flags |= np.where(~fitme, FLAGS['NOT_FIT'], 0)
        out = {k: np.full(n, np.nan) for k in ['teff', 'mh', 'ak', 'ak_err', 'teff_err', 'chi2']}
        ii = np.where(fitme)[0]
        ak0 = np.clip(np.nan_to_num(ak_rjce), 0, None)
        for s in range(0, len(ii), chunk):
            sl = ii[s:s + chunk]
            r = self._fit_chunk(X[:, sl], E2[:, sl], use[:, sl], ak0[sl])
            for k, v in zip(['teff', 'mh', 'ak', 'ak_err', 'teff_err', 'chi2'], r):
                out[k][sl] = v
        t = out['teff']
        flags |= np.where(fitme & (t <= self.tmin + 40), FLAGS['TEFF_LOW_EDGE'], 0)
        flags |= np.where(fitme & (t >= self.tmax - 40), FLAGS['TEFF_HIGH_EDGE'], 0)
        flags |= np.where(fitme & (out['chi2'] / np.maximum(ncol, 1) > 5), FLAGS['BAD_CHI2'], 0)
        # (W1-W2)0: W1-W2 is nearly reddening-free; remove the small extinction term
        kw1, kw2 = self.K[2], self.K[3]
        w12_0 = (w1u - w2c) - out['ak'] * (kw2 - kw1)
        flags |= np.where(fitme & (w12_0 > 0), FLAGS['DUST_EXCESS'], 0)
        sys_tab = np.array(self.cfg['locus_sys_ak'])
        ak_sys = np.full(n, np.nan)
        for tlo, s in sys_tab:
            ak_sys = np.where(fitme & (t >= tlo), s, ak_sys)
        ak_sys = np.where(fitme & (t < sys_tab[0, 0]), sys_tab[0, 1], ak_sys)
        res = Table(out)
        res['ak_sys'] = ak_sys
        res['w12_0'] = w12_0
        res['ncolors'] = ncol
        res['flags'] = flags
        res['ak_rjce'] = ak_rjce
        return res
