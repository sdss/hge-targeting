"""Intrinsic-color loci C(Teff, [M/H]) read from the frozen FITS tables.

Evaluation matches pipeline/rjce_trial.Locus exactly: linear interpolation in
Teff within each [M/H] bin's covered range (no extrapolation), then linear in
[M/H] between bin medians ([M/H] clipped to the outer bin medians); where only
one neighbouring bin is covered, it is used if it is the nearer one.
CombinedLocus uses the high-latitude locus where defined, else the anchored one.
BridgedLocus gives (H-[4.5])0 = (H-W2)0 + (W2-[4.5])0(Teff) (GLIMPSE IRAC2, v0.1).
"""
import os

import numpy as np
from astropy.io import fits

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
DEFAULT_LOCI = os.path.join(DATA_DIR, 'loci_v0.fits')


class Locus:
    def __init__(self, tcen, mcen, smooth, n=None):
        self.tcen = np.asarray(tcen, float)
        self.mcen = np.asarray(mcen, float)
        self.smooth = np.asarray(smooth, float)     # (n_mh, n_teff)
        self.n = n

    @classmethod
    def from_hdu(cls, hdu):
        d = hdu.data
        nm = sum(1 for k in hdu.header if k.startswith('MCEN'))
        mcen = [hdu.header[f'MCEN{i}'] for i in range(nm)]
        smooth = np.array([d[f'val_{i}'] for i in range(nm)])
        n = np.array([d[f'n_{i}'] for i in range(nm)])
        return cls(d['teff'], mcen, smooth, n)

    def _interp_t(self, i, teff):
        row = self.smooth[i]
        good = np.isfinite(row)
        out = np.full(teff.shape, np.nan)
        if good.sum() < 2:
            return out
        tc = self.tcen[good]
        inside = (teff >= tc.min()) & (teff <= tc.max())
        out[inside] = np.interp(teff[inside], tc, row[good])
        return out

    def __call__(self, teff, mh):
        teff, mh = np.broadcast_arrays(np.atleast_1d(np.asarray(teff, float)),
                                       np.atleast_1d(np.asarray(mh, float)))
        shape = teff.shape
        teff, mh = teff.ravel(), np.clip(mh.ravel(), self.mcen[0], self.mcen[-1])
        vals = np.array([self._interp_t(i, teff) for i in range(len(self.mcen))])
        out = np.full(teff.shape, np.nan)
        k = np.clip(np.searchsorted(self.mcen, mh) - 1, 0, len(self.mcen) - 2)
        idx = np.arange(len(teff))
        lo, hi = vals[k, idx], vals[k + 1, idx]
        w = (mh - self.mcen[k]) / (self.mcen[k + 1] - self.mcen[k])
        both = np.isfinite(lo) & np.isfinite(hi)
        out[both] = (1 - w[both]) * lo[both] + w[both] * hi[both]
        only_lo = np.isfinite(lo) & ~np.isfinite(hi) & (w < 0.5)
        only_hi = ~np.isfinite(lo) & np.isfinite(hi) & (w >= 0.5)
        out[only_lo] = lo[only_lo]
        out[only_hi] = hi[only_hi]
        return out.reshape(shape)


class CombinedLocus:
    """High-latitude locus where defined, otherwise the neighbor-anchored one."""

    def __init__(self, hl, anchor):
        self.hl, self.anchor = hl, anchor

    def __call__(self, teff, mh):
        v = self.hl(teff, mh)
        bad = ~np.isfinite(v)
        if bad.any():
            t, m = np.broadcast_arrays(np.atleast_1d(np.asarray(teff, float)),
                                       np.atleast_1d(np.asarray(mh, float)))
            v[bad] = self.anchor(t[bad], m[bad])
        return v


class BridgedLocus:
    """(H-[4.5])0 = (H-W2)0 + (W2-[4.5])0(Teff); the offset is held constant beyond its table."""

    def __init__(self, hw2, teff, offset, r=0.0):
        self.hw2, self.teff, self.offset, self.r = hw2, np.asarray(teff, float), np.asarray(offset, float), r

    def w2_i2(self, teff):
        return np.interp(np.asarray(teff, float), self.teff, self.offset)

    def __call__(self, teff, mh):
        return self.hw2(teff, mh) + self.w2_i2(teff)


def load_loci(path=DEFAULT_LOCI):
    """Return {color: locus} for H_W2, J_H, H_Ks, H_W1, W1_W2, J_Ks and (v0.1) H_I2 = H-[4.5]."""
    out = {}
    with fits.open(path) as h:
        names = [x.name for x in h[1:]]
        for col in ['H_W2', 'J_H', 'H_Ks', 'H_W1', 'W1_W2', 'J_Ks']:
            u = col.upper()
            if f'{u}_HL' in names:
                out[col] = CombinedLocus(Locus.from_hdu(h[f'{u}_HL']), Locus.from_hdu(h[f'{u}_ANCHOR']))
        if 'W2_I2_BRIDGE' in names and 'H_W2' in out:
            b = h['W2_I2_BRIDGE']
            out['H_I2'] = BridgedLocus(out['H_W2'], b.data['teff'], b.data['val'], b.header['R_W2I2'])
    return out
