"""Convert the Luminaire Parquet catalog to the column layout rjce_trial.py uses.

flag_bad follows the subset defined in the file's own TOPCAT metadata:
  bad = !(converged==1 & chi2/dof<=20 & !flag_teff_edge & !flag_logg_edge
          & !flag_m_h_edge & sum(z^2)<20 & (n_m>-0.5 | teff<4250))

Usage: python extract_luminaire.py <luminaire.parquet> <out.fits>
"""
import sys

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from astropy.table import Table

RENAME = {
    'sdss_id': 'sdss_id', 'ra': 'ra', 'dec': 'dec', 'glon': 'l', 'glat': 'b',
    'gaia_parallax': 'plx', 'gaia_parallax_error': 'e_plx',
    'twomass_j_m': 'j_mag', 'twomass_j_msigcom': 'e_j_mag',
    'twomass_h_m': 'h_mag', 'twomass_h_msigcom': 'e_h_mag',
    'twomass_k_m': 'k_mag', 'twomass_k_msigcom': 'e_k_mag',
    'twomass_ph_qual': 'twomass_ph_qual',
    'w1_mag': 'w1_mag', 'e_w1_mag': 'e_w1_mag', 'w1_frac': 'w1_frac',
    'w2_mag': 'w2_mag', 'e_w2_mag': 'e_w2_mag', 'w2_frac': 'w2_frac',
    'w1uflags': 'w1uflags', 'w2uflags': 'w2uflags',
    'w1aflags': 'w1aflags', 'w2aflags': 'w2aflags',
    'mag4_5': 'mag4_5', 'd4_5m': 'd4_5m', 'sqf_4_5': 'sqf_4_5',
    'ebv': 'ebv', 'ebv_sfd': 'ebv_sfd', 'ebv_bayestar_2019': 'ebv_bayestar_2019',
    'ebv_edenhofer_2023': 'ebv_edenhofer_2023', 'ebv_zhang_2023': 'ebv_zhang_2023',
    'ebv_rjce_glimpse': 'ebv_rjce_glimpse', 'ebv_rjce_allwise': 'ebv_rjce_allwise',
    'snr': 'snr', 'teff': 'teff', 'teff_err': 'e_teff', 'logg': 'logg',
    'logg_err': 'e_logg', 'm_h': 'm_h_atm', 'm_h_err': 'e_m_h_atm', 'fe_h': 'fe_h',
    'w_init': 'w_init', 'source_flags': 'source_flags',
}
EXTRA = ['converged', 'chi2', 'dof', 'flag_teff_edge', 'flag_logg_edge',
         'flag_m_h_edge', 'z', 'n_m']


def main(infile, outfile):
    tab = pq.read_table(infile, columns=list(RENAME) + EXTRA)
    z = np.stack(tab['z'].to_numpy(zero_copy_only=False))
    zz = np.nansum(z.astype(float) ** 2, axis=1)
    g = lambda c: tab[c].to_numpy(zero_copy_only=False)
    with np.errstate(invalid='ignore', divide='ignore'):
        ok = ((g('converged') == 1) & (g('chi2') / g('dof') <= 20)
              & ~g('flag_teff_edge').astype(bool) & ~g('flag_logg_edge').astype(bool)
              & ~g('flag_m_h_edge').astype(bool) & (zz < 20)
              & ((g('n_m') > -0.5) | (g('teff') < 4250)))
    out = Table()
    for src, dst in RENAME.items():
        v = g(src)
        if v.dtype == object:
            v = np.array([s if s is not None else '' for s in v]).astype(str)
        out[dst] = v
    out['flag_bad'] = ~ok
    out.write(outfile, overwrite=True)
    print('rows', len(out), 'unique sdss_id', len(np.unique(out['sdss_id'])),
          'flag_bad', int((~ok).sum()))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
