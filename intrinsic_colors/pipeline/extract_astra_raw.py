"""Extract the raw (uncalibrated) ASPCAP parameters from the Astra catalog, HDU 2.

Row-aligned with the output of extract_astra.py (same file, same row order).

Usage: python extract_astra_raw.py <astraAllStarASPCAP-0.8.fits.gz> <out.fits>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_astra as e  # noqa: E402

e.KEEP = ['sdss_id', 'sdss4_apogee_id', 'teff', 'logg', 'm_h_atm', 'snr', 'flag_bad', 'flag_warn',
          'raw_teff', 'raw_e_teff', 'raw_logg', 'raw_m_h_atm', 'coarse_teff', 'coarse_logg',
          'initial_teff', 'initial_flags', 'result_flags', 'calibrated_flags',
          'coarse_ferre_flags', 'irfm_teff', 'ferre_log_snr_sq']

if __name__ == '__main__':
    e.main(sys.argv[1], sys.argv[2])
