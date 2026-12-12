"""Cross-check the neighbor-anchored cool-end (H-W2)0 locus with 3D dust maps.

Per-star E(B-V) from Bayestar19, Edenhofer23 (and Zhang+23 Gaia XP) come from
the Luminaire catalog, joined by sdss_id. The map -> E(H-W2) scale (and zero
point) is calibrated empirically on warm giants (4400-5200 K), whose intrinsic
color is known from the high-latitude locus, so map units and the extinction
law constant drop out. Then for cool giants (H-W2)0 = obs - k * E(B-V)_map is
compared with the anchored locus.

Usage: python map_check.py <astra_raw.fits> <lum_trim.fits> <luminaire.parquet>
                           <sfd_map_dir> <anchor_grid.csv> <outdir>
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from astropy.table import Table

from rjce_trial import load, colors, base_cuts, Locus, binned, BANDS, SFD_EXT, MH_BINS, W2_LIM, W1_LIM

warnings.simplefilter('ignore')
W2_BIAS_TAB = np.array([[6.88, .072], [7.12, .061], [7.38, .046], [7.62, .030],
                        [7.88, .013], [8.12, .008], [8.38, .006]])
MAPS = ['ebv_bayestar_2019', 'ebv_edenhofer_2023', 'ebv_zhang_2023']
EMAX = 0.25          # same E(H-W2) regime as the pass-2 anchors


def grid_locus(csv):
    g = Table.read(csv)
    L = Locus.__new__(Locus)
    L.tcen = np.array(g['teff'], float)
    names = [c for c in g.colnames if c.startswith('hw2_mh')]
    L.mcen = np.array([float(c[6:]) for c in names])
    L.smooth = np.array([np.array(g[c], float) for c in names])
    return L


def main(apath, lpath, ppath, mapdir, gridcsv, outdir):
    os.makedirs(outdir, exist_ok=True)
    log = open(os.path.join(outdir, 'summary.txt'), 'w')

    def say(*a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True)
        log.write(s + '\n')

    t = load(apath, mapdir)
    good = base_cuts(t)
    c = colors(t)
    f = lambda k: np.array(t[k], float)
    teff, mh, b, ebv = f('teff'), f('m_h_atm'), f('b'), f('ebv_sfd_map')
    h, w1, w2 = f('h_mag'), f('w1_mag'), f('w2_mag')
    plx, eplx = f('plx'), f('e_plx')
    c0 = {k: v - ebv * (SFD_EXT[BANDS[k][0]] - SFD_EXT[BANDS[k][1]]) for k, v in c.items()}
    calc = good & (ebv < 0.03) & (np.abs(b) > 10) & (w2 > W2_LIM) & np.isfinite(c0['H_W2'])
    hl = Locus(teff[calc], mh[calc], c0['H_W2'][calc])
    al = grid_locus(gridcsv)

    w2c = w2 + np.interp(w2, W2_BIAS_TAB[:, 0], W2_BIAS_TAB[:, 1], left=np.nan, right=0.)
    w2c[w2 < 7.0] = np.nan
    hw2 = h - w2c

    # --- join Luminaire map values by sdss_id ------------------------------
    lt = Table.read(lpath)
    lt = lt[['sdss_id'] + MAPS]
    pt = pq.read_table(ppath, columns=['sdss_id', 'r_med_photogeo']).to_pandas()
    pt = pt.drop_duplicates('sdss_id')
    lid = np.array(lt['sdss_id'], np.int64)
    o = np.argsort(lid)
    lid = lid[o]
    sid = np.array(t['sdss_id'], np.int64)
    k = np.clip(np.searchsorted(lid, sid), 0, len(lid) - 1)
    hit = lid[k] == sid
    say(f'astra stars matched to Luminaire: {hit.sum()} of {len(sid)}')
    m = {}
    for mp in MAPS:
        v = np.array(lt[mp], float)[o][k]
        v[~hit | (v < -1) | (v > 50)] = np.nan
        m[mp] = v
    pid = pt['sdss_id'].to_numpy(np.int64)
    po = np.argsort(pid)
    kp = np.clip(np.searchsorted(pid[po], sid), 0, len(pid) - 1)
    dist = np.where(pid[po][kp] == sid, pt['r_med_photogeo'].to_numpy(float)[po][kp], np.nan)
    goodplx = (plx / eplx > 5)

    warm = good & (teff >= 4400) & (teff < 5200) & np.isfinite(hw2) & (w2 > W2_LIM)
    Ewarm = hw2 - hl(teff, mh)
    cool = good & (teff >= 3100) & (teff < 3800) & np.isfinite(hw2) & (mh > -1.0)
    w12 = w1 - w2c
    cool &= ~((w12 > 0) & (w1 > W1_LIM))          # circumstellar dust, as in the anchor

    fig, axes = plt.subplots(2, len(MAPS), figsize=(5 * len(MAPS), 8))
    res_all = {}
    for im, mp in enumerate(MAPS):
        x = m[mp]
        say(f'\n=== {mp} ===')
        for dlab, dsel in [('all distances', np.ones_like(goodplx)), ('plx/e_plx>5', goodplx)]:
            s = warm & np.isfinite(x) & dsel & (x < 1.5)
            if s.sum() < 500:
                say(f'  [{dlab}] too few warm giants ({s.sum()})')
                continue
            # robust linear fit to binned medians (E(B-V) map < 1)
            cen, med, sig, n = binned(x[s], Ewarm[s], np.arange(0, 1.01, 0.05), minn=50)
            kk, z0 = np.polyfit(cen, med, 1, w=np.sqrt(n))
            say(f'  [{dlab}] warm giants n={s.sum()}: E(H-W2) = {kk:.3f} * E(B-V)map {z0:+.3f}')
            say('     binned residual from fit: ' + '  '.join(
                f'{c_:.2f}:{md - (kk * c_ + z0):+.3f}' for c_, md in zip(cen, med) if c_ < 0.8))
            sc = cool & np.isfinite(x) & dsel & (kk * x + z0 < EMAX)
            a0 = hw2 - (kk * x + z0)
            r_al = a0 - al(teff, mh)
            r_hl = a0 - hl(teff, mh)
            say(f'  [{dlab}] cool giants 3100-3800, [M/H]>-1, k*E<{EMAX}: n={sc.sum()}')
            for lo in range(3100, 3800, 100):
                ss = sc & (teff >= lo) & (teff < lo + 100) & np.isfinite(r_al)
                sh = ss & np.isfinite(r_hl)
                if ss.sum() >= 15:
                    say(f'    {lo}-{lo+100}: n={ss.sum():5d}  map-dereddened minus anchored locus = '
                        f'{np.median(r_al[ss]):+.3f}  (scatter {1.4826*np.median(np.abs(r_al[ss]-np.median(r_al[ss]))):.3f})'
                        + (f'   minus high-lat = {np.median(r_hl[sh]):+.3f} (n={sh.sum()})' if sh.sum() >= 15 else ''))
            if dlab == 'all distances':
                res_all[mp] = (sc, r_al, kk, z0, s, x)
                ss = sc & np.isfinite(r_al)
                for elo, ehi in [(0, .08), (.08, .15), (.15, .25)]:
                    se = ss & (kk * x + z0 >= elo) & (kk * x + z0 < ehi)
                    if se.sum() >= 15:
                        say(f'    by map E(H-W2) {elo:.2f}-{ehi:.2f}: n={se.sum():5d} median={np.median(r_al[se]):+.3f}')
                sd = ss & np.isfinite(dist)
                for dlo, dhi in [(0, 1000), (1000, 2000), (2000, 4000), (4000, 1e5)]:
                    se = sd & (dist >= dlo) & (dist < dhi)
                    if se.sum() >= 15:
                        say(f'    by BJ photogeo distance {dlo:.0f}-{dhi:.0f} pc: n={se.sum():5d} median={np.median(r_al[se]):+.3f}')

        if mp in res_all:
            sc, r_al, kk, z0, s, x = res_all[mp]
            ax = axes[0, im]
            ax.scatter(x[s], Ewarm[s], s=1, alpha=0.05, color='0.4', rasterized=True)
            xx = np.linspace(0, 1.5, 10)
            ax.plot(xx, kk * xx + z0, 'C3')
            ax.set(xlim=(0, 1.5), ylim=(-0.2, 0.7), xlabel=f'{mp}', ylabel='E(H−W2) warm giants (locus)',
                   title=f'{mp}: k={kk:.3f}, z0={z0:+.3f}')
            ax = axes[1, im]
            ss = sc & np.isfinite(r_al)
            ax.scatter(teff[ss], r_al[ss], s=2, alpha=0.2, color='0.4', rasterized=True)
            cen, med, sig, n = binned(teff[ss], r_al[ss], np.arange(3100, 3850, 50))
            ax.plot(cen, med, 'o-', color='C0')
            ax.axhline(0, color='k', lw=0.5)
            ax.set(ylim=(-0.25, 0.25), xlabel='ASPCAP raw Teff (K)', ylabel='map-dereddened − anchored (H−W2)₀',
                   title=f'cool giants, k·E(B−V) < {EMAX}')
            ax.invert_xaxis()
    fig.tight_layout(); fig.savefig(os.path.join(outdir, 'map_crosscheck.png'), dpi=130)
    plt.close(fig)
    log.close()


if __name__ == '__main__':
    main(*sys.argv[1:7])
