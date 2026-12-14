"""HIC v1 (VIRAC2/GPS) vs 2MASS photometry for the same stars in one tile (read-only; aggregates only).
usage: python - l b radius"""
import sys, glob, warnings, numpy as np, pyarrow.parquet as pq, pyarrow as pa, pyarrow.compute as pc, healpy as hp
from astropy.coordinates import SkyCoord; import astropy.units as u
warnings.filterwarnings("ignore")
L0,B0,RAD=(float(x) for x in sys.argv[1:4])
base="/uufs/chpc.utah.edu/common/home/sdss/sdss6work/target/catalogues/parquet/hic_v1/"
c=SkyCoord(l=L0*u.deg,b=B0*u.deg,frame="galactic").icrs
pix=hp.query_disc(256,hp.ang2vec(c.ra.deg,c.dec.deg,lonlat=True),np.radians(RAD)); pmin,pmax=pix.min(),pix.max()
cols=["healpix","phot_src","J","H","Ks","eJ","eH","eKs","tm_J","tm_H","tm_Ks","tmass_ph_qual","tmass_cc_flg","flag_suspicious","n_components"]
parts=[]
for f in sorted(glob.glob(base+"*.parquet")):
    pf=pq.ParquetFile(f); md=pf.metadata
    st=[md.row_group(i).column(0).statistics for i in range(md.num_row_groups)]
    rgs=[i for i,s in enumerate(st) if not (s.max<pmin or s.min>pmax)]
    if rgs:
        t=pf.read_row_groups(rgs,columns=cols); parts.append(t.filter(pc.is_in(t["healpix"],value_set=pa.array(pix))))
d=pa.concat_tables(parts).to_pandas()
for k in ["J","H","Ks","tm_J","tm_H","tm_Ks"]: d.loc[np.abs(d[k])>50,k]=np.nan
T=f"{L0} {B0}"
vc=d.phot_src.value_counts(); print(f"SRC {T} n={len(d)} "+" ".join(f"{k or 'none'}={v}" for k,v in vc.items()))
q=d.tmass_ph_qual.fillna("").str[:3]=="AAA"; cc=d.tmass_cc_flg.fillna("").str[:3]=="000"
ok=q&cc&d[["J","H","Ks","tm_J","tm_H","tm_Ks"]].notna().all(axis=1)&(d.n_components.fillna(1)<=1)&~d.flag_suspicious.fillna(False).astype(bool)
for src in ["VIRAC2","GPS","2MASS"]:
    s=d[ok&(d.phot_src==src)]
    if len(s)<200: print(f"TERM {T} {src} n={len(s)}"); continue
    jk=(s.tm_J-s.tm_Ks).values; ks=s.tm_Ks.values
    out=[]
    for b,tb in [("J","tm_J"),("H","tm_H"),("Ks","tm_Ks")]:
        dm=(s[b]-s[tb]).values; w=(ks>10.5)&(ks<13.0)&np.isfinite(dm)&(np.abs(dm)<0.5)
        # robust line: binned medians in J-Ks, then lsq on bins
        bins=np.arange(0.4,6.0,0.25); xc=[];yc=[];nn=[]
        for lo in bins:
            m=w&(jk>=lo)&(jk<lo+0.25)
            if m.sum()>=30: xc.append(np.median(jk[m])); yc.append(np.median(dm[m])); nn.append(m.sum())
        xc,yc=np.array(xc),np.array(yc)
        k,c0=np.polyfit(xc,yc,1,w=np.sqrt(nn)) if len(xc)>=3 else (np.nan,np.nan)
        out.append(f"{b}:k={k:+.4f},c={c0:+.3f},rng={xc.min() if len(xc) else 0:.1f}-{xc.max() if len(xc) else 0:.1f}")
    # magnitude dependence of offsets
    mg=[]
    for lo in [9,10,11,12,13]:
        m=(ks>=lo)&(ks<lo+1)
        if m.sum()>50: mg.append(f"Ks{lo}:"+",".join(f"{np.median((s[b]-s[tb]).values[m]):+.3f}" for b,tb in [("J","tm_J"),("H","tm_H"),("Ks","tm_Ks")]))
    print(f"TERM {T} {src} n={len(s)} "+" ".join(out)); print(f"MAG {T} {src} "+" ".join(mg))
    # direct reddening slope on reddened stars: J-H vs H-Ks, binned in tm H-Ks, both systems on the same stars
    w=(ks>10.5)&(ks<13.0)&((s.tm_H-s.tm_Ks).values>0.5)
    if w.sum()>300:
        x2=(s.tm_H-s.tm_Ks).values[w]; y2=(s.tm_J-s.tm_H).values[w]; xh=(s.H-s.Ks).values[w]; yh=(s.J-s.H).values[w]
        bins=np.arange(0.5,3.0,0.1); A=[];B=[];C=[];D=[];N=[]
        for lo in bins:
            m=(x2>=lo)&(x2<lo+0.1)
            if m.sum()>=30: A.append(np.median(x2[m]));B.append(np.median(y2[m]));C.append(np.median(xh[m]));D.append(np.median(yh[m]));N.append(m.sum())
        if len(A)>=4:
            sw=np.sqrt(N); sh=np.polyfit(C,D,1,w=sw)[0]
            # 2MASS colours binned on the independent HIC H-Ks (no shared noise)
            A2=[];B2=[];N2=[]
            for lo in bins:
                m=(xh>=lo)&(xh<lo+0.1)
                if m.sum()>=30: A2.append(np.median(x2[m]));B2.append(np.median(y2[m]));N2.append(m.sum())
            s2=np.polyfit(A2,B2,1,w=np.sqrt(N2))[0] if len(A2)>=4 else np.nan
            dx=np.polyfit(A,C,1,w=sw)[0]; dy=np.polyfit(A,D,1,w=sw)[0]
            print(f"SLOPE {T} {src} n={w.sum()} hk={min(A):.2f}-{max(A):.2f} 2MASS={s2:.3f} HIC={sh:.3f} dHK_HIC/dHK_2M={dx:.3f}")
