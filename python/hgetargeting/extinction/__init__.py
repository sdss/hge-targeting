"""HGE extinction, Problem 1: intrinsic-color-aware RJCE (v0.1, adds GLIMPSE [4.5]).

    from hgetargeting.extinction import PhotFit
    res = PhotFit().fit(j, h, ks, w1, w2, ej, eh, eks, ew1, ew2)

See intrinsic_colors/README.md in the repository for the method, the error budget
and how to rebuild the loci.
"""
from .loci import Locus, CombinedLocus, BridgedLocus, load_loci, DATA_DIR
from .photfit import PhotFit, FLAGS

__all__ = ['Locus', 'CombinedLocus', 'BridgedLocus', 'load_loci', 'PhotFit', 'FLAGS', 'DATA_DIR']
__version__ = '0.2.0'
