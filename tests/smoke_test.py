"""Quick end-to-end check of SWEET-SPS vs. L2 pressure matching.

Paper's near-field setup (20 speakers on a 2.5 m-radius circle, 343 Hz, source outside the array),
on a coarse grid so it finishes in a few minutes.

Usage:  python tests/smoke_test.py [n_points] [monopole|hrtf]
"""
import os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'main'))

from loudspeakers import CircleLoudspeakers
from regions_interest import CircleRegion
from optimization import SweetOptimization, LpqOptimization
from source import Source
from green_function import Monopole, HRTF
from utils_general import pressure, square

n_points = int(sys.argv[1]) if len(sys.argv) > 1 else 400
gf_name = sys.argv[2] if len(sys.argv) > 2 else 'monopole'
radius, f, n_loud = 2.5, 343, 20
pos = np.asarray([radius, 3 * radius])
intensity = np.linalg.norm(pos - np.asarray([radius, 2 * radius])) * pressure(60)


def build():
    gf = HRTF(f, reference=pos) if gf_name == 'hrtf' else Monopole(f)
    roi = CircleRegion(n_points, 2 * radius, ratio=0.99)
    ls = CircleLoudspeakers(n_loud=n_loud, diameter=2 * radius, frequencies=f, green_function=gf)
    src = Source(frequencies=f, positions=pos, intensities=intensity, green_function=gf)
    return ls, src, roi


def sweet_share(ls, src, d):
    """Share of grid points inside the perceptual sweet spot (monopole evaluation)."""
    G = ls.G['omega']
    u = np.asarray([G[k] @ d[k] for k in range(len(src.frq))])
    err = np.sum(square(u - src.u0['omega']) * src.T_weights['omega'], axis=0) - 1
    return np.mean(err <= 1e-10)


results = {}
for name in ['L2-PMM', 'SWEET']:
    ls, src, roi = build()
    t = time.time()
    if name == 'SWEET':
        opt = SweetOptimization(ls, src, roi, truncation=0, penalty_norm=1, lamb=1e-10)
        d, _ = opt.minimize(show=False, epsilon_sequence=99)
    else:
        opt = LpqOptimization(ls, src, roi, truncation=0, penalty_norm=2, lamb=0)
        d = opt.minimize(p=2, q=2)
        d = d[0] if isinstance(d, tuple) else d
    dt = time.time() - t
    if gf_name == 'monopole':
        results[name] = (sweet_share(ls, src, d), dt)
        print(f'{name:7s} sweet-spot share = {results[name][0]:.3f}   time = {dt:.1f} s', flush=True)
    else:
        print(f'{name:7s} solved in {dt:.1f} s', flush=True)
