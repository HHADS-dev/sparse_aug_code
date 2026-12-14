"""Noise threshold T (and the soft width) from the lower edge of the SIGNAL distribution of real train returns
(T is a sensor property; points-versus-range is only a check afterwards).

All returns of the train frames (release clouds, raw integer SIGNAL) at >= RMIN m, where weak returns reach the floor.
Model of the observed integer histogram: h(s) = f(s) x P(s), P(s) = 1 / (1 + exp(-(ln s - ln T) / w)) the detection
probability (same form as step 5), f(s) = A exp(-s / tau) the incoming distribution, fitted on s in [S_TAIL_LO, S_HI]
where P ~ 1; T and w by least squares of the empirical h / f on s <= S_TAIL_LO (log-count weights). Done for the
pooled >= RMIN band and per range band / site as a stability check. -> work/threshold.json (used by augment.py),
work/signal_floor.csv, work/signal_floor.png.

Run: python sparse_aug/signal_floor.py
"""
import os.path as osp

import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import common as C

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

RMIN = 40.0
S_TAIL_LO, S_HI = 9, 30


def fit(h):
    s = np.arange(len(h), dtype=float)
    t = (s >= S_TAIL_LO) & (s <= S_HI) & (h > 0)
    b = np.polyfit(s[t], np.log(h[t]), 1, w=np.sqrt(h[t]))     # ln f = ln A - s / tau
    f = np.exp(np.polyval(b, s))
    e = (s >= 1) & (s < S_TAIL_LO)
    pe = np.clip(h[e] / f[e], 0, 1.5)

    def res(x):
        T, w = np.exp(x[0]), np.exp(x[1])
        return (1 / (1 + np.exp(-(np.log(s[e]) - np.log(T)) / w)) - pe) * np.sqrt(np.log1p(h[e]))
    x = least_squares(res, [np.log(4.0), np.log(0.2)]).x
    return float(np.exp(x[0])), float(np.exp(x[1])), f, s, pe


def main():
    F = C.frames()
    rows = []
    for gid in C.split_ids('train'):
        p = C.read_cloud(gid)
        r = np.linalg.norm(p[:, :3], axis=1)
        m = r >= RMIN
        rows.append(pd.DataFrame({'r': r[m], 's': p[m, 3].astype(int), 'site': F.loc[gid, 'site']}))
    d = pd.concat(rows, ignore_index=True)
    out = []
    groups = [('all >= %d m' % RMIN, d)]
    groups += [('%d-%d m' % (lo, hi), d[(d.r >= lo) & (d.r < hi)]) for lo, hi in ((40, 60), (60, 80), (80, 300))]
    groups += [('site %s' % s, d[d.site == s]) for s in sorted(d.site.unique())]
    curves = {}
    for name, g in groups:
        h = np.bincount(g.s.values, minlength=S_HI + 1)[:S_HI + 1].astype(float)
        T, w, f, s, pe = fit(h)
        curves[name] = (h, f, s, pe, T, w)
        out.append(dict(group=name, returns=len(g), T=T, soft_w=w, h2=int(h[2]), h3=int(h[3]), h4=int(h[4]),
                        h5=int(h[5]), h6=int(h[6])))
    o = pd.DataFrame(out)
    o.to_csv(osp.join(C.OUT, 'signal_floor.csv'), index=False)
    print(o.round(3).to_string())
    T, w = float(o.iloc[0]['T']), float(o.iloc[0]['soft_w'])
    C.save_json(dict(T=round(float(T), 2), soft_w=round(float(w), 3), method='lower edge of the SIGNAL histogram of '
                     'all train returns >= %d m (signal_floor.py)' % RMIN, rmin=RMIN,
                     per_group=o.to_dict('records')), osp.join(C.OUT, 'threshold.json'))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    h, f, s, pe, T, w = curves['all >= %d m' % RMIN]
    ax[0].bar(s, h, color='#999999', label='real train returns >= %d m' % RMIN)
    ax[0].plot(s, f, 'b-', label='incoming tail fit exp(-s/tau)')
    ss = np.linspace(1, S_HI, 300)
    fi = np.exp(np.interp(ss, s, np.log(np.maximum(f, 1e-9))))
    ax[0].plot(ss, fi / (1 + np.exp(-(np.log(ss) - np.log(T)) / w)), 'r-', label='tail x detection (T %.2f, w %.2f)'
               % (T, w))
    ax[0].set_xlim(0, S_HI)
    ax[0].set_xlabel('SIGNAL (photon count)')
    ax[0].set_ylabel('returns')
    ax[0].legend(fontsize=8)
    ax[0].set_title('lower edge of real SIGNAL')
    for name in curves:
        if name.startswith('site') or name.startswith('all'):
            h, f, s, pe, T_, w_ = curves[name]
            e = (s >= 1) & (s < S_TAIL_LO)
            ax[1].plot(s[e], pe, 'o-', ms=3, label='%s: T %.2f' % (name, T_))
    ax[1].plot(ss, 1 / (1 + np.exp(-(np.log(ss) - np.log(T)) / w)), 'k--', label='chosen P(keep)')
    ax[1].axvline(T, color='k', lw=0.6)
    ax[1].set_xlim(0, S_TAIL_LO)
    ax[1].set_xlabel('SIGNAL')
    ax[1].set_ylabel('observed / incoming (detection probability)')
    ax[1].legend(fontsize=7)
    ax[1].set_title('empirical detection curve per site')
    plt.tight_layout()
    plt.savefig(osp.join(C.FIG, 'signal_floor.png'), dpi=110)
    print('T = %.2f, soft width = %.3f' % (T, w))


if __name__ == '__main__':
    main()
