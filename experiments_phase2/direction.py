"""Exploratory scale-independent check on a fresh set of rotated histories.

Fit the nearest scaled planar rotation to the two central secants at radius r.
Keep every group. A zero length projection is coded as an error of 90 degrees
and counted. NumPy is sufficient to check the published estimates.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import P, bootstrap, load_data

RADII = (.5, 1., 2.)
VERSION = 'secant-angle-v1'


def geometry(pred, phi, r):
    """For F(y)=yM the matrix has row vectors (c,-s) and (s,c) times gain."""
    matrix = (pred[:, :2] - pred[:, 2:]) / (2*r)
    dx = (matrix[:, 0, 0]+matrix[:, 1, 1])/2
    dy = (matrix[:, 1, 0]-matrix[:, 0, 1])/2
    mag = np.hypot(dx, dy)
    gap = np.arctan2(dy, dx)-phi
    err = np.abs(np.rad2deg(np.arctan2(np.sin(gap), np.cos(gap))))
    return {'degrees': np.where(mag < 1e-8, 90., err), 'gain': mag,
            'flat': (mag < 1e-8).astype(float)}


def controls():
    # Check magnitude, sign, offsets, wraparound and a constant response.
    phi = np.deg2rad([350., 10., 0.])
    for r in RADII:
        m = np.array([[[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
                      for t in np.deg2rad([350., 355., 0.])])
        m *= np.array([.1, 3., 0.])[:, None, None]
        f = (r*np.vstack([np.eye(2), -np.eye(2)])) @ m + 4.
        y = geometry(f, phi, r)
        np.testing.assert_allclose(y['degrees'], [0., 15., 90.], atol=1e-10)
        np.testing.assert_allclose(y['gain'], [.1, 3., 0.], atol=1e-10)


def collect(folder, device):
    import torch
    from isolation import checkpoint, prefill, twins
    from run import many, save_table, source_hash
    many.compute(device, threads=4)
    n = P['test_groups']
    folder.mkdir(parents=True, exist_ok=True)
    meta = dict(groups=n, version=VERSION, runs={}, radii=RADII, device=device,
                pytorch=str(torch.__version__), numpy=np.__version__,
                sources={name: source_hash(HERE/name) for name in
                         ('isolation.py', 'design.py', 'direction.py', 'run.py')})
    q = np.vstack([r*np.vstack((np.eye(2), -np.eye(2))) for r in RADII])
    y = np.broadcast_to(q, (P['block'], len(q), 2)).copy()
    with torch.inference_mode():
        for seed in P['seeds']:
            m, weight = checkpoint('cont', seed)
            start = time.perf_counter()
            chunks = []
            for index in range(0, n, P['block']):
                pair, _ = twins((VERSION, index))
                columns = {}
                for window, (phi, h) in zip(('base', 'turned'), pair):
                    for mode in ('full', 'private'):
                        kv = prefill(m, h['00'], mode)
                        p = many.suffix(m, kv, y).cpu().numpy().astype(float)
                        for r, part in zip(RADII, np.split(p, 3, axis=1)):
                            for k, arr in geometry(part, phi, r).items():
                                columns[f'{window}.{mode}.{r:g}.{k}'] = arr
                keys = sorted(columns)
                chunks.append(np.column_stack([columns[k] for k in keys]))
            table = np.column_stack([np.arange(n), np.concatenate(chunks)])
            if not np.isfinite(table).all():
                raise ValueError('Invalid angles')
            file = folder/f'cont-{seed}.csv.gz'
            save_table(file, ['group']+keys, table)
            meta['runs'][file.name] = dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                                           weight=weight, seconds=round(time.perf_counter()-start, 3))
            print('Finished', seed, flush=True)
            del m
    tmp = folder/'run.json.partial'
    tmp.write_text(json.dumps(meta, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    os.replace(tmp, folder/'run.json')


def summary(folder):
    meta = json.loads((folder/'run.json').read_text(encoding='utf-8'))
    assert meta['version'] == VERSION and tuple(meta['radii']) == RADII
    names, data = load_data(folder, meta, 'cont')
    print('Degenerate secants:', int(data[:, :, [i for i, k in enumerate(names)
                                                 if k.endswith('.flat')]].sum()))
    x = data.mean(0)
    values = dict(zip(names, np.concatenate([x.mean(0, keepdims=True), data.mean(1),
                                             bootstrap(x, 91200, P['bootstrap'])]).T))
    for window in ('base', 'turned'):
        for r in RADII:
            for measure in ('degrees', 'gain'):
                f = values[f'{window}.full.{r:g}.{measure}']
                p = values[f'{window}.private.{r:g}.{measure}']
                for kind, a in (('full', f), ('private', p), ('difference', p-f)):
                    lo, hi = np.quantile(a[4:], [.025, .975])
                    yield dict(window=window, radius=r, measure=measure, kind=kind, estimate=a[0],
                               low95=lo, high95=hi, seed137=a[1], seed419=a[2], seed827=a[3])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--folder', type=Path, default=HERE/'results'/'direction')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--collect', action='store_true')
    group.add_argument('--check', action='store_true')
    args = parser.parse_args()
    controls()
    if args.collect:
        collect(args.folder, args.device)
    results = list(summary(args.folder))
    path = args.folder/'summary.csv'
    if args.check:
        with path.open(encoding='utf-8') as f:
            saved = list(csv.DictReader(f))
        if len(saved) != len(results):
            raise ValueError('Wrong summary size')
        for a, b in zip(saved, results):
            for k, v in b.items():
                if isinstance(v, str):
                    if v != a[k]:
                        raise ValueError(k)
                else:
                    np.testing.assert_allclose(float(a[k]), v, rtol=1e-9, atol=1e-9)
        print('Verified', len(results), 'summary rows.')
    else:
        with path.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(results)
    for x in results:
        if x['kind'] == 'difference' and x['measure'] == 'degrees':
            print('{window} r={radius}: {estimate:+.4f} [{low95:.4f}, {high95:.4f}]'.format(**x))
