"""Joint resampling of rotated twins, six frozen models and all prefix masks."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import P, HERE, load_data, bootstrap

MODES = ('full', 'private', 'body', 'end', 'cut', 'mismatch')
TYPES = ('mse', 'mc', 'direction', 'scale', 'residual')


def estimands(names, x):
    d = dict(zip(names, x.T))
    result = {}
    for arm in ('base', 'turned'):
        s = {k[len(arm)+1:]: v for k, v in d.items() if k.startswith(arm+'.')}
        out = dict(s)
        for axis in ('first', 'last', 'interaction'):
            if np.any(s[axis+'.power'] < 1e-12):
                raise ValueError('Degenerate paired contrast')
            out[axis+'.skill'] = 1-s[axis+'.err']/s[axis+'.power']
        out['relay.slope'] = s['relay.dot']/s['first.power']
        out['relay.skill'] = 1-s['relay.err']/s['first.power']
        if np.any(s['full.mse'] >= 1):
            raise ValueError('Benefit over zero is not positive')
        for name in MODES:
            out[name+'.mc_gap'] = s[name+'.mc'] - s[name+'.mse']
            if name != 'full':
                out[name+'.retain'] = (1-s[name+'.mse'])/(1-s['full.mse'])
                for key in TYPES:
                    out[name+'.delta_'+key] = s[name+'.'+key]-s['full.'+key]
        out['private.delta_mc_gap'] = out['private.delta_mc']-out['private.delta_mse']
        out['toggle.interaction'] = s['full.mse']-s['end.mse']-s['body.mse']+s['private.mse']
        out['private.vs_mismatch'] = s['private.mse'] - s['mismatch.mse']
        result[arm] = out
    result['difference'] = {k: result['turned'][k]-v for k, v in result['base'].items()}
    return {(arm, k): value for arm, scores in result.items() for k, value in scores.items()}


def estimate(folder):
    meta = json.loads((folder/'run.json').read_text(encoding='utf-8'))
    if (meta['version'] != 'isolated-prefix-v1' or meta['groups'] != P[meta['stage']+'_groups']):
        raise ValueError('Wrong experiment or incomplete run')
    for src in ('protocol.json', 'FOLLOWUP.md'):
        if hashlib.sha256((HERE/src).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != meta['sources'][src]:
            raise ValueError('Analysis setup differs from execution')
    results = {}
    for family in ('cont', 'alt'):
        names, data = load_data(folder, meta, family)
        # Identical group indices across models, windows, conditions and training layouts.
        x = data.mean(axis=0)
        stats = np.concatenate((x.mean(0, keepdims=True), data.mean(1),
                                bootstrap(x, 927041, P['bootstrap'])))
        results[family] = estimands(names, stats)
    results['cont_minus_alt'] = {k: x-results['alt'][k] for k, x in results['cont'].items()
                                 if k[0] == 'difference'}
    for family, scores in results.items():
        for (arm, metric), v in sorted(scores.items()):
            lo, hi = np.quantile(v[4:], [.025, .975])
            yield dict(model=family, window=arm, metric=metric, estimate=v[0], low95=lo, high95=hi,
                       seed137=v[1], seed419=v[2], seed827=v[3])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=HERE/'results'/'isolation')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    rows = list(estimate(args.folder))
    path = args.folder/'summary.csv'
    if args.check:
        with path.open(encoding='utf-8', newline='') as f:
            known = list(csv.DictReader(f))
        if len(known) != len(rows):
            raise ValueError('Wrong table size')
        for x, y in zip(rows, known):
            for k, v in x.items():
                if isinstance(v, str):
                    if v != y[k]:
                        raise ValueError((v, y[k]))
                else:
                    np.testing.assert_allclose(float(y[k]), v, atol=1e-9, rtol=1e-9)
        print('Verified', len(rows), 'summary rows.')
    else:
        with path.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    for row in rows:
        if row['window'] in ('base', 'turned') and row['metric'] in (
                'private.delta_mse', 'private.retain', 'interaction.skill', 'relay.slope'):
            print('{model} {window} {metric} {estimate:.5f} [{low95:.5f}, {high95:.5f}]'.format(**row))


if __name__ == '__main__':
    main()
