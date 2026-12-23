"""Recompute all intervals from the published group tables with Python + NumPy."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / 'protocol.json').read_text(encoding='utf-8'))
AXES = ('first', 'last', 'interaction')
PATHS = ('local', 'broken', 'deep', 'other')
RELAY = ('relay', 'relay_broken', 'body', 'end')


def load_data(folder, meta, domain):
    data = []
    names = None
    for seed in P['seeds']:
        file = folder / f'{domain}-{seed}.csv.gz'
        spec = meta['runs'][file.name]
        if hashlib.sha256(file.read_bytes()).hexdigest() != spec['sha256']:
            raise ValueError(f'Corrupt or mismatched data: {file}')
        with gzip.open(file, 'rt', encoding='ascii') as f:
            header = f.readline().strip().split(',')
            x = np.loadtxt(f, delimiter=',', ndmin=2)
        if (x.shape != (meta['groups'], len(header)) or header[0] != 'group' or
                not np.array_equal(x[:, 0], np.arange(len(x))) or not np.isfinite(x).all()):
            raise ValueError(f'Invalid records in {file}')
        if names is None:
            names = header[1:]
        if header[1:] != names:
            raise ValueError('Mismatched group tables')
        data.append(x[:, 1:])
    return names, np.stack(data)


def metrics(names, means):
    """Convert means (or bootstrap means) to estimands, never average unit ratios."""
    values = dict(zip(names, means.T))
    out = {k: a for k, a in values.items()
           if k.startswith(('parent.', 'risk.', 'to_')) or k.endswith('.power')}
    for axis in AXES:
        target = values['native.'+axis+'.power']
        bayes = values['bayes.'+axis+'.power']
        if np.any(target < 1e-12) or np.any(bayes < 1e-12):
            raise ValueError('Unidentifiable contrast: negligible denominator')
        for path in PATHS + (RELAY if axis == 'first' else ()):
            name = path+'.'+axis
            out[name+'.skill'] = 1. - values[name+'.err'] / target
            out[name+'.slope'] = values[name+'.dot'] / target
        for path in ('native',) + PATHS:
            name = path+'.'+axis
            out[name+'.vs_bayes'] = 1. - values[name+'.bayes_err'] / bayes
        for kind in ('skill', 'slope'):
            term = '.'+axis+'.'+kind
            out['local_minus_broken'+term] = out['local'+term]-out['broken'+term]
            if axis == 'first':
                out['relay_minus_broken'+term] = out['relay'+term]-out['relay_broken'+term]
    for key in ('b', 'bad_a'):
        out['parent.ratio_'+key] = values['parent.a1']/values['parent.'+key]
    for key in ('bayes', 'wide', 'local', 'other', 'deep', 'broken'):
        out['risk.'+key+'_minus_native'] = values['risk.'+key] - values['risk.native']
    out['risk.bayes_minus_wide'] = values['risk.bayes'] - values['risk.wide']
    return out


def bootstrap(x, seed, count):
    """One count vector per history-group draw, shared by every measure."""
    n = len(x)
    rng = np.random.Generator(np.random.PCG64(seed))
    out = []
    for j in range(0, count, 128):
        b = min(128, count - j)
        ix = rng.integers(0, n, size=(b, n)) + n*np.arange(b)[:, None]
        w = np.bincount(ix.ravel(), minlength=n*b).reshape(b, n)
        out.append((w @ x)/n)
    return np.concatenate(out)


def summarize(folder, meta, domain, seed):
    names, data = load_data(folder, meta, domain)
    x = data.mean(0)
    baseline = metrics(names, x.mean(0, keepdims=True))
    seeds = metrics(names, data.mean(1))
    draws = metrics(names, bootstrap(x, seed, P['bootstrap']))
    alpha = P['alpha']
    primary = set(P['confirmatory'])
    if not primary.issubset(baseline):
        raise ValueError('Missing primary metric')
    rows = []
    for k in sorted(baseline):
        confirm = (domain == P['confirmatory_domain'] and k in primary)
        a = alpha / (2 * len(primary))
        lo, hi, adj_lo, adj_hi = np.quantile(draws[k], [alpha/2, 1-alpha/2, a, 1-a])
        row = dict(domain=domain, metric=k, estimate=baseline[k][0], low95=lo,
                   high95=hi, **{f'seed{s}': z for s, z in zip(P['seeds'], seeds[k])},
                   family_low=adj_lo if confirm else '', family_high=adj_hi if confirm else '',
                   positive=int(adj_lo > 0 and np.all(seeds[k] > 0)) if confirm else '')
        rows.append(row)
    return rows


def run(folder):
    meta = json.loads((folder/'run.json').read_text(encoding='utf-8'))
    if (meta['version'] != P['version'] or meta['weights'] != P['weights'] or
            meta['groups'] != P[meta['stage']+'_groups']):
        raise ValueError('Run and protocol disagree')
    for name in ('protocol.json', 'PROTOCOL.md'):
        raw = (HERE/name).read_bytes().replace(b'\r\n', b'\n')
        if hashlib.sha256(raw).hexdigest() != meta['sources'][name]:
            raise ValueError('Protocol changed since evaluation')
    rows = []
    for i, domain in enumerate(P['domains']):
        rows.extend(summarize(folder, meta, domain, 73051+i))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=HERE/'results')
    p.add_argument('--check', action='store_true', help='Compare with the published table')
    opt = p.parse_args()
    rows = run(opt.folder)
    path = opt.folder/'summary.csv'
    if opt.check:
        with path.open(encoding='utf-8', newline='') as f:
            known = list(csv.DictReader(f))
        if len(rows) != len(known):
            raise ValueError('Different row counts')
        for x, y in zip(rows, known):
            for k, v in x.items():
                if isinstance(v, str):
                    if v != y[k]:
                        raise ValueError((v, y[k]))
                else:
                    np.testing.assert_allclose(v, float(y[k]), atol=1e-9, rtol=1e-9)
        print('Verified', len(rows), 'summary rows.')
    else:
        with path.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        if row['family_low'] != '':
            print('{metric}: {estimate:.5f} [{family_low:.5f}, {family_high:.5f}]'
                  '  all conditions passed={positive}'.format(**row))


if __name__ == '__main__':
    main()
