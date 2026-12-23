"""Collect paired group statistics using frozen Phase I checkpoints."""
import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design import (P, HERE, PHASE1, histories, interventions, many, model_for,
                    net, targets, task, verify)

KEYS = ('00', '01', '10', '11')
MAIN = ('native', 'local', 'broken', 'deep', 'other')
RELAY = ('relay', 'relay_broken', 'end', 'body')


def ms(x):
    return np.square(x).reshape(len(x), -1).mean(1)


def dot(x, y):
    return (x * y).reshape(len(x), -1).mean(1)


def contrasts(y):
    # Input [group, cell, target, output]. Paired edges share every target.
    u, v, w, z = (y[:, i] for i in range(4))
    return {'first': np.stack((w-u, z-v), 1),
            'last': np.stack((v-u, z-w), 1),
            'interaction': (z-v)-(w-u)}


def reference(h, y, prior):
    s = np.stack([task.sufficient(h[k]) for k in KEYS], axis=1)
    dirs = task.mean_dir(s.reshape(-1, 2), prior).reshape(len(y), 4, 2)
    return task.A * task.rot(y[:, None, :, :], dirs)


def statistics(raw, parents, h, y, truth):
    # raw contains the zero-input prediction before the 8 independent targets.
    rel = {k: a[:, :, 1:] - a[:, :, :1] for k, a in raw.items()}
    parent = {k: a[:, 1:]-a[:, :1] for k, a in parents.items()}
    o = {}
    for name in ('a1', 'b', 'bad_a'):
        o['parent.'+name] = ms(parent['a'] - parent[name])
    ideal = reference(h, y, 'cont')
    wide = reference(h, y, 'wide')
    o['risk.bayes'] = ms(ideal - truth[:, None])
    o['risk.wide'] = ms(wide - truth[:, None])
    for name in MAIN:
        o['risk.'+name] = ms(raw[name][:, :, 1:] - truth[:, None])
        o['to_bayes.'+name] = ms(rel[name]-ideal)
        o['to_wide.'+name] = ms(rel[name]-wide)
        o['to_model.'+name] = ms(rel[name]-rel['native'])
    changes = {name: contrasts(a) for name, a in rel.items()}
    changes['bayes'] = contrasts(ideal)
    for axis in ('first', 'last', 'interaction'):
        nat = changes['native'][axis]
        oracle = changes['bayes'][axis]
        o['native.'+axis+'.power'] = ms(nat)
        o['bayes.'+axis+'.power'] = ms(oracle)
        paths = MAIN + (RELAY if axis == 'first' else ())
        for name in paths:
            dx = changes[name][axis]
            key = name+'.'+axis
            if name != 'native':
                o[key+'.dot'] = dot(dx, nat)
                o[key+'.err'] = ms(dx - nat)
            if name in MAIN:
                o[key+'.bayes_err'] = ms(dx - oracle)
    return o


@torch.inference_mode()
def block(model, domain, key, check=False):
    n = P['block']
    phi, h, err = histories(domain, n, key)
    cells, parent_caches, errors = interventions(model, h)
    errors['statistic'] = err
    # No target is available to the intervention constructor.
    y, truth = targets(phi, key)
    yy = np.concatenate((np.zeros_like(y[:, :1]), y), 1)
    raw = {}
    for name in MAIN + RELAY:
        out = torch.stack([many.suffix(model, cells[k][name], yy) for k in KEYS], 1)
        raw[name] = out.cpu().numpy().astype(np.float64)
    parents = {name: many.suffix(model, kv, yy).cpu().numpy().astype(np.float64)
               for name, kv in parent_caches.items()}
    if check:
        plain = net.predict(model, np.repeat(h['00'], len(yy[0]), axis=0),
                            yy.reshape(-1, 2)).reshape(yy.shape)
        errors['replay'] = float(np.max(abs(raw['native'][:, 0] - plain)))
        perturbed = yy.copy()
        perturbed[:, 2:] += 100
        rerun = many.suffix(model, cells['00']['local'], perturbed).cpu().numpy()
        errors['cross_talk'] = float(np.max(abs(raw['local'][:, 0, :2] - rerun[:, :2])))
        for key in ('replay', 'cross_talk'):
            verify(errors[key], P['max_output_error'], key)
    return statistics(raw, parents, h, y, truth), errors


def save_table(path, names, array):
    temp = path.with_suffix('.partial')
    with temp.open('wb') as f:
        with gzip.GzipFile(filename='', fileobj=f, mode='wb', mtime=0, compresslevel=6) as z:
            z.write((','.join(names)+'\n').encode('ascii'))
            np.savetxt(z, array, delimiter=',', fmt='%.11g')
    os.replace(temp, path)


def source_hash(path):
    # Same fingerprint for LF and CRLF checkouts.
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--stage', required=True, choices=['pilot', 'test'])
    parser.add_argument('--output', type=Path, help='Override the destination directory')
    args = parser.parse_args()
    folder = args.output or HERE / ('pilot' if args.stage == 'pilot' else 'results')
    folder.mkdir(parents=True, exist_ok=True)
    many.compute(args.device, threads=4)
    n = P[args.stage+'_groups']
    assert n % P['block'] == 0
    sources = [HERE / f for f in ['run.py', 'design.py', 'protocol.json', 'PROTOCOL.md']]
    sources += [PHASE1 / 'src' / f for f in ['task.py', 'many.py', 'net.py', 'stats_core.py']]
    info = dict(stage=args.stage, groups=n, version=P['version'], pytorch=str(torch.__version__),
                numpy=np.__version__, device=args.device, weights=P['weights'],
                sources={p.name: source_hash(p) for p in sources}, runs={})
    if args.device == 'cuda':
        info['gpu'] = torch.cuda.get_device_name()
    for seed in P['seeds']:
        model = model_for(seed)
        for domain in P['domains']:
            start = time.perf_counter()
            records = []
            max_errors = {}
            for offset in range(0, n, P['block']):
                # The data key never depends on the checkpoint seed.
                result, errs = block(model, domain, (args.stage, domain, offset), offset == 0)
                for name, value in errs.items():
                    max_errors[name] = max(max_errors.get(name, 0.), value)
                if not records:
                    names = sorted(result)
                if sorted(result) != names:
                    raise RuntimeError('Changed the group statistics schema between batches')
                a = np.column_stack([result[k] for k in names])
                if not np.isfinite(a).all() or a.shape != (P['block'], len(names)):
                    raise ValueError('Invalid group scores')
                records.append(a)
            table = np.column_stack((np.arange(n), np.concatenate(records)))
            path = folder / f'{domain}-{seed}.csv.gz'
            save_table(path, ['group']+names, table)
            timing = round(time.perf_counter() - start, 3)
            info['runs'][path.name] = dict(seconds=timing, max_errors=max_errors,
                                           sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            print(args.stage, seed, domain, n, 'groups', timing, 's', max_errors, flush=True)
        del model
    if args.device == 'cuda':
        info['max_allocated_mib'] = round(torch.cuda.max_memory_allocated()/2**20, 2)
    tmp = folder / 'run.json.partial'
    tmp.write_text(json.dumps(info, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    os.replace(tmp, folder / 'run.json')


if __name__ == '__main__':
    main()
