"""Exploratory paired rotations: remove every cross-task edge during prefill only."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design import (P, HERE, PHASE1, CUT, broken, gap, history, join, many, mix,
                    model_for, net, relay, rng_for, targets, task, verify)
from run import KEYS, contrasts, dot, ms, save_table, source_hash

MODES = ('full', 'body', 'end', 'private', 'cut', 'mismatch')
VERSION = 'isolated-prefix-v1'


def checkpoint(family, seed):
    if family == 'cont':
        return model_for(seed), P['weights'][str(seed)]
    locks = json.loads((PHASE1/'analysis/phase1_final_manifest.json').read_text(encoding='utf-8'))
    digest, = [a['sha256'] for a in locks['models'] if a['env'] == family and a['seed'] == seed]
    path = PHASE1 / 'artifacts' / f'{family}-{seed}-B' / 'last.pt'
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(str(path))
    model = net.loadnet(str(path))
    if (model.env, model.depth, model.group, model.local, model.k) != (family, 6, 5, True, 2):
        raise ValueError('Unexpected ablation architecture')
    return model, digest


def twins(key):
    n = P['block']
    r = rng_for(key, 'centers')
    phi = np.deg2rad(45. + 180.*r.integers(0, 2, size=n) + r.uniform(-15., 15., size=n))
    a, b, c = (history(phi, rng_for(key, name)) for name in ['a', 'b', 'r'])
    first = [a, mix(a, rng_for(key, 'rotate-a'))]
    last = [b, mix(b, rng_for(key, 'rotate-b'))]
    h = {f'{i}{j}': join(x, y) for i, x in enumerate(first) for j, y in enumerate(last)}
    h.update({f'w{j}': join(c, x) for j, x in enumerate(last)})
    # task.rot(v, direction(pi/2)) = (v2, -v1). S transforms by (+pi/2).
    twin = {k: np.stack((x[:, :, 0], x[:, :, 1], x[:, :, 3], -x[:, :, 2]), axis=2)
            for k, x in h.items()}
    err = 0.
    for k in h:
        s = task.sufficient(h[k])
        expected = np.stack((-s[:, 1], s[:, 0]), 1)
        err = max(err, float(np.max(abs(task.sufficient(twin[k])-expected))))
    verify(err, P['max_statistic_error'], 'paired rotation')
    return [(phi, h), (phi+np.pi/2, twin)], err


def prefill(m, h, mode):
    """Subsequent target attention is unchanged, including access to all task slots."""
    if mode == 'mismatch':
        return prefill(m, broken(h), 'private')
    p = m.pack(many.tensor(h, m))
    n = p.size(1)
    assert n == 41
    x = m.input(p) + m.pos[:n]
    local = m.loc[:n, :n]
    global_mask = m.tri[:n, :n]
    mask = global_mask.clone()
    if mode == 'private':
        mask = local
    elif mode == 'end':  # only the final delimiter can read across tasks
        mask[:-1] = local[:-1]
    elif mode == 'body':
        mask[-1] = local[-1]
    elif mode == 'cut':
        mask[CUT:, :CUT] = False
    elif mode != 'full':
        raise KeyError(mode)
    out = []
    for i, layer in enumerate(m.layers):
        x, kv = layer(x, local if i == 0 else mask)
        out.append(kv)
    return out


def quadrature(order):
    u, w = np.polynomial.hermite.hermgauss(order)
    y = np.stack(np.meshgrid(u, u, indexing='ij'), -1).reshape(-1, 2)*np.sqrt(2*task.Q)
    weights = np.outer(w, w).ravel()/np.pi
    np.testing.assert_allclose(y.T @ (y*weights[:, None]), task.Q*np.eye(2), atol=1e-12)
    return y, weights


def risk(m, kv, phi, order):
    """Integrate out visible labels. Direction is relative to the known true angle."""
    y, w = quadrature(order)
    yy = np.broadcast_to(y, (len(phi), len(y), 2)).copy()
    parts = [many.suffix(m, kv, yy[:, start:start+16]) for start in range(0, len(y), 16)]
    f = torch.cat(parts, 1).cpu().numpy().astype(np.float64)
    u = task.A * task.rot(np.eye(2)[None], task.direction(phi)[:, None])
    known = y @ u
    loss = ((f-known)**2).mean(-1) @ w
    coef = np.einsum('bjo,ji->bio', f, w[:, None]*y) / task.Q
    reference_norm = np.linalg.norm(u, axis=(1, 2))
    norm = np.linalg.norm(coef, axis=(1, 2))
    angle = task.Q * (norm*reference_norm - (u*coef).sum((1, 2)))
    scale = task.Q/2 * (norm-reference_norm)**2
    rest = ((f-y@coef)**2).mean(-1) @ w
    verify(float(abs(loss-angle-scale-rest).max()), 1e-9, 'projection closure')
    return dict(mse=1.-task.Q*task.A**2+loss, direction=angle, scale=scale, residual=rest)


def random_risk(m, kv, phi, samples):
    """Independent normal integration, shared across arms and the paired windows."""
    truth = task.A * task.rot(samples, task.direction(phi))
    f = torch.cat([many.suffix(m, kv, x) for x in np.split(samples, 2, axis=1)], dim=1)
    return 1. - task.Q * task.A**2 + ms(f.cpu().numpy().astype(np.float64)-truth)


def maxgap(c1, c2, slot):
    return float(torch.stack([gap(x, y, slot) for x, y in zip(c1, c2)]).max())


def relative(m, kv, y):
    out = many.suffix(m, kv, y).cpu().numpy().astype(np.float64)
    return out[:, 1:] - out[:, :1]


def evaluate(m, phi, h, key, check):
    out, errors = {}, {}
    full = {k: prefill(m, h[k], 'full') for k in KEYS}
    private = {k: prefill(m, h[k], 'private') for k in KEYS}
    others = {k: prefill(m, h['00'], k) for k in ('body', 'end', 'cut', 'mismatch')}
    w = {j: prefill(m, h['w'+j], 'full') for j in '01'}
    transfers = {k: relay(w[k[1]], full[k]) for k in KEYS}
    # No path may carry earlier evidence into a private or cut tail.
    errors['private_tail'] = maxgap(private['00'], private['10'], slice(CUT, None))
    errors['private_end'] = maxgap(private['00'], private['11'], slice(40, None))
    errors['cut_tail'] = maxgap(others['cut'], prefill(m, h['10'], 'cut'), slice(CUT, None))
    errors['unaffected_prefix'] = maxgap(others['cut'], full['00'], slice(0, CUT))
    if check:
        errors['same_layer1'] = float(gap(full['00'][1], private['00'][1]))
        errors['prefill'] = maxgap(full['00'], many.cache(m, h['00']), slice(None))
    for name, value in errors.items():
        verify(value, P['max_cache_error'], name)

    y, _ = targets(phi, key)
    y = np.concatenate((np.zeros_like(y[:, :1]), y), axis=1)
    def delta(cells):
        return contrasts(np.stack([relative(m, cells[k], y) for k in KEYS], 1))
    nat, priv, carry = delta(full), delta(private), delta(transfers)
    for axis, t in nat.items():
        out[axis+'.power'] = ms(t)
        out[axis+'.err'] = ms(priv[axis]-t)
    out['relay.dot'] = dot(carry['first'], nat['first'])
    out['relay.err'] = ms(carry['first'] - nat['first'])
    extra = rng_for(key, 'normal-risk').normal(size=(len(phi), 32, 2))*np.sqrt(task.Q)
    for name, kv in dict(full=full['00'], private=private['00'], **others).items():
        v = risk(m, kv, phi, 17)
        out[name+'.mc'] = random_risk(m, kv, phi, extra)
        for metric, vec in v.items():
            out[name+'.'+metric] = vec
        if check:
            for order in (9, 23):
                other = risk(m, kv, phi, order)
                for metric, vec in v.items():
                    label = f'order{order}_'+metric
                    errors[label] = max(errors.get(label, 0.), float(np.max(np.abs(vec-other[metric]))))
    return out, errors


@torch.inference_mode()
def run(args):
    many.compute(args.device, threads=4)
    folder = args.output or HERE/('pilot' if args.stage == 'pilot' else 'results')/'isolation'
    folder.mkdir(parents=True, exist_ok=True)
    n = P[args.stage+'_groups']
    sources = [HERE/name for name in ('isolation.py', 'FOLLOWUP.md', 'design.py', 'run.py', 'protocol.json')]
    sources.extend(PHASE1/'src'/f for f in ('many.py', 'net.py', 'task.py', 'stats_core.py'))
    meta = dict(groups=n, stage=args.stage, version=VERSION, pytorch=str(torch.__version__),
                device=args.device, numpy=np.__version__, runs={},
                sources={p.name: source_hash(p) for p in sources})
    if args.device == 'cuda':
        meta['gpu'] = torch.cuda.get_device_name()
    for family in ('cont', 'alt'):
        for seed in P['seeds']:
            model, weight = checkpoint(family, seed)
            start = time.perf_counter()
            chunks, maximum = [], {}
            for index in range(0, n, P['block']):
                key = (VERSION, args.stage, index)
                pair, error = twins(key)
                maximum['rotation'] = max(error, maximum.get('rotation', 0.))
                cols = {}
                for label, (phi, h) in zip(('base', 'turned'), pair):
                    scores, errors = evaluate(model, phi, h, key, index == 0)
                    for name, x in errors.items():
                        maximum[name] = max(x, maximum.get(name, 0.))
                    cols.update({label+'.'+k: v for k, v in scores.items()})
                if index == 0:
                    names = sorted(cols)
                assert sorted(cols) == names
                chunks.append(np.column_stack([cols[k] for k in names]))
            a = np.column_stack((np.arange(n), np.concatenate(chunks)))
            if not np.isfinite(a).all():
                raise ValueError('Non-finite scores')
            path = folder / f'{family}-{seed}.csv.gz'
            save_table(path, ['group'] + names, a)
            seconds = round(time.perf_counter()-start, 3)
            meta['runs'][path.name] = dict(weight=weight, seconds=seconds, max_errors=maximum,
                                           sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            print(family, seed, seconds, 's', 'max |MSE17-MSE23|', maximum['order23_mse'], flush=True)
            del model
    if args.device == 'cuda':
        meta['max_allocated_mib'] = round(torch.cuda.max_memory_allocated()/2**20, 2)
    tmp = folder/'run.json.partial'
    tmp.write_text(json.dumps(meta, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    os.replace(tmp, folder/'run.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('pilot', 'test'))
    parser.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    parser.add_argument('--output', type=Path)
    run(parser.parse_args())
