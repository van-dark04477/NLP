"""Paired Gaussian histories. Construction of patches never receives a target."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PHASE1 = HERE.parent / 'experiments_phase1'
sys.path.insert(0, str(PHASE1 / 'src'))

import many
import net
import task
from stats_core import uid

P = json.loads((HERE / 'protocol.json').read_text(encoding='utf-8'))
assert (P['tasks'], P['targets']) == (8, 8)
CUT = 20  # four full tasks, each [separator, u1, u2, v1, v2]


def verify(value, limit, name):
    if not np.isfinite(value) or value > limit:
        raise ValueError(f'{name} = {value}, expected at most {limit}')


def model_for(seed):
    path = PHASE1 / 'artifacts' / f'cont-{seed}-B' / 'last.pt'
    if hashlib.sha256(path.read_bytes()).hexdigest() != P['weights'][str(seed)]:
        raise ValueError(f'Unexpected checkpoint for {seed}')
    model = net.loadnet(str(path))
    if (model.env, model.depth, model.group, model.local, model.k) != ('cont', 6, 5, True, 2):
        raise ValueError('Unexpected Phase I architecture')
    return model


def rng_for(key, part):
    return np.random.default_rng(uid(P['version'], key, part))


def history(phi, rng):
    u, z, e, v = rng.normal(size=(4, len(phi), 8, 2))
    return np.concatenate((u + .5 * e, .8 * task.rot(u, task.direction(phi))
                           + .6 * z + .5 * v), axis=-1)


def mix(h, rng):
    """Independent signed Givens rotations in task space, applied to all 4 channels."""
    row = np.arange(len(h))[:, None]
    right = np.stack([rng.permutation(4) + 4 for _ in h])
    sign = rng.choice([-1., 1.], size=(len(h), 4, 1))
    a, b = h[:, :4], h[row, right]
    out = np.empty_like(h)
    out[:, :4] = (a + sign * b) / np.sqrt(2.)
    out[row, right] = (b - sign * a) / np.sqrt(2.)
    return out


def broken(h, first_only=False):
    out = h.copy()
    for k in ([0] if first_only else [0, 4]):
        out[:, k:k+4, 2:] = np.roll(h[:, k:k+4, 2:], 1, axis=1)
    return out


def join(a, b):
    return np.concatenate((a[:, :4], b[:, 4:]), axis=1)


def histories(domain, n, key):
    phi = task.angles(rng_for(key, 'angle'), domain, n)
    other = task.angles(rng_for(key, 'independent-angle'), 'cont', n)
    h = {name: history(phi, rng_for(key, name)) for name in ['a', 'b', 'r']}
    h['other'] = history(other, rng_for(key, 'other-history'))
    err = 0.
    for name in ['a', 'b']:
        a = h[name]
        q = h[name+'1'] = mix(a, rng_for(key, 'rotate-'+name))
        err = max(err, np.max(np.abs(task.sufficient(a) - task.sufficient(q))))
        h[name+'0'] = a
    verify(err, P['max_statistic_error'], 'sufficient statistics')
    h['bad_a'] = broken(h['a'])
    for j in range(2):
        h[f'w{j}'] = join(h['r'], h[f'b{j}'])
        for i in range(2):
            k = f'{i}{j}'
            h[k] = join(h[f'a{i}'], h[f'b{j}'])
            h['bad'+k] = broken(h[k])
            h['early_bad'+k] = broken(h[k], first_only=True)
    return phi, h, float(err)


def targets(phi, key):
    # Independent from the generators used for every prefix, even within a block.
    x, e, z = rng_for(key, 'targets').normal(size=(3, len(phi), P['targets'], 2))
    y = x + .5 * e
    t = .8 * task.rot(x, task.direction(phi)) + .6 * z
    return y, t


def stitch(ca, cb):
    # Reuse the original absolute positions. Never retokenize the second half.
    return tuple(torch.cat((a[:, :, :CUT], b[:, :, CUT:]), dim=2)
                 for a, b in zip(ca[1], cb[1]))


def local(background, l1):
    return [background[0], l1] + list(background[2:])


def relay(background, donor, start=CUT, stop=41):
    # Patch only already computed K/V arrays. No propagation inside the history.
    out = list(background[:2])
    for base, src in zip(background[2:], donor[2:]):
        out.append(tuple(torch.cat((x[:, :, :start], y[:, :, start:stop],
                                    x[:, :, stop:]), dim=2) for x, y in zip(base, src)))
    return out


def gap(a, b, positions=slice(None)):
    return torch.stack([(x[:, :, positions] - y[:, :, positions]).abs().amax()
                        for x, y in zip(a, b)]).amax()


def interventions(model, h):
    """All donors, receivers and masks are determined entirely by histories."""
    c = {name: many.cache(model, value) for name, value in h.items()
         if name not in ('a0', 'b0')}
    c['a0'], c['b0'] = c['a'], c['b']
    r = c['r']
    checks = {'stitch': [], 'same_local_tail': [], 'future_to_past': []}
    cells = {}
    for i in range(2):
        for j in range(2):
            k = f'{i}{j}'
            native, w = c[k], c[f'w{j}']
            split = stitch(c[f'a{i}'], c[f'b{j}'])
            checks['stitch'].append(gap(native[1], split))
            checks['same_local_tail'].append(gap(native[1], w[1], slice(CUT, None)))
            for layer in range(6):
                checks['future_to_past'].append(gap(native[layer], c[f'{i}{1-j}'][layer],
                                                    slice(0, CUT)))
            cells[k] = {
                'native': native,
                'local': local(r, split),
                'other': local(c['other'], split),
                'broken': local(r, c['bad'+k][1]),
                'deep': list(r[:2]) + list(native[2:]),
                'relay': relay(w, native),
                'relay_broken': relay(w, c['early_bad'+k]),
                'end': relay(w, native, 40, 41),
                'body': relay(w, native, 20, 40),
            }
    errors = {k: float(torch.stack(v).max()) for k, v in checks.items()}
    for name, err in errors.items():
        verify(err, P['max_cache_error'], name)
    parents = {name: c[name] for name in ('a', 'a1', 'b', 'bad_a')}
    return cells, parents, errors
