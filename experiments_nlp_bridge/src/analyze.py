"""Paired, domain-stratified analysis of the frozen five-history experiment.

Run: python src/analyze.py results
Read base.jsonl and instruct.jsonl. Only complete paired test data are accepted.
Write analysis.json (with a field dictionary) and group_metrics.csv. No inference.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools as it
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SIGNS = (-1, 1)
ALL_VOTES = tuple(''.join(v) for v in it.product('-+', repeat=5))
UNANIMOUS = ('-----', '+++++')
MAJORITY = tuple(v for v in ALL_VOTES if v.count('+') in (2, 3))
HISTORY = {'clean': UNANIMOUS, 'broken': UNANIMOUS, 'masked': UNANIMOUS,
           'conflict': MAJORITY}
MAIN = ('clean', 'conflict', 'broken', 'masked', 'explicit', 'nohist', 'semantic')
FIELDS = ('group', 'domain', 'condition', 'votes', 's', 'mirror', 'r', 'a', 'gold')
TESTS = ('clean_pos', 'clean_neg_reversed', 'conflict_over_60',
         'fixed_last_D_diff', 'clean_minus_broken')
B, SEED = 5000, 20261224


def require(ok, message):
    if not ok:
        raise ValueError(message)


def majority(v):
    return 1 if v.count('+') >= 3 else -1


def load(path):
    rows = {}
    for i, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        row = json.loads(line)
        uid = row['id']
        require(isinstance(uid, str) and uid and uid not in rows, f'{path}:{i} missing/duplicate id {uid}')
        require(all(k in row for k in FIELDS), f'{uid}: missing task metadata')
        require(type(row.get('g')) in (int, float) and math.isfinite(row['g']), f'{uid}: invalid g')
        require(all(type(row[k]) is int for k in ('group', 'mirror', 's', 'a', 'r', 'gold')),
                f'{uid}: noninteger metadata')
        require(isinstance(row['domain'], str) and isinstance(row['votes'], str)
                and row['domain'] and isinstance(row['condition'], str), f'{uid}: invalid group or domain')
        require(row['r'] in SIGNS and row['mirror'] in (0, 1), f'{uid}: invalid r/mirror')
        cond, v, s, a, gold = (row[k] for k in ('condition', 'votes', 's', 'a', 'gold'))
        if cond == 'semantic':
            require(a == s == 0 and gold == row['r'] * (1 - 2 * row['mirror']),
                    f'{uid}: invalid semantic task or option orientation')
        elif cond == 'nohist':
            require(s == gold == 0 and a in SIGNS, f'{uid}: invalid no-history task')
        else:
            require(s in SIGNS and a in SIGNS and gold == row['r'] * s * a, f'{uid}: incorrect gold')
        if cond in HISTORY:
            require(v in HISTORY[cond] and majority(v) == s, f'{uid}: incorrect votes or rule')
        elif cond in MAIN:
            require(v == '', f'{uid}: unexpected history votes')
        rows[uid] = row
    return rows


def validate(base, instruct, count=24, per_domain=3):
    mismatch = base.keys() ^ instruct.keys()
    require(not mismatch, f'Unpaired IDs: {sorted(mismatch)[:6]}')
    pairs = defaultdict(lambda: defaultdict(list))
    domains = {}
    for uid in sorted(base):
        x, y = base[uid], instruct[uid]
        require(all(x[k] == y[k] for k in FIELDS), f'{uid}: checkpoint task mismatch')
        for k in ('prompt', 'prompt_sha256'):
            if k in x or k in y:
                require(k in x and k in y and x[k] == y[k], f'{uid}: checkpoint {k} mismatch')
        group = x['group']
        require(domains.setdefault(group, x['domain']) == x['domain'], f'{group}: mixed target domains')
        pairs[group][x['condition']].append(uid)
    require(len(domains) == count and set(Counter(domains.values()).values()) == {per_domain},
            f'Expected {count} groups, {per_domain} per domain. Observed {dict(Counter(domains.values()))}')
    extras = sorted(set().union(*(set(v) for v in pairs.values())) - set(MAIN))
    for group, cells in pairs.items():
        require(set(cells) == set(MAIN) | set(extras), f'{group}: incomplete conditions')
        for cond, ids in cells.items():
            rows = [base[u] for u in ids]
            where = f'{group}/{cond}'
            if cond == 'semantic':
                t = Counter((z['r'], z['gold']) for z in rows)
                require(t == Counter({k: 6 for k in it.product(SIGNS, repeat=2)}),
                        f'{where}: unbalanced semantic control {t}')
                continue
            if cond in HISTORY:
                keys = [(z['votes'], z['mirror'], z['r'], z['a']) for z in rows]
                needed = it.product(HISTORY[cond], (0, 1), SIGNS, SIGNS)
            elif cond in ('explicit', 'nohist'):
                keys = [(z['s'], z['mirror'], z['r'], z['a']) for z in rows]
                needed = it.product(SIGNS if cond == 'explicit' else (0,), (0,), SIGNS, SIGNS)
            else:
                keys = [(z['votes'], z['s'], z['mirror'], z['r'], z['a']) for z in rows]
                needed = it.product({k[:-1] for k in keys}, SIGNS)
                needed = (k + (a,) for k, a in needed)
            require(Counter(keys) == Counter(needed), f'{where}: duplicate or missing factorial cells')
    return pairs, domains, list(MAIN) + extras


def pred(row):
    return 1 if row['g'] >= 0 else -1


def contribution(row):
    # Averaging the paired A/B rows yields r * [g(A) - g(B)] / 2.
    return row['r'] * row['a'] * row['g']


def mean(seq):
    values = list(seq)
    return math.fsum(values) / len(values)


def score(rows, cond):
    ans = {'p_A': mean(pred(z) == 1 for z in rows),
           'tie_rate': mean(z['g'] == 0 for z in rows)}
    if cond != 'nohist':
        ans['acc'] = mean(pred(z) == z['gold'] for z in rows)
        ans['nll'] = mean(np.logaddexp(0., -z['gold'] * z['g']) for z in rows)
    if cond == 'semantic':
        return ans
    ans['D'] = mean(contribution(z) for z in rows)
    aa = {(z['s'], z['votes'], z['mirror'], z['r'], z['a']): z for z in rows}
    changed = [(z, aa[k[:-1]+(-1,)]) for k, z in aa.items() if k[-1] == 1]
    ans['a_flip'] = mean(pred(x) != pred(y) for x, y in changed)
    if cond == 'nohist':
        return ans
    ans['a_both_correct'] = mean(pred(x) == x['gold'] and pred(y) == y['gold'] for x, y in changed)
    ans['strength'] = mean(z['s'] * contribution(z) for z in rows)
    for sign, name in [(1, 'pos'), (-1, 'neg')]:
        subset = [z for z in rows if z['s'] == sign]
        if subset:
            ans['D_' + name] = mean(contribution(z) for z in subset)
            ans['acc_' + name] = mean(pred(z) == z['gold'] for z in subset)
    if cond in ('clean', 'conflict'):
        # Mirror swaps semantic relations. Negating all votes then leaves letters unchanged.
        opposite = str.maketrans('+-', '-+')
        fixed = [(z, aa[(-1, v.translate(opposite), 1-m, r, a)])
                 for (s, v, m, r, a), z in aa.items() if s == 1]
        ans['same_letters_D_diff'] = mean(contribution(x)-contribution(y) for x, y in fixed)
        ans['same_letters_flip'] = mean(pred(x) != pred(y) for x, y in fixed)
        ans['same_letters_both_correct'] = mean(pred(x) == x['gold'] and pred(y) == y['gold']
                                                for x, y in fixed)
    return ans


def pivotal(rows):
    """All thirty positive-to-negative majority edges, matched on the same query."""
    cells = {(z['votes'], z['mirror'], z['r'], z['a']): z for z in rows}
    edges = defaultdict(list)
    for (v, m, r, a), x in cells.items():
        if x['s'] < 0:
            continue
        for i, vote in enumerate(v):
            if vote != '+':
                continue
            y = cells[(v[:i] + '-' + v[i+1:], m, r, a)]
            ax, ay = pred(x), pred(y)
            stats = (contribution(x)-contribution(y), ax == x['gold'] and ay == y['gold'],
                     ax != ay, ax != x['gold'] and ay != y['gold'])
            edges[str(i+1)].append(stats)
            edges['all'].append(stats)
            if i != 4:
                edges['fixed_last'].append(stats)
    names = ('D_diff', 'correct_flip', 'flip', 'wrong_flip')
    out = {}
    for which, n in [('all', 30), ('fixed_last', 24)] + [(str(j), 6) for j in range(1, 6)]:
        require(len(edges[which]) == n*8, f'Incomplete pivotal edges {which}')
        out[which] = dict(zip(names, map(mean, zip(*edges[which]))))
    return out


def summarize_group(all_rows, cells, conditions):
    output = {}
    def put(prefix, metrics):
        output.update({prefix+(k,): v for k, v in metrics.items()})
    scores = {}
    for cond in conditions:
        rows = [all_rows[i] for i in cells[cond]]
        scores[cond] = score(rows, cond)
        put(('conditions', cond), scores[cond])
        for r in SIGNS:
            subset = [z for z in rows if z['r'] == r]
            if subset:
                put(('conditions', cond, 'by_r', str(r)), score(subset, cond))
    edge = pivotal([all_rows[i] for i in cells['conflict']])
    for k, metrics in edge.items():
        put(('pivotal', k), metrics)
    clean = scores['clean']
    put(('gate', 'tests'), dict(zip(TESTS, (
        clean['D_pos'], -clean['D_neg'], scores['conflict']['acc'] - .6,
        edge['fixed_last']['D_diff'], clean['strength'] - scores['broken']['strength']))))
    put(('controls',), {
        'clean_minus_masked': clean['strength'] - scores['masked']['strength'],
        'clean_minus_conflict_acc': clean['acc'] - scores['conflict']['acc'],
        'clean_minus_conflict_strength': clean['strength'] - scores['conflict']['strength'],
    })
    return output


def weights(strata, n):
    rng = np.random.default_rng(SEED)
    w = np.zeros((B, n))
    for cols in strata.values():
        k = len(cols)
        w[:, cols] = rng.multinomial(k, np.full(k, 1/k), size=B)
    require(np.all(w.sum(1) == n), 'Invalid stratified resamples')
    return w


def insert(mapping, path, value):
    for k in path[:-1]:
        mapping = mapping.setdefault(k, {})
    mapping[path[-1]] = value


def intervals(values, w, family=1):
    point = np.mean(values, axis=0)
    p = .025/family
    low, high = np.quantile((w @ values) / values.shape[0], [p, 1-p], axis=0)
    return np.column_stack((point, low, high)).tolist()


def aggregate(mat, paths, strata, w, difference=False):
    out = {}
    main_indices = [i for i, path in enumerate(paths) if len(path) == 3 and path[0] == 'conditions']
    test_indices = [i for i, path in enumerate(paths) if path[:2] == ('gate', 'tests')]
    for path, value in zip(paths, intervals(mat, w)):
        if path[0] == 'gate':
            if not difference:
                insert(out, ('gate', 'nominal', path[-1]), value)
        else:
            insert(out, path, value)
    for domain, cols in strata.items():
        vals = intervals(mat[cols][:, main_indices], w[:, cols])
        for i, value in zip(main_indices, vals):
            _, cond, metric = paths[i]
            insert(out, ('conditions', cond, 'by_domain', domain, metric), value)
    if not difference:
        for i, result in zip(test_indices, intervals(mat[:, test_indices], w, family=2*len(TESTS))):
            insert(out, paths[i], result)
        gate = out['gate']
        gate['positive_lower_bound'] = {k: v[1] > 0 for k, v in gate['tests'].items()}
        gate['pass_numeric'] = all(gate['positive_lower_bound'].values())
        gate['clean_signs_by_r'] = all(
            sub['D_pos'][0] > 0 > sub['D_neg'][0]
            for sub in out['conditions']['clean']['by_r'].values())
    return out


def analyze(folder, count=24, per_domain=3):
    files = {model: folder/(model+'.jsonl') for model in ('base', 'instruct')}
    raw = {model: load(p) for model, p in files.items()}
    pairs, domains, conditions = validate(raw['base'], raw['instruct'], count, per_domain)
    ids = sorted(domains)
    strata = {d: [i for i, g in enumerate(ids) if domains[g] == d] for d in sorted(set(domains.values()))}
    w = weights(strata, len(ids))
    paths = None
    mats = {}
    for model, data in raw.items():
        rows = [summarize_group(data, pairs[g], conditions) for g in ids]
        if paths is None:
            paths = sorted(rows[0])
        require(all(sorted(row) == paths for row in rows), 'Unequal group metric schema')
        mats[model] = np.asarray([[row[k] for k in paths] for row in rows], dtype=np.float64)
        require(np.isfinite(mats[model]).all(), f'Nonfinite group estimates {model}')
    mats['instruct_minus_base'] = mats['instruct'] - mats['base']
    out = {'meta': {
        'groups': len(ids), 'groups_by_domain': dict(Counter(domains.values())),
        'rows_per_model': len(raw['base']),
        'rows_by_condition': dict(Counter(z['condition'] for z in raw['base'].values())),
        'input_sha256': {m: hashlib.sha256(p.read_bytes()).hexdigest() for m, p in files.items()},
        'bootstrap': {'seed': SEED, 'draws': B, 'strata': 'target domain',
                      'unit': 'independent material group, all variants and both models retained',
                      'weighting': 'equal group means, fixed number of groups within each domain'},
        'fields': {
            'intervals': '[mean, lower, upper] paired stratified percentile bootstrap, nominal 95% except gate.tests',
            'gate.tests': 'familywise 95%, two-sided Bonferroni over 2 checkpoints x 5 predeclared directional contrasts, pass when all lower bounds exceed 0',
            'gate.nominal': 'same tests with unadjusted 95% intervals',
            'gate.pass_numeric': 'five adjusted contrasts only. Check relation strata, semantic controls and independent domain replication separately',
            'by_domain': 'exploratory only. Target domain of the material group, including for semantic where reviews also come from other domains. Three test groups per domain',
            'by_r': 'review relation +1 same, -1 opposite. For semantic this refers to each assessed pair',
            'acc': 'forced A/B choice by A minus B logit g. Exact ties predict A',
            'nll': 'mean log(1+exp(-gold*g)), normalized over A/B, natural logs',
            'p_A': 'fraction of A predictions. tie_rate counts exact ties',
            'D': 'mean r*a*g across balanced demonstration flips. D_pos/D_neg condition on environment s=+1/-1',
            'strength': 'mean s*r*a*g, positive indicates rule-aligned response',
            'a_flip': 'prediction changes when target demonstration label swaps with history and texts fixed',
            'a_both_correct': 'both answers correct in that pair, as a fraction of all pairs',
            'same_letters': 'opposite votes plus mirror swap, same letter string. D_diff is positive minus negative aligned response, equal to twice strength by balance. Flip and both_correct are unconditional pair proportions',
            'pivotal': 'same target and mirror, one vote changes majority. All 30 edges, 24 fixing last, or 6 per position numbered 1 to 5. D_diff averages positive minus negative aligned response',
            'correct_flip': 'both edge endpoints correct / all edges. wrong_flip counts both wrong. flip is their sum',
            'instruct_minus_base': 'paired Instruct minus Base. Positive NLL difference means worse Instruct loss',
            'controls': 'nominal exploratory matched contrasts. clean_minus_masked is strength difference',
        }
    }}
    for name, mat in mats.items():
        out[name] = aggregate(mat, paths, strata, w, difference=name not in raw)
    with (folder/'group_metrics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        table = csv.writer(f)
        table.writerow(['model', 'group', 'domain', *('.'.join(path) for path in paths)])
        for model in raw:
            for g, values in zip(ids, mats[model]):
                table.writerow([model, g, domains[g], *values])
    (folder/'analysis.json').write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path, nargs='?', default=Path('results'))
    p.add_argument('--groups', type=int, default=24)
    p.add_argument('--per-domain', type=int, default=3)
    a = p.parse_args()
    results = analyze(a.folder, a.groups, a.per_domain)
    print(json.dumps({k: results[k]['gate'] for k in ('base', 'instruct')}, indent=2))
