"""Read-only queries over Model Lab's prepared report tables. No paths or expressions."""
import math
import re

import numpy as np

from .lab_notes import note
from .lab_agent_extras import EXTRA_HELP, EXTRA_COMMANDS, extra_query

HELP = '''Additional action strings (replace uppercase arguments; R1 denotes a pinned report):
find R1 WORD — search section and column names, use all for overview
columns R1 TABLE — numeric columns, finite counts and safe match keys
explain R1 TABLE FIELD — measurement definition
rows R1 TABLE START — up to 5 rows at zero-based index
stats R1 TABLE FIELD — full finite distribution and source extrema
group R1 TABLE FIELD KEY — summaries by identity or operator (e.g. 3.ffn_a → ffn_a), max 32 groups
filter R1 TABLE FIELD COLUMN eq|ne|lt|le|gt|ge VALUE — numeric condition or identity eq/ne (including operator)
changepoint R1 TABLE FIELD — single mean shift in table order
bootstrap R1 R2 TABLE FIELD KEY — paired mean delta 95% interval, same keys as compare
permutation R1 R2 TABLE FIELD KEY — paired two-sided mean sign-flip test
adjust R1 TABLE P_FIELD bonferroni|holm|bh — correct finite p-values across rows
rank R1 TABLE FIELD high|low|abs — five ranked rows
correlate R1 TABLE FIELD SECOND — Pearson on complete finite pairs
compare R1 R2 TABLE FIELD KEY — R2 minus R1 using unique KEY (e.g. component or component,position), never row order.
Use tools for quantitative claims, not estimates from chart samples. Cite report, table, column, counts and source indices. Check comparability; identical keys alone do not prove it.'''
COMMANDS = {'find': 3, 'columns': 3, 'explain': 4, 'rows': 4, 'stats': 4, 'rank': 5, 'correlate': 5, 'compare': 6}
KEYS = {'name', 'component', 'layer', 'step', 'position', 'head', 'group', 'lag', 'channel', 'token', 'arm', 'contrast', 'intervention'}


COMMANDS.update(group=5, filter=7, changepoint=4, bootstrap=6, permutation=6, adjust=5)
HELP += '\n' + EXTRA_HELP
COMMANDS.update(EXTRA_COMMANDS)


def valid(command):
    if not isinstance(command, str) or len(command) > 220:
        return False
    parts = command.split()
    return bool(parts and COMMANDS.get(parts[0]) == len(parts) and all(re.fullmatch(r'[\w.,-]{1,96}', p) for p in parts))


def finite(v):
    return type(v) in (float, int) and math.isfinite(v)


def identity(row, keys):
    values = tuple(row.get(k) for k in keys)
    if not all(type(v) is int or (isinstance(v, str) and re.fullmatch(r'[\w.+ -]{1,64}', v)) for v in values):
        raise ValueError('Missing or unsupported match key; choose another key.')
    return values


def describe(values):
    x = np.asarray(values, dtype=np.float64)
    if not x.size:
        return {'n': 0, 'unavailable': 'No finite observations'}
    q = np.percentile(x, [5, 50, 95])
    return dict(n=len(x), mean=float(x.mean()), population_sd=float(x.std()),
                min=float(x.min()), p05=float(q[0]), median=float(q[1]), p95=float(q[2]), max=float(x.max()))


GROUP_KEYS = KEYS | {'operator', 'family', 'kind', 'condition'}


def group_key(row, key):
    if key == 'operator' and row.get(key) is None:
        component, = identity(row, ['component'])
        if not isinstance(component, str):
            raise ValueError('Expected layer.operator component')
        return re.sub(r'^\d+\.', '', component).split('.')[0]
    return identity(row, [key])[0]


def condition(column, op, literal):
    import operator
    comparisons = dict(eq=operator.eq, ne=operator.ne, lt=operator.lt, le=operator.le,
                       gt=operator.gt, ge=operator.ge)
    if op not in comparisons:
        raise ValueError('Unsupported comparison')
    compare = comparisons[op]
    try:
        target = float(literal)
    except ValueError:
        if column not in GROUP_KEYS or op not in ('eq', 'ne'):
            raise ValueError('Text requires an identity column and eq/ne')
        target = literal
    if isinstance(target, float) and not finite(target):
        raise ValueError('Expected finite threshold')

    def matches(row):
        value = row.get(column)
        if column == 'operator' and value is None and row.get('component') is not None:
            value = group_key(row, column)
        if isinstance(value, str) and column in GROUP_KEYS and op in ('eq', 'ne'):
            return compare(value, literal)
        return finite(value) and finite(target) and compare(value, target)
    return matches


def resample(delta, op, cancelled):
    draws = 4096
    n = len(delta)
    if n < 2 or n * draws > 32_000_000:
        raise ValueError('Need at least two complete pairs within the 32M resampling budget')
    x = np.asarray(delta, dtype=float)
    rng = np.random.default_rng(0)
    means = np.empty(draws)
    batch = min(256, 65536 // n)
    for start in range(0, draws, batch):
        if cancelled():
            raise InterruptedError
        size = (min(batch, draws-start), n)
        if op == 'bootstrap':
            samples = x[rng.integers(n, size=size)]
        else:
            samples = x * (2*rng.integers(2, size=size)-1)
        means[start:start+batch] = samples.mean(axis=1)
    result = dict(draws=draws, seed=0, statistic='mean paired delta', n=n)
    if op == 'bootstrap':
        result.update(ci95=np.percentile(means, [2.5, 97.5]).tolist(),
                      assumptions='Percentile bootstrap with replacement assumes independent, representative pairs; not clustered rows.')
    else:
        hits = int(np.count_nonzero(np.abs(means) >= abs(x.mean())))
        result.update(p_value=(hits+1)/(draws+1),
                      assumptions='Two-sided Monte Carlo sign flips (+1 correction); independent pairs exchangeable within pair under the null.')
    return result


def adjust(points, method):
    assumptions = {'bonferroni': 'FWER, arbitrary dependence', 'holm': 'Step-down FWER, arbitrary dependence',
                   'bh': 'Benjamini-Hochberg FDR, independent or positively dependent tests'}
    if method not in assumptions:
        raise ValueError('Expected bonferroni, holm or bh')
    p = np.asarray([v for _, v in points], dtype=float)
    if np.any((p < 0) | (p > 1)):
        raise ValueError('Expected p-values in [0, 1]')
    order = np.argsort(p, kind='stable')
    n = len(p)
    if method == 'bh':
        raw = p[order]*n / np.arange(1, n+1)
        corrected = np.minimum.accumulate(raw[::-1])[::-1]
    elif method == 'holm':
        corrected = np.maximum.accumulate(p[order]*np.arange(n, 0, -1))
    else:
        corrected = p[order]*n
    corrected = np.minimum(corrected, 1)
    return dict(method=method, n=n, significant_at_05=int(np.sum(corrected <= .05)),
                adjusted=[dict(row=points[i][0], p=points[i][1], adjusted_p=float(q))
                          for i, q in zip(order[:20], corrected[:20])],
                assumptions=assumptions[method] + '; all finite rows form one prespecified family; showing lowest 20 raw p-values.')


def query(reports, command, cancelled=lambda: False, *, ram_root=None, ram_source=None):
    """Each call returns bounded JSON data; rejected queries are observations, not commands."""
    if not valid(command):
        raise ValueError('Invalid report query')
    if command.split()[0] in EXTRA_COMMANDS:
        return extra_query(reports, command, cancelled, ram_root=ram_root, ram_source=ram_source)
    op, ref, *args = command.split()
    other = args.pop(0) if op in ('compare', 'bootstrap', 'permutation') else None
    table, *fields = args
    sections = reports[ref]['sections']

    def scan(rows):
        if len(rows) > 250_000:
            raise ValueError('Table exceeds the 250,000-row query budget; no partial statistics returned.')
        for i, row in enumerate(rows):
            if i % 512 == 0 and cancelled():
                raise InterruptedError
            yield i, row

    if op == 'find':
        hits = []
        for name, rows in sections.items():
            if not re.fullmatch(r'[\w.-]{1,96}', name):
                continue
            match = table.casefold()
            if match == 'all' or match in name.casefold() or any(match in k.casefold() for _, row in scan(rows) for k in row):
                hits.append([name, len(rows)])
        return dict(tables=hits[:40], total_matches=len(hits))
    rows = sections[table]
    if op == 'columns':
        counts, keys = {}, set()
        for _, row in scan(rows):
            keys.update(KEYS.intersection(row))
            for k, v in row.items():
                if finite(v) and re.fullmatch(r'[\w.-]{1,64}', k):
                    counts[k] = counts.get(k, 0)+1
        return dict(rows=len(rows), finite_counts=dict(list(counts.items())[:64]), numeric_columns=len(counts), candidate_keys=sorted(keys))
    field = fields[0]
    if op == 'explain':
        return dict(section=note(table), measurement=note(table, field) or 'No registered definition')
    if op == 'rows':
        start = int(field)
        if not 0 <= start < len(rows):
            raise ValueError('Row outside table')
        from .lab_agent import sample
        result = sample(rows[start:start+5])
        for i, row in result:
            metric = rows[start+i].get('metric')
            if isinstance(metric, str) and re.fullmatch(r'[\w. -]{1,48}', metric):
                row['metric'] = metric
        return dict(total=len(rows), rows=[[start+i, row] for i, row in result], max_numeric_fields=12)
    if other:
        keys = fields[1].split(',')
        if not set(keys) <= KEYS or len(keys) > 4 or other == ref:
            raise ValueError('Choose distinct pins and up to four supported identity fields.')
        left, right = reports[ref]['report'], reports[other]['report']
        if any(left.get(k) != right.get(k) for k in ('kind', 'study')):
            raise ValueError('Different report types or studies')
        hashes = [(r.get('prediction') or {}).get('token_sha256') for r in (left, right)]
        if all(hashes) and hashes[0] != hashes[1] and table != 'tensors':
            raise ValueError('Different input token hashes')
        def index(source):
            result = {}
            for i, row in scan(source):
                key = identity(row, keys)
                if key in result:
                    raise ValueError('Duplicate match key; use a unique composite key.')
                result[key] = (i, row.get(field))
            return result
        a, b = index(rows), index(reports[other]['sections'][table])
        pairs = []
        matched = 0
        for count, (key, (i, x)) in enumerate(a.items()):
            if count % 512 == 0 and cancelled():
                raise InterruptedError
            if key in b:
                matched += 1
                j, y = b[key]
                if finite(x) and finite(y):
                    pairs.append((y-x, i, j, x, y))
        delta = [p[0] for p in pairs]
        inference = resample(delta, op, cancelled) if op != 'compare' else {}
        top = sorted(pairs, key=lambda p: -abs(p[0]))[:5]
        return dict(**inference, direction=f'{other} minus {ref}', matched_keys=matched, left_only=len(a)-matched,
                    right_only=len(b)-matched, missing_pairs=matched-len(pairs), delta=describe(delta),
                    largest=[dict(delta=d, left_row=i, right_row=j, left=x, right=y) for d,i,j,x,y in top],
                    input_hash_match=True if all(hashes) and hashes[0] == hashes[1] else None,
                    limitation='Key match only; verify model, inputs and protocol before interpreting differences.')
    if op == 'group':
        key = fields[1]
        if key not in GROUP_KEYS:
            raise ValueError('Unsupported group key')
        groups = {}
        for i, row in scan(rows):
            if finite(row.get(field)):
                label = group_key(row, key)
                groups.setdefault(label, []).append(row[field])
                if len(groups) > 32:
                    raise ValueError('Exceeded 32-group budget')
        return dict(total=len(rows), excluded=len(rows)-sum(map(len, groups.values())),
                    groups=[dict(key=k, **describe(v)) for k, v in groups.items()],
                    assumptions='Equal weight per finite row; operator uses explicit operator or first component segment after numeric layer.')
    matches = condition(*fields[1:]) if op == 'filter' else None
    points = [(i, row[field]) for i, row in scan(rows) if finite(row.get(field)) and (not matches or matches(row))]
    result = dict(total=len(rows), excluded=len(rows)-len(points), definition=note(table, field))
    if matches:
        result.update(assumptions='Finite measurements only; missing or incompatible conditions excluded even for ne; text matches exactly.')
    if op == 'adjust':
        result.update(adjust(points, fields[1]))
    elif op == 'changepoint':
        n = len(points)
        result.update(n=n, assumptions='Ordered finite rows, gaps ignored; one least-squares mean shift, minimum two per side. Exploratory, not a significance test.')
        if n < 4:
            return dict(result, unavailable='Need four finite rows')
        x = np.asarray([v for _, v in points], dtype=float)
        splits = np.arange(2, n-1)
        sums = np.cumsum(x-x.mean())[splits-1]
        gain = sums**2 * n / (splits*(n-splits))
        best = int(np.argmax(gain))
        if x.min() == x.max() or gain[best] == 0:
            return dict(result, unavailable='No mean shift')
        k = int(splits[best])
        result.update(split_row=points[k][0], before=describe(x[:k]), after=describe(x[k:]),
                      sse_reduction=float(gain[best]))
    elif op == 'correlate':
        second = fields[1]
        pairs = [(x, rows[i][second]) for i,x in points if finite(rows[i].get(second))]
        result.update(n=len(pairs), excluded=len(rows)-len(pairs), pearson=None, second_definition=note(table, second))
        if len(pairs) >= 2 and all(min(col) != max(col) for col in zip(*pairs)):
            result['pearson'] = float(np.corrcoef(np.asarray(pairs, dtype=float).T)[0,1])
        else:
            result['unavailable'] = 'Need at least two finite pairs and variation in both columns.'
    elif op == 'rank':
        direction = fields[1]
        if direction not in ('high', 'low', 'abs'):
            raise ValueError('Expected high, low or abs')
        points.sort(key=lambda p: abs(p[1]) if direction == 'abs' else p[1], reverse=direction != 'low')
        result['ranked'] = [dict(row=i, value=x) for i,x in points[:5]]
    else:
        result.update(describe([x for _,x in points]))
        if points:
            result.update(min_row=min(points, key=lambda p:p[1])[0], max_row=max(points, key=lambda p:p[1])[0])
    return result
