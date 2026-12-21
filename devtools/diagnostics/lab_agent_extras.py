"""Construct plot data and validated, non-executing research proposals."""
import math

from .lab_notes import note
from .lab_samples import DEFAULT_EXAMPLES
from .lab_studies import DEFAULTS, STUDIES, validate

EXTRA_COMMANDS = {'plot': 5, 'design': 3}
EXTRA_HELP = '''plot R1 TABLE X Y — scatter, use row for zero-based x. Included in the draft report.
design STUDY default — propose a CPU study for human review. Replace default with ordered comma-separated integers for: ''' + '; '.join(
    name + ' ' + (','.join(fields) or 'default') for name, (_, fields, _) in STUDIES.items()) + '''.
For a notebook or scientific report, use queries and plots, then finish with action="" and include hypothesis, controls and unresolved as additional JSON strings. The answer is the interpretation. A draft is automatic; only the user can save, publish or approve a study. Never infer independence from matching keys. Do not use row-level resampling on correlated layers or tokens.'''

DESIGNS = {
    'convolution': ('A particular lag contributes to prediction at the selected position.',
                    'Compare lag removal with the unmodified operator and other lags; avoid generalizing from one passage.'),
    'geometry': ('Representations change their geometry with depth on matched token positions.',
                 'Compare centered layer similarities on identical positions. Similarity is not evidence of redundancy.'),
    'causal': ('Patching the selected layer and position changes next-token loss.',
               'Compare donor, random and magnitude-matched patches against the baseline. One example cannot establish generalization.'),
    'sensitivity': ('The selected position has locally amplified responses to residual perturbations.',
                    'Check the step-size sweep and independent directions; separate routing changes from local derivatives.'),
    'meaning': ('Quantity, variable binding and logical distinctions are preserved differently across layers.',
                'Compare positives with controlled negatives by family; distinguish decoder and optional JEPA measurements.'),
    'mechanisms': ('Components ranked on discovery prompts also affect held-out behavior.',
                   'Compare exact interventions with estimates and independent validation; check reconstruction error.')}


def extra_query(reports, command, cancelled):
    op, *args = command.split()
    if op == 'design':
        study, spec = args
        if study not in STUDIES:
            raise ValueError('Unknown research study')
        _, fields, limits = STUDIES[study]
        if spec == 'default':
            options = {key: DEFAULTS[key] for key in fields}
            if study == 'convolution':
                options['position'] = options['lag']
        else:
            options = dict(zip(fields, map(int, spec.split(',')), strict=True))
        validate(study, options, None)
        hypothesis, controls = DESIGNS[study]
        plan = dict(study=study, options=options, sample=DEFAULT_EXAMPLES.get(study),
                    hypothesis=hypothesis, controls=controls)
        return dict(plan=plan, constraints=limits, status='Proposed only. Requires review of the loaded RAM snapshot and budgets.')
    ref, table, x, y = args
    rows = reports[ref]['sections'][table]
    if len(rows) > 250_000:
        raise ValueError('Plot exceeds the 250,000-row budget')
    points = []
    for i, row in enumerate(rows):
        if i % 512 == 0 and cancelled():
            raise InterruptedError
        a, b = i if x == 'row' else row.get(x), row.get(y)
        if all(type(v) in (float, int) and math.isfinite(v) for v in (a, b)):
            points.append((i, a, b))
    if not points:
        raise ValueError('No finite pairs for these axes')
    count = len(points)
    if count > 128:
        points = [points[round(i*(count-1)/127)] for i in range(128)]
    return dict(plot=dict(x=x, y=y, points=[[a,b] for _,a,b in points], total=count),
                source_rows=[i for i,_,_ in points], excluded=len(rows)-count,
                sampling='Up to 128 evenly spaced finite pairs in source order; use stats for extrema.',
                x_definition='Source row (zero-based)' if x == 'row' else note(table, x), y_definition=note(table, y))
