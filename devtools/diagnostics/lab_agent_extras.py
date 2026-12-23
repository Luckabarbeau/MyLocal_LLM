"""Construct plot data and validated, non-executing research proposals."""
import json
import math
from pathlib import Path

from .lab_notes import note
from .lab_samples import DEFAULT_EXAMPLES
from .lab_studies import DEFAULTS, STUDIES, validate

ROOT = Path(__file__).resolve().parents[2]
EXTRA_COMMANDS = {'plot': 5, 'design': 3, 'load': 2, 'checkpoints': 1, 'weights': 1, 'weightstats': 2, 'provenance': 2,
                  'samples': 1, 'run': 4}
EXTRA_HELP = '''samples — list bounded benchmark example IDs/descriptions and default paired recommendations; no generation.
run MODE SAMPLE SPEC — request fresh CPU measurements on the loaded private read-only RAM snapshot. With the user's Allow bounded CPU measurements permission, the GUI executes the job under the selected limits and returns its new report before continuing this investigation. The Python query planner NEVER launches by itself. MODE is snapshot or convolution only. SAMPLE is a benchmark ID from samples, not a file. snapshot SPEC is default only. convolution SPEC is default or layer,position,lag,group; position may be auto. Default convolution uses layer 0, lag 1, group 0 and the LAST valid prediction position. The same SAMPLE pairs both modes. User-enabled CPU execution and time/memory budgets are required before any launch. Reports are saved even if all four pins are occupied; unpin an old report and inspect the returned library entry to query the new measurements. Use load MODEL_NAME first if no RAM snapshot is loaded. For other studies keep using design.
provenance R1 — compact saved model/study/step, example IDs, token shapes/hashes and replay fingerprints for a pinned report. Unknown is not absent; matching steps never establish matching inputs or models. No paths or parameter-hash inventory.\nweights — list parameter names in the currently loaded verified RAM snapshot (max 128 shown).\nweightstats TENSOR_NAME — exact streaming BF16/FP32 descriptive stats for one named parameter, no full model allocation.\ncheckpoints — list published checkpoint names and saved steps under the repository checkpoints/ directory. For a latest-checkpoint request, inspect this list and choose the matching model's highest saved step.
load MODEL_NAME — load the latest published checkpoint at checkpoints/MODEL_NAME into a private read-only RAM snapshot. The actual checkpoint step is verified after copy. No optimizer state is loaded. load R1 remains available for a checkpoint pinned by report R1.\nplot R1 TABLE X Y — scatter, use row for zero-based x. Included in the draft report.\ndesign STUDY default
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


def extra_query(reports, command, cancelled, *, ram_root=None, ram_source=None):
    op, *args = command.split()
    if op in ('samples', 'run'):
        if cancelled():
            raise InterruptedError('Execution planning cancelled')
        from .lab_agent_execution import prepare_execution, samples
        result = samples() if op == 'samples' else prepare_execution(ram_root, ram_source, *args)
        if cancelled():
            raise InterruptedError('Execution planning cancelled')
        return result
    if op == 'provenance':
        import re
        from .lab_agent_reports import describe
        ref = args[0]
        if not re.fullmatch(r'R[1-9][0-9]*', ref) or ref not in reports:
            raise ValueError('Expected a pinned report R#')
        if cancelled():
            raise InterruptedError('Report provenance cancelled')
        return dict(report=ref, **describe(reports[ref]['report']))
    if op == 'checkpoints':
        root = (ROOT / 'checkpoints').resolve(strict=True)
        found = []
        for entry in sorted(root.iterdir(), key=lambda item: item.name):
            if (entry.is_symlink() or not entry.is_dir() or entry.name.endswith('.previous')
                    or '.pending-' in entry.name):
                continue
            try:
                state = json.loads((entry / 'training_state.json').read_text())
            except (OSError, ValueError):
                continue
            found.append(dict(name=entry.name, step=state.get('step')))
        return dict(checkpoints=found[:128], truncated=len(found) > 128)
    if op in ('weights', 'weightstats'):
        if not ram_root or not ram_source:
            raise ValueError('Load the checkpoint into private RAM first.')
        from .lab_agent_weights import inventory, statistics
        if op == 'weights':
            return inventory(ram_root, ram_source)
        return statistics(ram_root, ram_source, args[0], cancelled)
    if op == 'load':
        ref = args[0]
        root = (ROOT / 'checkpoints').resolve(strict=True)
        if ref in reports:
            report = reports[ref]['report']
            source = report.get('checkpoint')
            if not isinstance(source, str):
                raise ValueError('Pinned report has no native checkpoint identity.')
            candidate = Path(source).resolve(strict=True)
        else:
            if not ref or ref in ('.', '..') or Path(ref).name != ref:
                raise ValueError('Checkpoint name must be a single directory name.')
            candidate = (root / ref).resolve(strict=True)
        if (not candidate.is_dir() or candidate.name.endswith('.previous') or '.pending-' in candidate.name
                or not candidate.is_relative_to(root)):
            raise ValueError('Only a published checkpoint inside repository checkpoints/ can be loaded.')
        return dict(load_checkpoint=ref, published_checkpoint=candidate.name,
                    report_step=reports[ref]['report'].get('step') if ref in reports else None,
                    note='Request a private read-only RAM copy; the current published step is verified after loading. Optimizer state is excluded.')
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
