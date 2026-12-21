"""Local study contracts shared by the snapshot CLI and Qt dialog (no backend import)."""
from importlib import import_module


STUDIES = {
    'convolution': ('Dynamic convolution', ('layer', 'position', 'lag', 'group'),
                    'Model D only. One sequence. Choose a position at or beyond the lag.'),
    'geometry': ('Representation geometry', (),
                 '3–512 input positions. An optional matched checkpoint requires a second FP32 model in RAM.'),
    'causal': ('Paired patch sweep', ('layer', 'position', 'seed'),
               'Use aligned donor IDs and independent recipient rows for paired intervals. Benchmark examples use an aligned cross-domain donor; other inputs without donors use synthetic controls.'),
    'sensitivity': ('Numerical sensitivity', ('position', 'seed'),
                    'One short sequence. Requires a model-sized gradient buffer, backward tape and multiple logit arrays.'),
    'meaning': ('Quantity, binding, logic and JEPA', (),
                'Built-in exact cases. A compatible saved JEPA head is optional. No input file required.'),
    'mechanisms': ('Sparse features and circuit screening', ('layer', 'seed', 'top_k'),
                   'Examples use a separate held-out domain automatically. Custom inputs require independent validation IDs. Equal shapes; no shared input rows. Up to 128 predictions per row.'),
}
DEFAULTS = dict(layer=0, position=0, lag=1, group=0, seed=42, top_k=1)


def validate(name, options, comparison):
    if name not in STUDIES or not isinstance(options, dict) or set(options) != set(STUDIES[name][1]):
        raise ValueError('invalid study or options')
    for key, value in options.items():
        if type(value) is not int or not int(key in ('lag', 'top_k')) <= value <= 2147483647:
            raise ValueError(f'invalid {key}')
    if name == 'convolution' and options['position'] < options['lag']:
        raise ValueError('select a prediction position at or beyond the requested lag')
    if comparison and name not in ('causal', 'mechanisms'):
        raise ValueError('comparison IDs are only used for causal or mechanisms studies')


def run(name, options, model, ids, *, comparison, baseline_model, root, tokenizer, automatic=None):
    validate(name, options, comparison)
    kwargs = options.copy()
    if comparison:
        import numpy as np
        kwargs['donor'] = np.load(comparison, allow_pickle=False, mmap_mode='r')
    elif automatic is not None:
        kwargs['donor'] = automatic
    elif name == 'mechanisms':
        raise ValueError('provide independent validation IDs for custom inputs')
    if name == 'geometry':
        kwargs['baseline_model'] = baseline_model
    if name == 'meaning':
        kwargs.update(root=root, tokenizer=tokenizer)
    analyze = import_module(f'.lab_{name}', __package__).analyze
    results = analyze(model, ids, **kwargs)
    # Section names cannot shadow checkpoint metadata (notably geometry's checkpoint).
    return {f'{name}_{key}' if not key.startswith(name+'_') else key: rows
            for key, rows in results.items() if rows}
