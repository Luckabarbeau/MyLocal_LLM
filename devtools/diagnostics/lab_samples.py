"""Read-only examples from the same local prompt bank as unified generation."""
from hashlib import sha256


def examples():
    from apps.benchmark.run_unified import DEFAULT_PROMPTS
    from mini_llm_eval.generation import prompts_from_file

    records = prompts_from_file(DEFAULT_PROMPTS)
    return {row['id']: row for row in sorted(records, key=lambda r: r['length'] != 'medium')}


def example(name):
    try:
        row = examples()[name]
    except KeyError as exc:
        raise ValueError(f'Unknown generation benchmark example: {name}') from exc
    text = row['prompt']
    return text, dict(bank='generation_prompts_v1', id=name, domain=row['domain'],
                      sha256=sha256(text.encode('utf-8')).hexdigest())


DEFAULT_EXAMPLES = {
    'checkpoint': 'science_stars_medium',
    'convolution': 'code_python_medium',
    'geometry': 'story_fantasy_long',
    'causal': 'story_mystery_medium',
    'sensitivity': 'math_primes_short',
    'mechanisms': 'science_fluids_medium',
}

# The manifest already pins the primary example. Pin the other family here so
# changing the local bank cannot silently change an automatic replay.
_COMPARISONS = {
    'code_cpp_long': '18fffeb774f4e0dbec440fc64c27dfd47b94a18d1aecba98e70411cd35747eb5',
    'story_fantasy_long': '2f80b9b5fc04db943761f186a63062b983f81d1365e8498e859bd9de6dfb5942',
}


def aligned_example(text, tokenizer, ids, limit):
    import numpy as np

    primary = next(row for row in examples().values() if row['prompt'] == text)
    key = 'story_fantasy_long' if primary['domain'] == 'coding' else 'code_cpp_long'
    other, info = example(key)
    if info['sha256'] != _COMPARISONS[key] or info['domain'] == primary['domain']:
        raise ValueError('automatic comparison example identity mismatch')
    encoded = tokenizer.encode(other)
    size = min(ids.shape[1], len(encoded), limit + 1)
    donor = np.asarray([encoded[:size]], dtype=np.int64)
    if size < 2 or np.array_equal(ids[:, :size-1], donor[:, :-1]):
        raise ValueError('automatic comparison needs distinct input prefixes')
    info.update(alignment='common token count, left prefixes', tokens=size,
                recipient_tokens=ids.shape[1], comparison_tokens=len(encoded))
    return ids[:, :size], donor, info
