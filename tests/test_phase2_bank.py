from collections import Counter

import pytest

from benchmarks import capability_suite
from research.model_d.decoding_width import PROBES, PROSE
from research.model_d.phase2_bank import cases, score


def test_bank():
    dev, test = cases('dev'), cases('test')
    assert dev == cases('dev') and test == cases('test')
    categories = {row['category'] for row in dev}
    language = {'natural_language_completion', 'narrative_consistency'}
    assert len(categories) == 12 and language <= categories
    for rows, count in ((dev, 3), (test, 30)):
        assert Counter(row['category'] for row in rows) == dict.fromkeys(categories, count)
    for key in ('id', 'prompt'):
        assert len({row[key] for row in dev+test}) == 396
    old = [prompt for prompt, _ in {**PROBES, **PROSE}.values()]
    for row in dev+test:
        assert not any(prompt in row['prompt'] for prompt in old)
        assert row['stop'] == ['\n']
        if row['category'] in language:
            assert row['answer'].isalpha()
            assert score(row, row['answer'][:-1]) is False
        if 'answer' in row:
            assert 6 <= row['budget'] <= 12
            answer = row['answer']
            assert score(row, ' '+answer+'\n') is True
            for wrong in ('', answer+'0', answer+'\nextra', answer+' or maybe not'):
                assert score(row, wrong) is False
            if row['exact']:
                assert score(row, answer.swapcase()) is False
    with pytest.raises(ValueError):
        cases('train')


@pytest.mark.parametrize('lang', ['python', 'cpp'])
def test_functional(lang):
    row = next(r for r in cases('dev') if r['category'] == lang)
    verdict = score(row, 'x + x')
    if verdict is None:
        pytest.skip(f'{lang} sandbox unavailable')
    assert verdict is True
    assert score(row, 'x * y') is False
    assert score(row, 'x +') is False


@pytest.mark.parametrize('lang', ['python', 'cpp'])
def test_closed(monkeypatch, lang):
    row = next(r for r in cases('dev') if r['category'] == lang)
    monkeypatch.setattr(capability_suite, '_bubblewrap_available', lambda: False)
    assert score(row, '2*x') is None
    for invalid in ('2*x; return 0', '2*x\nx', '2*x # comment', 'exit(0)', ''):
        assert score(row, invalid) is False
