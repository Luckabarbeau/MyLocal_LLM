import json
from html.parser import HTMLParser

from devtools.diagnostics.lab_agent_publication import publish, read_entries, save_entry


def test_history_is_append_only_and_read_is_passive(tmp_path):
    directory = tmp_path / 'records'
    assert read_entries(directory) == []
    assert not directory.exists()
    entry = {'question': 'Δ loss?', 'steps': [{'action': 'measure', 'result': {'loss': 0}}]}
    first = save_entry(directory, entry)
    original = first.read_bytes()
    assert first.suffix == '.json' and json.loads(original) == entry
    second = save_entry(directory, {})
    assert second != first and first.read_bytes() == original
    (directory / 'entry-broken.json').write_text('{')
    (directory / 'entry-list.json').write_text('[]')
    (directory / 'other.json').write_text('{"private": true}')
    assert read_entries(directory) == [{}, entry]


def test_publication_separates_evidence_and_preserves_previous_output(tmp_path):
    entry = dict(question='Why?', hypothesis='Noise', controls='Fixed seed',
                 answer='Tentative explanation', unresolved='Repeat trial',
                 reports={'R1': dict(kind='test', step=42, study='ablation')},
                 steps=[dict(action='measure', result=dict(mean=0.25, plot=dict(
                     x='Layer', y='Loss', points=[[1, 2], [3, 4]], total=20)))])
    first = publish(tmp_path, [entry])
    page = first.read_text(encoding='utf-8')
    assert first.suffix == '.html'
    for text in ('Why?', 'Noise', 'Fixed seed', 'Repeat trial', 'R1', '42', 'ablation',
                 'measure', 'Layer', 'Loss', '2 points shown', 'Total: 20'):
        assert text in page
    assert page.index('Measurement evidence') < page.index('0.25') < page.index('Assistant interpretation')
    assert page.index('Assistant interpretation') < page.index('Tentative explanation')
    assert '<svg' in page and page.count('<circle') == 2
    second = publish(tmp_path, [])
    assert first != second and 'No entries' in second.read_text()
    assert first.read_text(encoding='utf-8') == page
    assert read_entries(tmp_path) == []


class OfflineCheck(HTMLParser):
    def handle_starttag(self, tag, attrs):
        assert tag not in {'a', 'img', 'script', 'iframe', 'link', 'foreignobject', 'use'}
        for name, _ in attrs:
            assert not name.startswith('on') and name not in {'href', 'src', 'xlink:href'}


def test_untrusted_data_is_text_not_markup(tmp_path):
    attack = '</title></svg><script>alert(1)</script><img src="https://example.org">&'
    plot = dict(x=attack, y=attack, total=attack, points=[[attack, 1], [2, 2], [None, 0]])
    entry = dict(question=attack, answer=attack, reports={attack: {'study': attack}},
                 steps=[dict(action=attack, result={'plot': plot, attack: attack})])
    page = publish(tmp_path, [entry]).read_text()
    OfflineCheck().feed(page)
    assert attack not in page and '&lt;script&gt;' in page
    assert page.count('<circle') == 1 and 'cx="340.000" cy="120.000"' in page


def test_missing_results_and_invalid_points(tmp_path):
    steps = [{}, {'result': None}, {'result': {'plot': {'points': [[], [1, float('inf')]]}}}]
    page = publish(tmp_path, [{}, {'steps': steps, 'reports': None}]).read_text()
    assert 'No steps recorded' in page and 'No result recorded' in page
    assert 'No finite points' in page and '<svg' not in page
