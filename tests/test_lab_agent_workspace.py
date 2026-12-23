"""Pure private-workspace contracts: frozen pins, bounded ownership and navigation."""
import json

import pytest

from devtools.diagnostics.lab_agent import PrivateWorkspace, proposal


def pin(space, *, source=None, value=1):
    report = dict(kind='snapshot', step=value)
    sections = dict(branches=[dict(input_rms=value)], manifest=[dict(step=value)])
    return space.pin(report, sections, [('branches', 'input_rms')],
                     'branches', ('branches', 'input_rms'), source=source)


def assert_accepted(space, action, actions):
    """Both native and JSON fallback validate against the same complete mapping."""
    space.accept_calls([dict(id='navigation', type='function', function=dict(
        name='lab_query', arguments=json.dumps(dict(action=action))))])
    assert space.next_action(actions) == action
    assert proposal(json.dumps(dict(answer='Navigate', action=action)), actions,
                    tools=True) == ('Navigate', action)
    space.respond(dict(accepted=action))


def test_canonical_source_repin_keeps_frozen_data_and_cursors(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path/'report.json'
    source.write_text('{"step": 1}')
    alias = tmp_path/'alias.json'
    alias.symlink_to(source)
    space = PrivateWorkspace()
    ref = pin(space, source='report.json')
    assert space.sources == {ref: source.resolve()}
    frozen = space.reports[ref]
    frozen['page'] = 2
    frozen['table'] = 'manifest'
    frozen['chart'] = None
    before = dict(frozen)
    pin(space, source=tmp_path/'other.json')
    source.write_text('{"step": 99}')

    for path in (alias, str(source), tmp_path/'missing'/'..'/'report.json'):
        assert pin(space, source=path, value=99) == ref
        assert space.current == ref
        assert space.reports[ref] is frozen
        assert space.reports[ref] == before
        assert frozen['report']['step'] == 1
        assert frozen['sections']['branches'] == [dict(input_rms=1)]
    assert len(space.reports) == 2

    space.navigate(space.observe(), 'unpin '+ref)
    fresh = pin(space, source=alias, value=99)
    assert fresh == 'R3' and space.reports[fresh]['report']['step'] == 99
    assert source.read_text() == '{"step": 99}'


def test_old_positional_callers_reuse_identity_without_resetting_cursors():
    space = PrivateWorkspace()
    report, sections = {}, dict(branches=[])
    ref = space.pin(report, sections, [], 'branches', None)
    frozen = space.reports[ref]
    frozen['page'] = 3
    assert space.pin(report, {}, [], None, None) == ref
    assert space.reports[ref] is frozen and frozen['page'] == 3
    assert frozen['sections'] is sections and frozen['table'] == 'branches'
    assert space.sources == {}


def test_four_unique_cap_unpin_fifth_and_no_id_reuse(tmp_path):
    space = PrivateWorkspace()
    paths = [tmp_path/f'{i}.json' for i in range(5)]
    for i, path in enumerate(paths):
        path.write_text(str(i))
    refs = [pin(space, source=path) for path in paths[:4]]
    assert refs == ['R1', 'R2', 'R3', 'R4']
    assert pin(space, source=paths[0], value=99) == 'R1'
    with pytest.raises(ValueError, match='unpin R#'):
        pin(space, source=paths[4])
    assert list(space.reports) == refs and space.current == 'R1'

    state = space.observe()
    assert_accepted(space, 'unpin R4', state[1])
    space.navigate(state, 'unpin R4')
    assert space.current == 'R1' and 'R4' not in space.sources
    assert pin(space, source=paths[4]) == 'R5'
    assert len(space.reports) == 4
    space.begin()
    space.navigate(space.observe(), 'unpin R5')
    assert space.current == 'R1'
    assert pin(space, source=paths[3]) == 'R6'
    assert [path.read_text() for path in paths] == list(map(str, range(5)))


def test_restored_report_numbers_are_reserved_even_when_unpinned():
    space = PrivateWorkspace()
    pin(space)
    space.reports['R12'] = space.reports.pop('R1')
    space.current = 'R12'
    del space._last_report_id  # Older restored state need not contain a counter.
    space.navigate(space.observe(), 'unpin R12')
    assert pin(space) == 'R13'
    space.reports['R20'] = dict(space.reports['R13'])
    assert pin(space) == 'R21'


def test_repeat_selected_and_visited_navigation_is_legal():
    space = PrivateWorkspace()
    pin(space)
    pin(space)
    selections = ['open R2', 'open R1', 'open R1', 'table branches',
                  'table branches', 'table manifest', 'table branches',
                  'chart branches input_rms', 'chart branches input_rms',
                  'open R2', 'open R1']
    for action in selections:
        state = space.observe()
        assert action in state[1]
        assert_accepted(space, action, state[1])
        space.navigate(state, action)
    assert space.current == 'R1'
    assert space.reports['R1']['table'] == 'branches'
    assert space.reports['R1']['chart'] == ('branches', 'input_rms')
    assert len(space.steps) == len(selections)
    assert ('R1', 'table branches', 0) in space.visited


def test_full_mapping_includes_targets_beyond_displayed_menu_page():
    space = PrivateWorkspace()
    sections = {f's{i}': [dict(value=i)] for i in range(45)}
    sections.update(manifest=[dict(step=8)], study_options=[dict(seed=42)])
    space.pin(dict(kind='snapshot'), sections, [('s44', 'value')], 's0', None)
    data, actions = space.observe()
    assert data['tables'] == list(sections)
    assert data['menu_page'] == 0 and data['menu_page_size'] == 40
    assert data['menu_items'] == 48
    for action in ('table manifest', 'table study_options', 'chart s44 value'):
        assert action not in data['available_actions']
        assert action in actions
        assert_accepted(space, action, actions)
        space.navigate(space.observe(), action)
    assert space.observe()[0]['table'] == 'study_options'
    assert space.observe()[0]['chart'] == ('s44', 'value')

    for action in ('next menu', 'previous menu', 'next menu', 'previous menu'):
        state = space.observe()
        assert_accepted(space, action, state[1])
        space.navigate(state, action)
    assert space.observe()[0]['menu_page'] == 0


@pytest.mark.parametrize('action', ['open R99', 'unpin R99', 'table missing',
                                  'chart branches absent', 'chart missing input_rms',
                                  'previous menu', 'next menu', 'shell ls'])
def test_arbitrary_targets_remain_blocked(action):
    space = PrivateWorkspace()
    pin(space)
    state = space.observe()
    assert action not in state[1]
    space.accept_calls([dict(id='bad', type='function', function=dict(
        name='lab_query', arguments=json.dumps(dict(action=action))))])
    with pytest.raises(ValueError, match='Unsupported private action'):
        space.next_action(state[1])
    with pytest.raises(ValueError, match='Unsupported private action'):
        proposal(json.dumps(dict(answer='No', action=action)), state[1], tools=True)
    with pytest.raises(KeyError):
        space.navigate(state, action)
    assert space.current == 'R1' and space.steps == []


def test_unpin_last_report_leaves_empty_workspace_and_preserves_external_data(tmp_path):
    space = PrivateWorkspace()
    source = tmp_path/'report.json'
    source.write_text('saved report')
    ref = pin(space, source=source)
    frozen = space.reports[ref]
    ram = dict(snapshot=object())
    space.ram = ram
    state = space.observe()
    assert_accepted(space, 'unpin R1', state[1])
    space.navigate(state, 'unpin R1')
    assert space.current is None and space.reports == {} and space.sources == {}
    assert space.observe() == (dict(current=None, reports={}, available_actions=[]), {})
    assert source.read_text() == 'saved report'
    assert frozen['sections']['branches'] == [dict(input_rms=1)]
    assert space.ram is ram
    assert pin(space) == 'R2'
