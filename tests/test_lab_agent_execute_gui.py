"""Drive agent tools without an LLM server; execute actual bounded CPU jobs on tiny Model D."""
import json
import time
from pathlib import Path

import pytest

pytest.importorskip('PySide6')
from devtools.diagnostics import model_gui as gui
from devtools.diagnostics.lab_agent import PrivateWorkspace
from tests.test_lab_agent_execution import captured, unchanged

SAMPLE = 'code_python_medium'


def wait(app, done):
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        app.processEvents()
        if done():
            return
        time.sleep(.005)
    raise AssertionError('Bounded CPU agent operation did not complete')


@pytest.fixture
def execution_lab(captured, tmp_path, monkeypatch):
    _, source, _, _ = captured()
    app = gui.QApplication.instance() or gui.QApplication([])
    monkeypatch.setattr(gui, 'LIBRARY', tmp_path/'reports')
    lab = gui.Lab()
    errors = []
    monkeypatch.setattr(gui.QMessageBox, 'warning', lambda *args: errors.append(str(args[-1])))
    lab.choose_ram(str(source))
    wait(app, lambda: lab.ram_worker is None)
    assert lab.ram_path and not errors, errors
    chat = lab.chat
    chat.model.addItem('direct-test-driver-no-server')
    chat.assist.setChecked(True)
    chat.private = PrivateWorkspace()
    chat.cancelled = False
    chat.run_mib.setValue(2048)
    chat.run_seconds.setValue(20)
    continuations = []
    def no_network(endpoint, question=None):
        continuations.append((endpoint, question))
        chat.controls()
    monkeypatch.setattr(chat, 'start', no_network)
    try:
        yield app, lab, chat, source, continuations, errors
    finally:
        if lab.process:
            chat.stop()
            wait(app, lambda: lab.process is None)
        lab.close()
        app.processEvents()


def drive(app, chat, continuations, command):
    before = len(continuations)
    chat.private.begin()
    chat.cancelled = False
    chat.private.accept_calls([dict(type='function', id=f'call_{before}', function=dict(
        name='lab_query', arguments=json.dumps(dict(action=command))))])
    chat.advance_private('Measure the loaded checkpoint, not an old report.')
    wait(app, lambda: len(continuations) > before and chat.query_worker is None and not chat.workspace_busy)
    tool = [m for m in chat.private.exchange if m['role'] == 'tool']
    assert len(tool) == 1
    assert tool[0]['tool_call_id'] == f'call_{before}'
    return json.loads(tool[0]['content'])


def test_fresh_execution_permission_failure_then_paired_measurements(execution_lab, tmp_path):
    app, lab, chat, source, continuations, errors = execution_lab
    before_source, before_ram = unchanged(source), unchanged(lab.ram_path)
    for i in range(4):
        old_path = tmp_path/f'old_{i}.json'
        old = dict(kind='snapshot', step=i, branches=[dict(component='0.conv', delta_rms=999.)])
        old_path.write_text(json.dumps(old))
        chat.private.pin(old, dict(branches=old['branches']), [('branches', 'delta_rms')],
                         'branches', ('branches', 'delta_rms'), source=old_path)
    denied = drive(app, chat, continuations, f'run snapshot {SAMPLE} default')
    assert 'not authorized' in denied['error'] and lab.process is None
    assert not gui.LIBRARY.exists()
    chat.allow_execution.setChecked(True)
    fresh = drive(app, chat, continuations, f'run snapshot {SAMPLE} default')
    assert fresh['executed'] is True and fresh['measured_step'] == 37
    assert fresh['report'] is None and 'unpin R1' in fresh['recovery']
    assert lab.report['step'] == 37 and lab.report['analysis_sample']['id'] == SAMPLE
    assert fresh['provenance']['input_tokens'] == lab.report['input_tokens']
    snapshot = lab.path
    data = json.loads(snapshot.read_text())
    assert data['branch_tokens']
    assert {'conv', 'attention'} <= {row['component'].split('.')[1] for row in data['branch_tokens']}
    assert all('position' in row and 'delta_rms' in row and 'residual_cosine' in row for row in data['branch_tokens'])
    assert data['input_tokens']['sha256'] == data['prediction']['token_sha256']
    assert data['manifest']['recipe']['checkpoint'] == str(source)
    drive(app, chat, continuations, 'unpin R1')
    pinned = drive(app, chat, continuations, 'inspect '+fresh['library_entry'])
    assert pinned['pinned'] == 'R5' and chat.private.reports['R5']['report']['step'] == 37
    convolution = drive(app, chat, continuations, f'run convolution {SAMPLE} default')
    assert convolution['executed'] is True and convolution['measured_step'] == 37
    conv = json.loads(lab.path.read_text())
    assert conv['analysis_sample'] == data['analysis_sample']
    assert conv['input_tokens'] == data['input_tokens']
    assert conv['study_options']['position'] == data['input_tokens']['prediction_positions'] - 1
    assert conv['study_options']['position'] > 1
    assert conv['convolution_interventions'] and conv['convolution_token_lag_heatmap']
    assert lab.path != snapshot and snapshot.is_file()
    assert unchanged(source) == before_source and unchanged(lab.ram_path) == before_ram
    assert not errors and not chat.execution_active and chat.activity.isHidden()


def test_budget_rejection_does_not_launch_or_claim_results(execution_lab):
    app, lab, chat, _, continuations, errors = execution_lab
    chat.allow_execution.setChecked(True)
    chat.run_mib.setValue(1)
    result = drive(app, chat, continuations, f'run snapshot {SAMPLE} default')
    assert result['executed'] is False and 'below the FP32 model' in result['error']
    assert lab.process is None and not gui.LIBRARY.exists() and not errors


def test_child_failure_returns_to_agent_without_modal_or_stale_report(execution_lab, monkeypatch):
    app, lab, chat, _, continuations, errors = execution_lab
    chat.allow_execution.setChecked(True)
    original = lab.start_analysis
    monkeypatch.setattr(lab, 'start_analysis', lambda args, **kwargs: original([*args, '--invalid-test-only-option'], **kwargs))
    result = drive(app, chat, continuations, f'run snapshot {SAMPLE} default')
    assert result['executed'] is False and 'CPU study failed' in result['error']
    assert not chat.execution_active and not chat.workspace_busy and not errors
    assert lab.ram_path.is_dir() and len(chat.private.reports) == 0


def test_stop_cancels_child_and_preserves_loaded_snapshot(execution_lab):
    app, lab, chat, _, continuations, errors = execution_lab
    chat.allow_execution.setChecked(True)
    chat.private.begin()
    chat.cancelled = False
    chat.private.accept_calls([dict(type='function', id='cancel_me', function=dict(
        name='lab_query', arguments=json.dumps(dict(action=f'run snapshot {SAMPLE} default'))))])
    chat.advance_private('Start then cancel the CPU measurement')
    wait(app, lambda: chat.execution_active and lab.process is not None and lab.process.state() == gui.QProcess.Running)
    chat.stop()
    wait(app, lambda: lab.process is None and not chat.workspace_busy)
    assert chat.cancelled and lab.ram_path.is_dir() and not errors
    assert not continuations and not chat.execution_active
