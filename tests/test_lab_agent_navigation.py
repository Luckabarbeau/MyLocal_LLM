"""Exercise automatic application tools through the real Qt chat/network lifecycle."""
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

pytest.importorskip('PySide6')
from PySide6.QtWidgets import QApplication
from devtools.diagnostics import model_gui as gui


def wait(app, predicate):
    end = time.monotonic() + 15
    while time.monotonic() < end:
        app.processEvents()
        if predicate():
            return
        time.sleep(.005)
    raise AssertionError('Timed out waiting for chat/application task')


def test_tools_start_without_report_discover_load_inspect_show_and_save(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(gui, 'LIBRARY', tmp_path/'reports')
    from devtools.diagnostics import lab_agent_extras as extras
    monkeypatch.setattr(extras, 'ROOT', tmp_path)
    checkpoint = tmp_path/'checkpoints'/'test_lineage'
    checkpoint.mkdir(parents=True)
    (checkpoint/'training_state.json').write_text('{"step": 92}')
    lab = gui.Lab()
    chat = lab.chat
    report = tmp_path/'analysis.json'
    report.write_text(json.dumps(dict(schema=1, kind='snapshot', step=80, elements=17,
                                     analysis_sample=dict(id='science_stars_medium', domain='science'),
                                     branches=[dict(component='0.convolution', input_rms=2., output_rms=8.),
                                               dict(component='0.attention', input_rms=4., output_rms=16.)],
                                     **{f'extra_{i}': [dict(value=i)] for i in range(45)})))
    lab.add_item(report)
    calls = ['checkpoints', 'load test_lineage', 'library', 'library', 'inspect L1', 'inspect L1',
             'find L1 all', 'find L1 all', 'provenance R1', 'table metadata', 'table branches',
             'open R1', 'open R1', 'stats R1 branches input_rms', 'stats R1 branches input_rms',
             'chart branches output_rms', 'show table', 'show chart', 'workspace checkpoints',
             'unpin R1', 'inspect L1', 'stats R1 branches input_rms']
    seen = []
    answer = '# Complementarity report\n\n' + 'Evidence and limitations.\n\n'*500

    def capture(source, ready=None, expected=None, *, failed=None, **kwargs):
        assert source.endswith('/checkpoints/test_lineage')
        assert chat.workspace_busy and not chat.activity.isHidden()
        def complete():
            lab.ram_path = tmp_path/'fake_ram'
            lab.ram_source = source
            lab.ram_state = {'step': 92}
            lab.ram_meta = {'bytes': 123}
            ready(lab.ram_path)
        gui.QTimer.singleShot(0, complete)
    monkeypatch.setattr(lab, 'capture_ram', capture)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            seen.append(payload)
            index = len(seen)-1
            if index < len(calls):
                message = dict(content=None, tool_calls=[dict(id=f'call_{index}', type='function',
                    function=dict(name='lab_query', arguments=json.dumps(dict(action=calls[index]))))])
                finish = 'tool_calls'
            else:
                message, finish = dict(content=answer), 'stop'
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(dict(choices=[dict(message=message, finish_reason=finish)])).encode())

    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            chat.port.setValue(server.server_port)
            chat.model.addItem('test-assistant')
            chat.assist.setChecked(True)
            assert chat.background.isChecked() and chat.private is None
            chat.prompt.setText('Find the latest checkpoint and show evidence in a full report')
            chat.send()
            wait(app, lambda: len(seen) == len(calls)+1 and chat.reply is None and not chat.workspace_busy)
            initial = json.loads(seen[0]['messages'][-1]['content'])['observation']
            assert initial['current'] is None and 'tools' in seen[0]
            transcript = seen[-1]['messages']
            results = [json.loads(m['content']) for m in transcript if m['role'] == 'tool']
            assert results[0]['checkpoints'] == [dict(name='test_lineage', step=92)]
            assert results[1]['loaded_step'] == 92
            assert results[2]['library'] == results[3]['library']
            assert results[2]['library'][0]['step'] == 80
            assert results[2]['library'][0]['analysis_sample']['id'] == 'science_stars_medium'
            assert results[4]['observation']['reports']['R1']['step'] == 80
            assert results[5]['pinned'] == 'R1' and results[5]['reused'] is True
            assert results[6]['recovery'] == results[7]['recovery'] == 'inspect L1'
            assert 'cached' not in results[7]  # Errors are not cached as measurements.
            by_command = dict(zip(calls, results))
            assert by_command['provenance R1']['analysis_sample']['id'] == 'science_stars_medium'
            assert by_command['table metadata']['table'] == 'metadata'  # Beyond the first menu page.
            assert by_command['open R1']['current'] == 'R1'
            assert by_command['stats R1 branches input_rms']['pinned_reports'] == ['R2']
            assert 'error' in by_command['stats R1 branches input_rms']  # A retired ref cannot reuse cached data.
            assert results[14]['mean'] == 3. and results[14]['cached'] is True
            private_selection = by_command['chart branches output_rms']
            assert private_selection['chart'] == ['branches', 'output_rms']
            assert private_selection['displayed_view']['chart'] is None  # Inspect does not display a report.
            assert by_command['show table']['shown'] == 'show table'
            shown = by_command['show chart']['displayed_view']
            assert shown['report'] == 'R1' and shown['step'] == 80
            assert shown['chart'] == ['branches', 'output_rms']
            assert by_command['unpin R1']['reports'] == {}
            assert results[20]['pinned'] == 'R2'
            assert lab.path == report and lab.section.currentData() == 'branches'
            assert lab.metric_picker.currentData() == ('branches', 'output_rms')
            assert chat.draft['answer'] == answer and chat.messages[-1]['content'] == answer
            assert not chat.pending_action and chat.activity.isHidden()
            chat.report_btn.click()
            saved = next((gui.LIBRARY/'agent_notebook').glob('entry-*.json'))
            assert json.loads(saved.read_text())['answer'] == answer
            html = next(saved.parent.glob('publication-*.html')).read_text()
            assert 'Complementarity report' in html and 'Evidence and limitations.' in html
            assert len([m for m in transcript if m['role'] == 'tool']) == len(calls)
        finally:
            server.shutdown()
            thread.join()
            lab.ram_path = None  # The injected loader owns no real snapshot.
            lab.close()


def test_empty_private_workspace_can_discover_checkpoints():
    from devtools.diagnostics.lab_agent import PrivateWorkspace
    space = PrivateWorkspace()
    assert space.observe()[0]['reports'] == {}
    assert space.observe()[0]['current'] is None


def test_inspect_reuses_frozen_pin_and_recovers_capacity(tmp_path, monkeypatch):
    from devtools.diagnostics.lab_agent import PrivateWorkspace
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(gui, 'LIBRARY', tmp_path/'empty_library')
    lab = gui.Lab()
    chat = lab.chat
    chat.cancelled = False  # Normally initialized by Send before tool execution.
    chat.private = PrivateWorkspace()
    reports = []
    for i in range(5):
        path = tmp_path/f'source_{i}.json'
        data = dict(schema=1, kind='snapshot', step=i, elements=17,
                    branches=[dict(component='0.conv', input_rms=float(i))])
        path.write_text(json.dumps(data))
        reports.append(path)
        if i < 4:
            prepared = gui.prepare(path)
            chat.private.pin(prepared[0], prepared[2], prepared[3], 'branches', ('branches', 'input_rms'), source=path)
    chat.library_sources = {f'L{i+1}': path for i, path in enumerate(reports)}
    received = []
    monkeypatch.setattr(chat, 'finish_private_query', lambda cmd, question, result: received.append(result))
    try:
        frozen = chat.private.reports['R1']
        reports[0].write_text('invalid replacement: frozen pin must not be reread')
        chat.workspace_action('inspect L1', 'reuse')
        assert received[-1]['pinned'] == 'R1' and received[-1]['reused'] is True
        assert chat.private.reports['R1'] is frozen and len(chat.private.reports) == 4
        chat.workspace_action('inspect L5', 'capacity')
        assert 'error' in received[-1] and 'unpin R2' in received[-1]['recovery']
        chat.private.navigate(chat.private.observe(), 'unpin R2')
        chat.workspace_action('inspect L5', 'after releasing a reference')
        wait(app, lambda: chat.query_worker is None and len(received) == 3)
        assert received[-1]['pinned'] == 'R5' and len(chat.private.reports) == 4
        assert chat.private.reports['R1'] is frozen
        assert reports[1].exists()  # Unpin does not delete a report.
    finally:
        lab.close()
