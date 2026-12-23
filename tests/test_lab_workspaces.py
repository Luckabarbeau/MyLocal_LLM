import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
import time
import weakref

import pytest

pytest.importorskip('PySide6')
from devtools.diagnostics import model_gui as gui
from devtools.diagnostics.lab_benchmark import execute


@pytest.fixture(scope='module')
def app():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    return gui.QApplication.instance() or gui.QApplication([])


def wait(app, done):
    limit = time.monotonic()+10
    while not done() and time.monotonic() < limit:
        app.processEvents()
        time.sleep(.01)
    assert done()


def test_follow_and_suite_tab(app, tmp_path, monkeypatch):
    monkeypatch.setattr(gui, 'LIBRARY', tmp_path/'reports')
    path = tmp_path/'log.csv'
    path.write_text('step,train_loss,lr,grad_norm,val_loss,steps_per_sec,supervised_tokens_step,supervised_tokens_total\n1,4,.01,1,,1,20,20\n')
    w = gui.Lab()
    w.run_analysis(['log', str(path)])
    wait(app, lambda: w.path)
    original = w.path.read_bytes()
    with path.open('a') as f:
        f.write('2,2,.02,1,3,1,30,50\n')
    w.follow.setChecked(True)
    wait(app, lambda: w.trace.ys == [4., 2.])
    assert w.path.read_bytes() == original
    w.tabs.setCurrentIndex(1)
    assert not w.timer.isActive() and w.pages.currentIndex() == 0
    w.tabs.setCurrentIndex(2)
    (tmp_path/'metrics.csv').write_text('benchmark_id,optimizer_step,cross_entropy\na,2,4.0\na,1,5.0\n')
    w.bench.start(dict(action='read', output=str(tmp_path)))
    wait(app, lambda: w.bench.process is None)
    assert w.bench.trace.ys == [5., 4.]
    w.close()


def test_generation_plan_and_run(tmp_path, monkeypatch):
    from mini_llm.evaluation import EvaluationEngine
    import mini_llm.serving_models as serving
    from types import SimpleNamespace
    model = tmp_path/'snap'
    (model/'model_params').mkdir(parents=True)
    (model/'training_state.json').write_text('{"step": 4}')
    (model/'tokenizer.json').write_text('{}')
    prompts = tmp_path/'bank.json'
    prompts.write_text(json.dumps({'prompts':[{'id':'x','domain':'math','prompt':'1+1='}]}))
    root = tmp_path/'out'
    args = dict(action='plan', checkpoint=str(model), output=str(root), suite=str(prompts),
                ids=['x'], seeds=[42], tokens=2, legacy=False)
    preview = execute(args, None)
    assert preview['expected'] == 1 and not root.exists()
    monkeypatch.setattr(serving, 'load_model', lambda spec: object())
    monkeypatch.setattr(EvaluationEngine, 'generate', lambda *a, **kw: SimpleNamespace(
        token_ids=[2], completion_tokens=1, wall_s=1, prefill_s=.2, decode_s=.8, text='two', to_dict=lambda: {}))
    seen = []
    result = execute(dict(args, action='run', preview=preview), lambda i,n: seen.append((i,n)))
    assert result['groups']['math'][0]['text'] == 'two' and seen == [(1,1)]
    assert execute(dict(action='read', output=str(root)), None) == result


def test_conversation_context():
    from types import SimpleNamespace
    from devtools.diagnostics.lab_prompt import conversation_prompt
    model = SimpleNamespace(context_length=512, encode=list)
    turns = [('first', ' one'), ('second', ' two')]
    tail = 'User: second\nAssistant: two\nUser: third\nAssistant:'
    assert conversation_prompt(model, turns, 'third', 4) == ('User: first\nAssistant: one\n' + tail, 0)
    model.context_length = len(tail) + 4
    assert conversation_prompt(model, turns, 'third', 4) == (tail, 1)


def test_checkpoint_prompt(app, tmp_path, monkeypatch):
    from test_canonical_model_loading_0103c import _tiny_checkpoint
    path = tmp_path / 'native'
    _tiny_checkpoint(path)
    from devtools.diagnostics import ram_storage
    if ram_storage.capacity() < 2**30 + 1000000:
        pytest.skip('insufficient tmpfs')
    monkeypatch.setattr(gui, 'LIBRARY', tmp_path/'reports')
    w = gui.Lab()
    panel = w.prompt_panel
    try:
        panel.select(str(path), 7)
        panel.prompt.setPlainText('hello')
        panel.tokens.setValue(2)
        for _ in range(2):
            panel.send()
            wait(app, lambda: w.ram_worker is None and panel.send_btn.isEnabled())
            assert 'resident' in panel.status.text(), panel.status.text()
        assert panel.history.toPlainText().count('Model · step 7') == 2
        assert 'first token' in panel.status.text() and 'tok/s' in panel.status.text()
        worker = panel.process
        assert not panel.turns
        panel.conversation.setChecked(True)
        for message in ('hello', 'world'):
            panel.prompt.setPlainText(message)
            panel.send()
            wait(app, panel.send_btn.isEnabled)
            assert not panel.prompt.toPlainText(), panel.status.text()
        assert [message for message, reply in panel.turns] == ['hello', 'world']
        panel.clear_btn.click()
        assert not panel.turns
        panel.conversation.setChecked(False)
        assert not panel.history.toPlainText() and not panel.prompt.toPlainText()
        assert panel.process is worker and panel.tokens.value() == 2
        panel.prompt.setPlainText('hello')
        for mode in ('Temperature', 'Top-K', 'Top-P'):
            panel.sampling.setCurrentText(mode)
            panel.send()
            wait(app, lambda: w.ram_worker is None and panel.send_btn.isEnabled())
            assert panel.process is worker, panel.status.text()
        panel.device.setCurrentIndex(1)
        assert panel.process is None and panel.environment().value('MINI_LLM_BACKEND') == 'cupy'
        panel.device.setCurrentIndex(0)
        panel.threads.setValue(1)
        assert panel.environment().value('OPENBLAS_NUM_THREADS') == '1'
        panel.keep.setChecked(False)
        panel.send()
        wait(app, panel.send_btn.isEnabled)
        assert panel.process is None and 'unloaded' in panel.status.text()
        panel.select(str(path), 8)
        assert not panel.history.toPlainText() and panel.process is None
        panel.send()
        wait(app, panel.send_btn.isEnabled)
        assert 'differs' in panel.status.text()
    finally:
        w.close()


@pytest.mark.skipif(not os.path.isdir('/dev/shm'), reason='Linux tmpfs required')
def test_shared_ram(app, tmp_path, monkeypatch):
    from pathlib import Path
    from test_canonical_model_loading_0103c import _tiny_checkpoint
    from mini_llm.checkpoint import save_checkpoint
    from devtools.diagnostics import ram_storage
    if ram_storage.capacity() < 2**30 + 1000000:
        pytest.skip('insufficient tmpfs')
    monkeypatch.setattr(gui, 'LIBRARY', tmp_path/'reports')

    source = tmp_path/'native'
    model = _tiny_checkpoint(source)
    errors = []
    monkeypatch.setattr(gui.QMessageBox, 'warning', lambda *args: errors.append(args[-1]))
    w = gui.Lab()
    try:
        w.choose_ram(str(source))
        wait(app, lambda: w.ram_worker is None)
        assert not errors, errors
        original = w.ram_path
        assert w.bench.ram_path == source and original == Path(w.prompt_panel.path)
        assert not hasattr(w.prompt_panel, 'confirm')
        dialog = gui.NewAnalysis(w)
        dialog.mode.setCurrentIndex(1)
        assert not hasattr(dialog, 'confirm')
        assert dialog.arguments()[:3] == ['snapshot', str(source), '--frozen']
        dialog.base.setText('other')
        assert '--baseline' in dialog.arguments()
        from devtools.diagnostics.lab_panels import BenchmarkDialog
        plan = BenchmarkDialog(w.bench)
        assert 'inactive' not in plan.confirm.text()
        plan.checkpoint.setText('other')
        assert 'inactive' not in plan.confirm.text()
        w.prompt_panel.prompt.setPlainText('hello')
        w.prompt_panel.tokens.setValue(2)
        w.prompt_panel.send()
        wait(app, w.prompt_panel.send_btn.isEnabled)
        assert 'resident' in w.prompt_panel.status.text(), w.prompt_panel.status.text()
        w.refresh_ram()
        wait(app, lambda: w.ram_worker is None)
        assert not original.exists() and w.ram_path.is_dir()
        w.capture_ram(source)
        pending = Path(w.pending_dir.name)

        w.release_ram()
        assert not pending.exists() and w.ram_path.is_dir()
        w.release_ram()
        save_checkpoint(source, {p.name:p.data for p in model.parameters()}, training_state={'step': 8})
        import fcntl
        with (tmp_path/'native.supervise.lock').open('w') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            panel = w.prompt_panel
            panel.select(str(source), None)
            panel.send()
            wait(app, lambda: w.ram_worker is None and panel.send_btn.isEnabled())
            assert not errors and panel.step == 8, errors
            assert 'resident' in panel.status.text(), panel.status.text()
            assert Path(panel.path) == w.ram_path != source
        live = w.ram_path
        w.release_ram()
        assert not live.exists() and w.bench.ram_path is None and w.prompt_panel.path is None
    finally:
        w.close()


def test_private_server_tool_wrapper():
    from devtools.diagnostics.lab_agent import proposal
    command = 'group R1 branches input_rms operator'
    wrapper = ('<tool_call>\n<function=group>\n<arguments>{"action": "' + command +
               '"}</arguments>\n</function>\n</tool_call>')
    assert proposal(wrapper, {}, tools=True) == ('', command)
    assert proposal(json.dumps({'action': command}), {}, tools=True) == ('', command)
    with pytest.raises(ValueError):
        proposal(wrapper, {})
    for bad in (wrapper.replace('function=group', 'function=rank'), wrapper + wrapper,
                wrapper.replace(command, 'shell ls'), wrapper.replace('{', 'not json')):
        with pytest.raises(ValueError):
            proposal(bad, {}, tools=True)


def test_local_agent(app, tmp_path, monkeypatch):
    from devtools.diagnostics.lab_agent import proposal
    monkeypatch.setattr(gui, 'LIBRARY', tmp_path/'reports')
    path = tmp_path/'saved.json'
    path.write_text(json.dumps(dict(schema=1, kind='snapshot', elements=17, step=12,
                                    branches=[dict(component='0.conv', input_rms=2.0)],
                                    tensors=[dict(name='private-weight', rms=1.0)])))
    lab = gui.Lab(path)
    wait(app, lambda: lab.path == path)
    chat = lab.chat
    seen = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            self.send_response(200)
            self.end_headers()
            moves = ['table tensors', 'open R1', 'table branches', 'chart tensors rms',
                     'columns R1 branches', 'find R1 rms',
                     'compare R1 R2 branches input_rms component', 'stats R1 branches input_rms', '',
                     'plot R1 branches row input_rms', 'design causal 0,3,42', '']
            if len(seen) == 10:
                calls = [dict(type='function', id=f'call_{i}', function=dict(name='lab_query', arguments=json.dumps(dict(action=cmd))))
                         for i, cmd in enumerate(['shell ls', *moves[9:11]])]
                choice = dict(finish_reason='tool_calls', message=dict(content=None, tool_calls=calls, reasoning_content='not for history'))
                self.wfile.write(json.dumps(dict(choices=[choice])).encode())
                return
            move = moves[len(seen)-1] if len(seen) < 10 else ''
            answer = json.dumps(dict(answer='Check tensor scales.', action=move))
            if move.startswith('stats '):
                answer = '<tool_call><function=stats><arguments>' + json.dumps({'action':move}) + '</arguments></function></tool_call>'
            self.wfile.write(json.dumps(dict(choices=[dict(message=dict(content=answer))])).encode())
    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            chat.port.setValue(server.server_port)
            chat.model.addItem('local-assistant')
            chat.assist.setChecked(True)
            assert chat.background.isChecked()
            chat.background.setChecked(False)  # Explicit review-only mode.
            chat.prompt.setText('Show tensors')
            chat.send()
            wait(app, lambda: chat.reply is None)
            assert seen[0]['model'] == 'local-assistant'
            assert str(tmp_path) not in json.dumps(seen)
            context = json.loads(seen[0]['messages'][-1]['content'])['observation']
            assert context['sample'][0][1]['input_rms'] == 2.0
            assert lab.section.currentData() == 'branches' and chat.pending_action == 'table tensors'
            chat.apply_btn.click()
            assert lab.section.currentData() == 'tensors' and not chat.pending_action
            assert proposal('{"answer":"x","action":"shell"}', chat.observation[1])[1] is None
            assert 'changed' in chat.agent.apply('table branches', chat.observation)
            exports = []
            monkeypatch.setattr(lab, 'open_visual', lambda: exports.append(True))
            chat.agent.apply('export visual report', chat.agent.observe())
            assert exports == [True]
            chat.background.setChecked(True)
            assert chat.pin_report()
            other = tmp_path/'other.json'
            other.write_text(json.dumps(dict(schema=1, kind='snapshot', elements=17, step=13,
                                             branches=[dict(component='0.conv', input_rms=5.)])))
            lab.load(other)
            wait(app, lambda: lab.path == other)
            assert chat.pin_report()
            chat.prompt.setText('Compare my reports')
            chat.send()
            wait(app, lambda: chat.reply is None and chat.query_worker is None)
            assert len(seen) == 9
            assert all(not {'max_tokens', 'max_completion_tokens', 'reasoning_effort', 'thinking_budget'}.intersection(p) for p in seen)
            last = json.loads(seen[-1]['messages'][-1]['content'])
            assert last['previous_views'][-2]['result']['delta']['mean'] == 3.
            assert last['previous_views'][-1]['result']['mean'] == 2.
            assert 'remaining_requests' not in last['observation']
            assert len(last['previous_views']) == 7
            assert 'Lab result' in chat.history.toPlainText()
            assert 'population_sd' not in chat.history.toPlainText()
            assert chat.history.textCursor().block().text() == 'local-assistant'
            assert last['observation']['current'] == 'R1'
            assert last['observation']['chart_sample'] == [[0, 1.0]]
            assert last['previous_views'][0]['sample'][0][1]['input_rms'] == 5.
            assert lab.path == other and lab.metric_picker.currentData() == ('branches', 'input_rms')
            assert not chat.pending_action and chat.apply_btn.isHidden()
            assert str(tmp_path) not in json.dumps(seen)
            from devtools.diagnostics.lab_agent_notebook import Notebook
            reviewed = []
            monkeypatch.setattr(lab, 'review_study', lambda plan: reviewed.append(plan))
            chat.prompt.setText('Plot and propose a study')
            chat.send()
            wait(app, lambda: chat.reply is None and chat.query_worker is None)
            assert not reviewed and chat.plan['study'] == 'causal'
            assert 'tools' not in seen[0] and seen[-1]['tools'][0]['function']['name'] == 'lab_query'
            transcript = seen[-1]['messages']
            assert 'not for history' not in json.dumps(transcript)
            assert [m['tool_call_id'] for m in transcript if m['role'] == 'tool'] == ['call_0','call_1','call_2']
            assert 'error' in json.loads(transcript[-3]['content'])
            assert json.loads(transcript[-2]['content'])['plot']['total'] == 1
            assert json.loads(transcript[-1]['content'])['plan']['options']['seed'] == 42
            assert chat.draft['steps'][0]['result']['plot']['points'] == [[0, 2.0]]
            chat.review_btn.click()
            assert reviewed == [chat.plan]
            root = tmp_path/'notebook'
            notebook = Notebook(chat, root)
            assert not root.exists()
            notebook.fields['unresolved'].setPlainText('Need independent cases')
            notebook.save()
            reopened = Notebook(chat, root)
            assert len(reopened.saved) == 1
            reopened.picker.setCurrentIndex(1)
            assert reopened.fields['unresolved'].toPlainText() == 'Need independent cases'
            monkeypatch.setattr(gui.QDesktopServices, 'openUrl', lambda url: True)
            reopened.export()
            assert '<svg' in next(root.glob('*.html')).read_text()
            reopened.attach()
            assert chat.attachment['unresolved'] == 'Need independent cases'
            chat.assist.setChecked(False)
            assert chat.private is None and not chat.background.isChecked()
            assert not chat.messages and chat.observation is None
        finally:
            server.shutdown()
            thread.join()
            lab.close()


def test_server_rejects_native_tools(app, tmp_path, monkeypatch):
    monkeypatch.setattr(gui, 'LIBRARY', tmp_path/'reports')
    path = tmp_path/'report.json'
    path.write_text(json.dumps(dict(schema=1, kind='snapshot', elements=1, step=1)))
    lab = gui.Lab(path)
    wait(app, lambda: lab.path == path)
    chat = lab.chat
    sent = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            sent.append('tools' in payload)
            self.send_response(400 if sent[-1] else 200)
            self.end_headers()
            self.wfile.write(b'{"error":"tools unsupported"}' if sent[-1] else
                             b'{"choices":[{"message":{"content":"Fallback answer"}}]}')

    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            chat.port.setValue(server.server_port)
            chat.model.addItem('text-only')
            chat.assist.setChecked(True)
            chat.background.setChecked(True)
            chat.prompt.setText('Explain my report')
            chat.send()
            wait(app, lambda: chat.reply is None)
            assert sent == [True, False]
            assert chat.draft['answer'] == 'Fallback answer'
        finally:
            server.shutdown()
            thread.join()
            lab.close()


def test_private_navigation_continues_past_six_requests():
    from devtools.diagnostics.lab_agent import PrivateWorkspace
    space = PrivateWorkspace()
    sections = {f's{i}': [dict(value=i)] for i in range(10)}
    space.pin({'kind': 'snapshot'}, sections, [], 's0', None)
    for i in range(1, 9):
        state = space.observe()
        assert 'export visual report' not in state[1]
        space.navigate(state, f'table s{i}')
    assert 'table s9' in space.observe()[1]
    space.begin()
    assert space.observe()[0]['table'] == 's8'
    assert 'table s1' in space.observe()[1]


def test_private_investigation_resets_tool_transcript():
    from devtools.diagnostics.lab_agent import PrivateWorkspace
    space = PrivateWorkspace()
    space.pin({'kind': 'snapshot'}, {'branches': [dict(component='0.conv', x=1)]}, [], 'branches', None)
    call = dict(type='function', id='call_1', function=dict(name='lab_query', arguments='{"action":"stats R1 branches x"}'))
    space.accept_calls([call])
    space.respond({'n':1})
    space.record_result('stats R1 branches x', {'n':1})
    assert [m['role'] for m in space.exchange] == ['assistant','tool']
    space.begin()
    assert space.steps == [] and space.exchange == [] and space.pending_calls == [] and space.rejected == set()
    assert space.observe()[0]['reports']['R1']['kind'] == 'snapshot'


def test_chat_composer_and_reader(app):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QDialog
    from devtools.diagnostics.lab_chat_widgets import Transcript
    chat = gui.Chat()
    sent = []
    chat.prompt.returnPressed.connect(lambda: sent.append(chat.prompt.text()))
    chat.prompt.setText('first')
    QTest.keyClick(chat.prompt, gui.Qt.Key_Return, gui.Qt.ShiftModifier)
    QTest.keyClicks(chat.prompt, 'second')
    assert not sent
    QTest.keyClick(chat.prompt, gui.Qt.Key_Return)
    assert sent == ['first\nsecond']
    answer = '**Evidence**\n\n| Family | N |\n|---|---|\n| conv | 16 |'
    chat.messages.append(dict(role='assistant', content=answer))
    chat.history.message('Model', answer, assistant=True)
    assert '**' not in chat.history.toPlainText()
    assert chat.history.document().rootFrame().childFrames()
    view = Transcript()
    view.resize(490, 480)
    view.show()
    view.message('You', 'Question ' * 140)
    view.message('Model', answer + '\n\n' + 'Result ' * 160, assistant=True)
    view.resize(320, 210)
    app.processEvents()
    assert 0 <= view.cursorRect().top() < 30
    view.close()
    assert not chat.activity.isVisible()
    chat.reply = object()
    chat.controls()
    assert not chat.activity.isHidden() and not chat.duration.isHidden()
    chat.reply = None
    chat.controls()
    assert chat.activity.isHidden()
    chat.copy_btn.click()
    assert app.clipboard().text() == answer
    expanded = []
    def inspect():
        dialog = app.activeModalWidget()
        if isinstance(dialog, QDialog):
            expanded.append(dialog.findChild(Transcript).toPlainText())
            dialog.accept()
    gui.QTimer.singleShot(0, inspect)
    chat.read_btn.click()
    assert expanded and 'Evidence' in expanded[0]
    chat.clear()
    assert not chat.copy_btn.isEnabled() and not chat.read_btn.isEnabled()
    chat.close()


def test_local_chat(app):
    seen = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"local"}]}')

        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            self.send_response(200)
            self.end_headers()
            if len(seen) == 1:
                self.wfile.write(b'{"choices":[{"message":{"content":"hello"}}]}')
            elif len(seen) == 2:
                self.wfile.write(json.dumps(dict(choices=[dict(finish_reason='stop', message=dict(content='abc '*5000+'END'))])).encode())
            else:
                self.wfile.write(b'{"choices":[{"finish_reason":"length","message":{"content":"partial text"}}]}')
    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            chat = gui.Chat()
            chat.port.setValue(server.server_port)
            chat.discover()
            wait(app, lambda: chat.model.count() == 1)
            assert chat.server_settings.isHidden()
            chat.settings_btn.click()
            assert not chat.server_settings.isHidden()
            chat.prompt.setText('hi')
            chat.send()
            assert chat.clock.isActive()
            wait(app, lambda: chat.reply is None)
            assert seen[0]['messages'] == [{'role':'user','content':'hi'}]
            assert 'hello' in chat.history.toPlainText()
            assert not chat.clock.isActive()
            assert 'max_tokens' not in seen[0]
            chat.messages *= 10
            chat.prompt.setText('long answer')
            chat.send()
            assert chat.reply.request().transferTimeout() == 0
            wait(app, lambda: chat.reply is None)
            assert len(seen[1]['messages']) == 21
            assert 'abc '*5000+'END' in chat.history.toPlainText()
            chat.prompt.setText('truncated')
            chat.send()
            wait(app, lambda: chat.reply is None)
            assert 'partial text' in chat.history.toPlainText() and 'server length limit' in chat.history.toPlainText()
            assert chat.prompt.text() == 'truncated' and len(chat.messages) == 22
            chat.clear()
            assert not chat.messages
            # The pending deferred reply deletion must not own the chat widget.
            widget = weakref.ref(chat)
            del chat
            assert widget() is None
            app.processEvents()
        finally:
            server.shutdown()
            thread.join()
