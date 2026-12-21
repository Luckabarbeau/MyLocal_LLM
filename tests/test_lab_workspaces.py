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
                     'compare R1 R2 branches input_rms component', 'stats R1 branches input_rms', '',
                     'plot R1 branches row input_rms', 'design causal 0,3,42', '']
            answer = json.dumps(dict(answer='Check tensor scales.', action=moves[len(seen)-1]))
            self.wfile.write(json.dumps(dict(choices=[dict(message=dict(content=answer))])).encode())
    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            chat.port.setValue(server.server_port)
            chat.model.addItem('local-assistant')
            chat.assist.setChecked(True)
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
            assert len(seen) == 7
            last = json.loads(seen[-1]['messages'][-1]['content'])
            assert last['previous_views'][-2]['result']['delta']['mean'] == 3.
            assert last['previous_views'][-1]['result']['mean'] == 2.
            assert last['observation']['remaining_requests'] == 0
            assert 'Lab result' in chat.history.toPlainText()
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


def test_private_navigation_budget():
    from devtools.diagnostics.lab_agent import PrivateWorkspace
    space = PrivateWorkspace()
    sections = {f's{i}': [dict(value=i)] for i in range(10)}
    space.pin({'kind': 'snapshot'}, sections, [], 's0', None)
    for i in range(1, space.limit):
        state = space.observe()
        assert 'export visual report' not in state[1]
        space.navigate(state, f'table s{i}')
    assert space.observe()[1] == {}
    space.begin()
    assert space.observe()[0]['table'] == 's5'
    assert 'table s1' in space.observe()[1]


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
            self.wfile.write(b'{"choices":[{"message":{"content":"hello"}}]}')
    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            chat = gui.Chat()
            chat.port.setValue(server.server_port)
            chat.discover()
            wait(app, lambda: chat.model.count() == 1)
            chat.prompt.setText('hi')
            chat.send()
            wait(app, lambda: chat.reply is None)
            assert seen[0]['messages'] == [{'role':'user','content':'hi'}]
            assert 'hello' in chat.history.toPlainText()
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
