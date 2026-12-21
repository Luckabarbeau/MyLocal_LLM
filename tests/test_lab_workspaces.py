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


def test_checkpoint_prompt(app, tmp_path):
    from test_canonical_model_loading_0103c import _tiny_checkpoint
    path = tmp_path / 'native'
    _tiny_checkpoint(path)
    panel = gui.CheckpointPrompt()
    try:
        panel.select(str(path), 7)
        panel.prompt.setPlainText('hello')
        panel.tokens.setValue(2)
        panel.send()
        assert panel.process is None
        panel.confirm.setChecked(True)
        for _ in range(2):
            panel.send()
            wait(app, panel.send_btn.isEnabled)
            assert 'resident' in panel.status.text(), panel.status.text()
        assert panel.history.toPlainText().count('Model · step 7') == 2
        assert 'first token' in panel.status.text() and 'tok/s' in panel.status.text()
        worker = panel.process
        for mode in ('Temperature', 'Top-K', 'Top-P'):
            panel.sampling.setCurrentText(mode)
            panel.send()
            wait(app, panel.send_btn.isEnabled)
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
        panel.confirm.setChecked(True)
        panel.send()
        wait(app, panel.send_btn.isEnabled)
        assert 'differs' in panel.status.text()
    finally:
        panel.stop()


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
