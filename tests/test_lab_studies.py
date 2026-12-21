"""CLI integration on small native checkpoints; no user data or accelerators."""
from dataclasses import asdict, replace
import json

import numpy as np
import pytest

from devtools.diagnostics.model_health import main
from mini_llm.backend import BACKEND_NAME
from mini_llm.checkpoint import save_checkpoint
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.tokenizer.tokenizer import SimpleBPETokenizer
from tests.test_model_d import _tiny

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='CPU study contracts')


@pytest.fixture
def frozen_study(tmp_path):
    cfg = replace(_tiny(), tokenizer_vocab_size=512, dtype='float32')
    model = DecoderLanguageModel(cfg, rng_seed=12, dtype='float32')
    root = tmp_path/'snapshot'
    save_checkpoint(root, {p.name: p.data for p in model.parameters()}, training_state={'step': 5})
    (root/'config.json').write_text(json.dumps(asdict(cfg)))
    tokenizer = SimpleBPETokenizer(vocab_size=512)
    tokenizer.train([''.join(map(chr, range(32, 127)))])
    tokenizer.save(str(root/'tokenizer.json'))
    np.save(tmp_path/'probe.npy', np.arange(9)[None])
    np.save(tmp_path/'second.npy', np.arange(11, 20)[None])
    return root


@pytest.mark.parametrize('name,section', [('geometry','checkpoint'), ('meaning','scores'),
    ('convolution','token_lag_heatmap'), ('sensitivity','jacobian'), ('causal','summaries'),
    ('mechanisms','sae')])
def test_research_replay(tmp_path, frozen_study, name, section):
    args = ['snapshot', str(frozen_study), '--frozen', '--study', name]
    if name != 'meaning':
        args += ['--tokens', str(tmp_path/'probe.npy')]
    if name in ('mechanisms', 'causal'):
        args += ['--comparison', str(tmp_path/'second.npy')]
    if name == 'geometry':
        args += ['--baseline', str(frozen_study)]
    if name == 'convolution':
        args += ['--position', '3']
    main(['--output', str(tmp_path/'run'), *args])
    path = tmp_path/'run/report.json'
    report = json.loads(path.read_text())
    assert report['manifest']['version'] == 2 and report['checkpoint'] == str(frozen_study)
    assert report[name+'_'+section]
    main(['--output', str(tmp_path/'repeat'), 'replay', str(path), '--frozen'])
    repeat = json.loads((tmp_path/'repeat/report.json').read_text())
    assert all(repeat[k] == report[k] for k in report if k.startswith(name+'_'))
    if name == 'meaning':
        archive = frozen_study/'optimizer_state/auxiliary.npz'
        archive.parent.mkdir(exist_ok=True)
        np.savez(archive, x=np.zeros(1))
    elif name == 'causal':
        np.save(tmp_path/'second.npy', np.arange(9)[None])
    else:
        return
    with pytest.raises(ValueError, match='identity'):
        main(['--output', str(tmp_path/'drift'), 'replay', str(path), '--frozen'])
    assert not (tmp_path/'drift').exists()


def test_gui_uses_pinned_generation_for_study_replay_and_stream(frozen_study, tmp_path, monkeypatch):
    import fcntl
    import time
    pytest.importorskip('PySide6')
    from devtools.diagnostics import model_gui as gui, ram_storage
    if ram_storage.capacity() < (1 << 30) + 1000000:
        pytest.skip('needs tmpfs space for the GUI snapshot')
    monkeypatch.setattr(gui, 'LIBRARY', tmp_path/'reports')
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = gui.QApplication.instance() or gui.QApplication([])
    errors = []
    monkeypatch.setattr(gui.QMessageBox, 'warning', lambda *args: errors.append(args[-1]))
    lab = gui.Lab()
    lab.failure = errors.append

    def wait(done):
        deadline = time.monotonic()+12
        while not done() and not errors and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.01)
        assert not errors and done(), errors

    try:
        with (tmp_path/'snapshot.supervise.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            lab.choose_ram(str(frozen_study))
            wait(lambda: lab.ram_worker is None)
            pinned = lab.ram_path
            assert pinned.is_relative_to(ram_storage.SHM)
            dialog = gui.NewAnalysis(lab)
            assert all(edit.text() == str(frozen_study) for edit in (dialog.root, dialog.study.root, dialog.stream.root))
            old = frozen_study.rename(tmp_path/'rotated')
            dialog.mode.setCurrentIndex(4)
            picker = dialog.study.sample.choice
            picker.setCurrentIndex(picker.findData('math_general_short'))
            lab.run_analysis(dialog.arguments())
            wait(lambda: lab.path is not None)
            first = lab.path
            report = json.loads(first.read_text())
            assert report['analysis_sample']['id'] == 'math_general_short'
            assert report['manifest']['recipe']['checkpoint'] == report['checkpoint'] == str(frozen_study)
            assert str(pinned) not in first.read_text()
            lab.run_analysis(['replay', str(first), '--frozen'])
            wait(lambda: lab.path != first)
            assert json.loads(lab.path.read_text())['manifest'] == report['manifest']
            import shutil
            baseline = tmp_path/'baseline'
            shutil.copytree(old, baseline)
            with (tmp_path/'baseline.supervise.lock').open('w') as base_lock:
                fcntl.flock(base_lock, fcntl.LOCK_EX)
                previous = lab.path
                dialog.study.kind.setCurrentIndex(dialog.study.kind.findData('geometry'))
                dialog.study.baseline.setText(str(baseline))
                dialog.study.probe.setText(str(tmp_path/'probe.npy'))
                lab.run_analysis(dialog.arguments())
                wait(lambda: lab.path != previous)
                geometry = lab.path
                comparison = json.loads(geometry.read_text())
                assert comparison['baseline'] == str(baseline)
                assert comparison['manifest']['recipe']['baseline'] == str(baseline)
                assert lab.baseline_dir is None and lab.ram_path == pinned
                lab.run_analysis(['replay', str(geometry), '--frozen'])
                wait(lambda: lab.path != geometry)
                assert json.loads(lab.path.read_text())['geometry_checkpoint'] == comparison['geometry_checkpoint']
                assert lab.baseline_dir is None and lab.ram_path == pinned
            dialog.mode.setCurrentIndex(5)
            dialog.stream.tokens.setText(str(tmp_path/'probe.npy'))
            lab.run_analysis(dialog.arguments())
            wait(lambda: lab.path.name == 'manifest.json')
            assert json.loads(lab.path.read_text())['checkpoint'] == str(frozen_study)
            assert lab.ram_path == pinned and not frozen_study.exists()
            dialog.close()
            lab.release_ram()
            assert not pinned.exists()
            old.rename(frozen_study)
        main(['--output', str(tmp_path/'offline'), 'replay', str(first), '--frozen'])
        assert json.loads((tmp_path/'offline/report.json').read_text())['manifest'] == report['manifest']
    finally:
        lab.close()
