import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from devtools.diagnostics import lab_ram, ram_storage
from mini_llm.checkpoint import save_checkpoint


def checkpoint(path, step):
    path.mkdir()
    for name in ('config.json', 'tokenizer.json'):
        (path / name).write_text('{}')
    save_checkpoint(path, {'a': np.array([step]), 'b': np.array([step])}, {'step': step},
                    {'step': step, 'supervised_tokens_total': 123, 'train_rng_state': {}})
    return path


@pytest.fixture
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(ram_storage, 'capacity', lambda: 2**32)
    with tempfile.TemporaryDirectory(dir=tmp_path) as folder:
        yield checkpoint(tmp_path / 'native', 2), Path(folder)


def test_pin_across_publication(folders, monkeypatch):
    source, folder = folders
    replacement = checkpoint(source.with_name('replacement'), 3)
    copy = shutil.copyfile

    def rotate(src, dst):
        copy(src, dst)
        if src.name == 'a.npy':
            source.rename(source.with_name('old'))
            replacement.rename(source)

    monkeypatch.setattr(shutil, 'copyfile', rotate)
    lab_ram.capture(source, folder)
    target = folder / source.name
    assert np.load(source / 'model_params/b.npy').item() == 3
    for key in ('a', 'b'):
        weight = target / f'model_params/{key}.npy'
        assert not weight.stat().st_mode & 0o222
        assert np.load(weight).item() == 2
    assert not (target / 'optimizer_state').exists()
    assert json.loads((target / 'training_state.json').read_text()) == {'step': 2, 'supervised_tokens_total': 123}


def test_reject_changed_files(folders, monkeypatch):
    source, folder = folders
    copy = shutil.copyfile

    def mutate(src, dst):
        copy(src, dst)
        if src.name == 'a.npy':
            (source / 'training_state.json').write_text('{"step": 4}')

    monkeypatch.setattr(shutil, 'copyfile', mutate)
    with pytest.raises(RuntimeError, match='changed during capture'):
        lab_ram.capture(source, folder)
    assert not list(folder.iterdir())


def test_ram_no_capacity(folders, monkeypatch):
    source, folder = folders
    monkeypatch.setattr(ram_storage, 'capacity', lambda: 0)
    with pytest.raises(MemoryError):
        lab_ram.capture(source, folder)
    assert not list(folder.iterdir())
    assert np.load(source / 'model_params/a.npy').item() == 2


@pytest.mark.parametrize('name', ['native.previous', 'native.pending-123'])
def test_reject_private_save_paths(folders, name):
    source, folder = folders
    with pytest.raises(ValueError, match='main checkpoint'):
        lab_ram.capture(source.with_name(name), folder)


def test_jepa_snapshot_keeps_only_analysis_weights(folders):
    source, folder = folders
    state = {'step': 2, 'train_rng_state': {}, 'jepa': {'enabled': True, 'cursor': 123,
             'config': {'semantic_head': {'state_dim': 4}, 'runtime': {'policy': 'training'}}}}
    (source/'training_state.json').write_text(json.dumps(state))
    archive = source/'optimizer_state/auxiliary.npz'
    archive.parent.mkdir(exist_ok=True)
    np.savez(archive, **{'weight.head': np.arange(4), 'm.head': np.ones(4)})
    original = archive.read_bytes()
    lab_ram.capture(source, folder)
    root = folder/source.name
    head_file = root/'optimizer_state/auxiliary.npz'
    with np.load(head_file, allow_pickle=False) as data:
        assert data.files == ['weight.head']
        np.testing.assert_array_equal(data['weight.head'], np.arange(4))
    assert not head_file.stat().st_mode & 0o222
    assert json.loads((root/'training_state.json').read_text()) == {
        'step': 2, 'jepa': {'enabled': True, 'config': {'semantic_head': {'state_dim': 4}}}}
    assert archive.read_bytes() == original


def test_retry_retired_generation(folders, monkeypatch):
    source, folder = folders
    replacement = checkpoint(source.with_name('next'), 9)
    copy = shutil.copyfile
    copies = []

    def retire(src, dst):
        copy(src, dst)
        copies.append(src.name)
        if len(copies) == 1:
            old = source.rename(source.with_name('retired'))
            replacement.rename(source)
            shutil.rmtree(old)

    monkeypatch.setattr(shutil, 'copyfile', retire)
    lab_ram.capture(source, folder)
    root = folder/source.name
    assert copies.count('a.npy') == 2 and list(folder.iterdir()) == [root]
    assert json.loads((root/'training_state.json').read_text())['step'] == 9
    for name in ('a', 'b'):
        assert np.load(root/'model_params'/f'{name}.npy').item() == 9


@pytest.fixture
def ram_gui(tmp_path, monkeypatch):
    pytest.importorskip('PySide6')
    from types import SimpleNamespace
    from PySide6.QtCore import QObject, Signal
    from devtools.diagnostics import model_gui as gui

    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = gui.QApplication.instance() or gui.QApplication([])
    monkeypatch.setattr(gui, 'LIBRARY', tmp_path / 'reports')
    monkeypatch.setattr(ram_storage, 'capacity', lambda: 2**32)
    # Exercise the GUI handoff without a subprocess, real checkpoint or /dev/shm allocation.
    monkeypatch.setattr(gui, 'tempfile', SimpleNamespace(TemporaryDirectory=lambda **kwargs:
        tempfile.TemporaryDirectory(dir=tmp_path, prefix=kwargs['prefix'])))

    class CaptureProcess(QObject):
        finished = Signal(int)
        errorOccurred = Signal(object)
        FailedToStart = gui.QProcess.FailedToStart

        def setWorkingDirectory(self, path):
            pass

        def setProcessEnvironment(self, env):
            pass

        def start(self, executable, args):
            self.args = args

        def kill(self):
            # Real QProcess may emit finished during waitForFinished on cancellation.
            self.finished.emit(9)

        def waitForFinished(self, timeout):
            return True

        def readAllStandardError(self):
            return b'synthetic capture failure'

        def errorString(self):
            return 'synthetic capture failure'

    monkeypatch.setattr(gui, 'QProcess', CaptureProcess)
    warnings = []
    monkeypatch.setattr(gui.QMessageBox, 'warning', lambda *args: warnings.append(args[-1]))
    w = gui.Lab()
    yield gui, w, warnings
    w.close()
    app.processEvents()


def finish_capture(w):
    lab_ram.capture(Path(w.pending_source), Path(w.pending_dir.name))
    w.ram_worker.finished.emit(0)


def test_gui_ram_reuses_replaces_and_releases(ram_gui, tmp_path):
    gui, w, warnings = ram_gui
    source = checkpoint(tmp_path / 'native', 2)
    ready, failed = [], []
    w.capture_ram(source, ready.append, failed=failed.append)
    finish_capture(w)
    old = w.ram_path
    assert ready == [old] and not failed and not warnings
    assert w.pending_dir is None and w.pending_ready is None and w.pending_failed is None
    assert not (old / 'model_params/a.npy').stat().st_mode & 0o222
    assert 'Private read-only' in w.ram_info.text()
    tip = w.ram_info.toolTip()
    for value in (str(source), str(old), f"{w.ram_meta['bytes']:,} bytes", '/dev/shm',
                  'not accumulated', 'old + new', 'baseline', 'Close checkpoint', 'crash'):
        assert value in tip
    w.prepare_checkpoint(source, ready.append)
    assert ready == [old, old] and w.ram_worker is None
    w.prepare_checkpoint(source, ready.append, expected=3, failed=failed.append)
    assert len(failed) == 1 and 'step' in failed[0]
    assert w.ram_path == old and old.exists()

    w.capture_ram(source, ready.append, failed=failed.append)
    assert old.exists() and Path(w.pending_dir.name).exists()
    finish_capture(w)
    assert not old.exists() and w.ram_path != old and ready[-1] == w.ram_path
    selected = w.ram_path
    w.release_ram()
    assert w.ram_path is None and not selected.exists()
    assert str(selected) not in w.ram_info.toolTip() and 'No checkpoint' in w.ram_info.text()
    assert np.load(source / 'model_params/a.npy').item() == 2


@pytest.mark.parametrize('failure', ['worker', 'start', 'step', 'metadata', 'busy', 'memory'])
def test_gui_ram_errors_preserve_selection(ram_gui, tmp_path, monkeypatch, failure):
    gui, w, warnings = ram_gui
    source = checkpoint(tmp_path / 'native', 2)
    w.capture_ram(source)
    finish_capture(w)
    old, old_dir = w.ram_path, w.ram_dir
    ready, failed = [], []
    w.capture_ram(source, ready.append, expected=3 if failure == 'step' else None, failed=failed.append)
    pending = Path(w.pending_dir.name)
    proc = w.ram_worker
    select = w.prompt_panel.select
    if failure == 'start':
        proc.errorOccurred.emit(gui.QProcess.FailedToStart)
    elif failure == 'worker':
        proc.finished.emit(1)
    else:
        lab_ram.capture(source, pending)
        if failure == 'metadata':
            file = pending / source.name / 'ram_snapshot.json'
            file.chmod(0o600)
            file.write_text('{invalid')
        elif failure == 'busy':
            w.process = object()
        elif failure == 'memory':
            def no_memory(*args):
                raise MemoryError()
            monkeypatch.setattr(w.prompt_panel, 'select', no_memory)
        proc.finished.emit(0)
        w.process = None
        monkeypatch.setattr(w.prompt_panel, 'select', select)
    # A late finish must not deliver a second callback after FailedToStart/cancellation.
    proc.finished.emit(1)
    assert not ready and len(failed) == 1 and failed[0] and not warnings
    assert w.ram_path == old and w.ram_dir is old_dir and old.exists()
    assert not pending.exists() and w.pending_dir is None and w.ram_worker is None
    assert w.pending_ready is None and w.pending_failed is None
    assert w.ram_add.isEnabled() and w.ram_release.text() == 'Close checkpoint'


def test_gui_ram_busy_notifies_without_disturbing_request(ram_gui, tmp_path):
    gui, w, warnings = ram_gui
    source = checkpoint(tmp_path / 'native', 2)
    ready, failed, rejected = [], [], []
    callback = failed.append
    w.capture_ram(source, ready.append, failed=callback)
    proc, pending = w.ram_worker, w.pending_dir
    w.capture_ram(source, ready.append, failed=rejected.append)
    w.prepare_checkpoint(source, ready.append, failed=rejected.append)
    assert len(rejected) == 2 and all('in progress' in error for error in rejected)
    assert w.ram_worker is proc and w.pending_dir is pending and w.pending_failed is callback
    assert not ready and not failed and not warnings
    finish_capture(w)
    assert ready == [w.ram_path] and not failed


@pytest.mark.parametrize('error', [OSError('tmpfs unavailable'), MemoryError()])
def test_gui_ram_allocation_notifies_and_preserves_selection(ram_gui, tmp_path, monkeypatch, error):
    gui, w, warnings = ram_gui
    source = checkpoint(tmp_path / 'native', 2)
    w.capture_ram(source)
    finish_capture(w)
    old = w.ram_path
    def unavailable(**kwargs):
        raise error
    monkeypatch.setattr(gui.tempfile, 'TemporaryDirectory', unavailable)
    ready, failed = [], []
    w.capture_ram(source, ready.append, failed=failed.append)
    assert not ready and len(failed) == 1 and failed[0] and not warnings
    assert w.ram_worker is None and w.pending_dir is None and w.ram_path == old and old.exists()


@pytest.mark.parametrize('selected', [False, True])
def test_gui_ram_cancel_notifies_after_cleanup(ram_gui, tmp_path, selected):
    gui, w, warnings = ram_gui
    source = checkpoint(tmp_path / 'native', 2)
    if selected:
        w.capture_ram(source)
        finish_capture(w)
    old = w.ram_path
    ready, failed = [], []
    w.capture_ram(source, ready.append, failed=lambda reason:
        failed.append((reason, pending.exists(), w.pending_dir, w.ram_worker)))
    pending = Path(w.pending_dir.name)
    proc = w.ram_worker
    w.release_ram()
    proc.finished.emit(1)
    assert failed == [('RAM capture cancelled', False, None, None)]
    assert not ready and not warnings and w.pending_ready is None and w.pending_failed is None
    assert w.ram_path == old and (old is None or old.exists())


def test_gui_ram_close_discards_callbacks_and_comparison_copies(ram_gui, tmp_path):
    gui, w, warnings = ram_gui
    source = checkpoint(tmp_path / 'native', 2)
    w.capture_ram(source)
    finish_capture(w)
    selected = w.ram_path
    w.capture_ram(source, baseline=True)
    finish_capture(w)
    old_base = Path(w.baseline_dir.name)
    w.capture_ram(source, baseline=True)
    finish_capture(w)
    base = Path(w.baseline_dir.name)
    assert not old_base.exists() and base.exists() and selected.exists()
    ready, failed = [], []
    w.capture_ram(source, ready.append, baseline=True, failed=failed.append)
    pending = Path(w.pending_dir.name)
    w.close()
    assert not ready and not failed and not warnings
    assert not any(path.exists() for path in (selected, base, pending))
    assert w.ram_path is None and w.baseline_dir is None and w.pending_dir is None
    assert w.pending_ready is None and w.pending_failed is None


def test_gui_context_menu_contrast_on_dark_palette(ram_gui):
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QMenu
    gui, w, warnings = ram_gui
    menu = QMenu(w)
    dark = menu.palette()
    dark.setColor(QPalette.Window, '#000000')
    dark.setColor(QPalette.WindowText, '#000000')
    menu.setPalette(dark)
    normal = menu.addAction('Copy')
    menu.addSeparator()
    disabled = menu.addAction('Unavailable')
    disabled.setEnabled(False)
    menu.ensurePolished()
    assert menu.palette().color(QPalette.Window).name() == '#ffffff'
    assert menu.palette().color(QPalette.WindowText).name() == '#192f49'
    menu.setActiveAction(normal)
    image = menu.grab().toImage()
    for action, foreground, background in ((normal, '#123849', '#d8f1ed'),
                                           (disabled, '#64748b', '#ffffff')):
        rect = menu.actionGeometry(action)
        colors = {image.pixelColor(x, y).name()
                  for x in range(rect.left(), rect.right() + 1)
                  for y in range(rect.top(), rect.bottom() + 1)}
        # Subpixel font antialiasing need not produce an exact foreground pixel.
        rgb = lambda color: tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
        assert any(max(abs(a - b) for a, b in zip(rgb(color), rgb(foreground))) <= 8
                   for color in colors)
        assert background in colors
    menu.close()
