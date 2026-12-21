"""Headless checks for the optional PySide6 desktop extra."""
import json
import os
import time

import pytest

pytest.importorskip('PySide6')
from devtools.diagnostics import model_gui as gui


@pytest.fixture(scope='module')
def app():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    return gui.QApplication.instance() or gui.QApplication([])


def wait_for(app, check):
    deadline = time.monotonic() + 10
    while not check() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert check()


def test_gui_reports_and_process(app, tmp_path, monkeypatch):
    monkeypatch.setattr(gui, 'LIBRARY', tmp_path / 'library')
    csv = tmp_path / 'a sample.csv'
    csv.write_text('step,train_loss,lr,grad_norm,val_loss,steps_per_sec,supervised_tokens_step,supervised_tokens_total\n'
                   '1,4,.01,1,,1,20,20\n2,2,.02,1,3,1,30,50\n')
    w = gui.Lab()
    w.show()
    assert w.pages.currentIndex() == 0
    w.run_analysis(['log', str(csv)])
    wait_for(app, lambda: w.path is not None)
    assert w.trace.ys == [4., 2.]
    assert w.flags.isVisible() and w.library.count() == 1
    w.section.setCurrentIndex(w.section.findData('history'))
    w.search.setText('50')
    assert w.proxy.rowCount() == 1
    assert not w.grab().isNull()
    for kind in ('snapshot', 'timeline'):
        path = tmp_path / (kind+'.json')
        r = dict(schema=1, kind=kind, flags=[])
        if kind == 'snapshot':
            r.update(step=42, elements=10, tensors=[dict(name='embedding.W', rms=.1)])
        else:
            r.update(snapshots=[dict(step=20, ce=2.), dict(step=42, ce=1.)], changes=[])
        path.write_text(json.dumps(r))
        w.load(path)
        wait_for(app, lambda: w.path == path)
        assert w.title.text() == gui.TITLES[kind]
        assert not w.flags.isVisible()
    assert w.trace.ys == [2., 1.]
    w.close()


def test_gui_arguments(app):
    dialog = gui.NewAnalysis()
    dialog.mode.setCurrentIndex(1)
    dialog.root.setText('snapshot')
    dialog.switches['gradients'].setChecked(True)
    with pytest.raises(ValueError, match='probe'):
        dialog.arguments()
    dialog.probe.setText('file with spaces.txt')
    dialog.mute.setText('0.ffn, 0.attention')
    assert dialog.arguments() == ['snapshot', 'snapshot', '--frozen', '--text', 'file with spaces.txt',
                                  '--gradients', '--ablate', '0.ffn', '--ablate', '0.attention']
    dialog.lens.setText('0, 3')
    assert dialog.arguments()[6:9] == ['--lens', '0', '3']
    dialog.donor.setText('other.npy')
    dialog.patch_spec.setText('0.conv@1')
    dialog.circuit.setText('0.conv+0.ffn')
    dialog.switches['manifest'].setChecked(True)
    dialog.switches['semantic'].setChecked(True)
    args = dialog.arguments()
    assert '--manifest' in args and '--semantic' in args
    assert args[args.index('--patch-position')+1] == '1'
    assert args[args.index('--circuit')+1] == '0.conv+0.ffn'
    dialog.mode.setCurrentIndex(2)
    dialog.files.addItems(['b.json', 'a.json'])
    assert dialog.arguments() == ['timeline', 'b.json', 'a.json']
    dialog.close()


def test_activation_heatmap(app, tmp_path):
    import json
    path = tmp_path/'report.json'
    rows = [dict(component=c, position=t, residual_rms=float(t+i))
            for i, c in enumerate(('0.conv', 'final_norm')) for t in (0, 3)]
    path.write_text(json.dumps(dict(schema=1, kind='snapshot', elements=2, flags=[], lens=rows)))
    _, _, sections, _ = gui.prepare(path)
    table = gui.Records(sections['residual_rms_heatmap'], heatmap=True)
    assert table.scale == 4 and table.rowCount() == 2
    assert table.data(table.index(1, 2), gui.Qt.UserRole) == 4
    assert table.data(table.index(0, 1), gui.Qt.BackgroundRole) != table.data(table.index(1, 2), gui.Qt.BackgroundRole)
    dialog = gui.NewAnalysis()
    dialog.mode.setCurrentIndex(3)
    dialog.replay.setText(str(path))
    assert dialog.arguments() == ['replay', str(path), '--frozen']
    dialog.close()
