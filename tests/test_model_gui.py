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


def test_stream_visual_report(app, tmp_path, monkeypatch):
    monkeypatch.setattr(gui, 'LIBRARY', tmp_path/'reports')
    opened = []
    monkeypatch.setattr(gui.QDesktopServices, 'openUrl', lambda url: opened.append(url.toLocalFile()) or True)
    path = tmp_path/'manifest.json'
    rows = [dict(token=i, stop=i+4, rms=1., mean=0., std=1., min=-1., max=1.) for i in (0, 4)]
    path.write_text(json.dumps(dict(kind='lab_stream', version=1, shape=[8, 2], chunks=2,
                                    stats=dict(rms=1.), trajectory=rows,
                                    sample=dict(kind='synthetic', fallback_reason='No compatible payload'))))
    w = gui.Lab(path)
    w.show()
    wait_for(app, lambda: w.path == path)
    assert w.trace.xs == [0, 4] and 'Fallback' in w.subtitle.text()
    assert 'sample' in w.sections and 'bin' in w.chart_note.text() and 'probabilities' in w.table_note.text()
    assert w.proxy.headerData(2, gui.Qt.Horizontal, gui.Qt.ToolTipRole) == w.chart_note.text()
    w.visual.click()
    wait_for(app, lambda: opened and w.visual.isEnabled())
    output = gui.Path(opened[0])
    assert output.parent == gui.LIBRARY and '<svg' in output.read_text()
    w.close()


def test_agent_review(app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QPlainTextEdit
    monkeypatch.setattr(gui, 'LIBRARY', tmp_path/'reports')
    w = gui.Lab()
    warnings, runs = [], []
    monkeypatch.setattr(gui.QMessageBox, 'warning', lambda *args: warnings.append(args[-1]))
    monkeypatch.setattr(w, 'start_analysis', lambda args, *, limits: runs.append((args, limits)))
    plan = dict(study='mechanisms', options=dict(layer=0, seed=7, top_k=2),
                hypothesis='<b>test</b>', controls='matched', sample='math_general_medium')
    assert not w.review_study(plan) and 'Load' in warnings[-1]
    root = tmp_path/'ram'
    (root/'model_params').mkdir(parents=True)
    for file in ('model_params/a.npy', 'config.json', 'tokenizer.json'):
        (root/file).write_bytes(b'{}')
    w.ram_path, w.ram_source = root, 'synthetic'
    w.ram_meta = dict(bytes=6, created=123, source=w.ram_source)
    w.ram_state = dict(step=9)
    (root/'ram_snapshot.json').write_text(json.dumps(w.ram_meta))
    (root/'training_state.json').write_text(json.dumps(w.ram_state))
    for patch in [dict(path='/tmp'), dict(sample='/tmp'), dict(options=dict(plan['options'], seed=True)),
                  dict(study='meaning', options={}), dict(controls=[]), dict(study='unknown')]:
        assert not w.review_study(dict(plan, **patch))

    def review(dialog):
        shown = json.loads(dialog.findChild(QPlainTextEdit).toPlainText())
        assert shown['plan'] == plan and shown['step'] == 9 and shown['ram'] == str(root)
        seconds, mib = dialog.findChildren(gui.QSpinBox)
        seconds.setValue(17)
        mib.setValue(128)
        if action == 'stale':
            (root/'model_params/a.npy').write_bytes(b'changed')
        return gui.QDialog.Rejected if action == 'cancel' else gui.QDialog.Accepted

    monkeypatch.setattr(gui.QDialog, 'exec', review)
    for action in ('cancel', 'stale'):
        assert not w.review_study(plan) and not runs
    assert 'changed' in warnings[-1]
    action = 'approve'
    assert w.review_study(plan)
    assert runs == [(['snapshot', str(root), '--frozen', '--manifest', '--study', 'mechanisms',
                      '--example', plan['sample'], '--layer', '0', '--seed', '7', '--top-k', '2'], (17, 128))]
    plan.update(study='meaning', options={}, sample=None)
    assert w.review_study(plan) and '--example' not in runs[-1][0]
    w.ram_path = None
    w.close()


def test_agent_cpu_limits():
    import signal
    import subprocess
    import sys
    code = '''
import os, sys, time, types
from devtools.diagnostics.lab_agent_run import main
def analyze(args):
    assert args == ['snapshot'] and os.environ['MINI_LLM_BACKEND'] == 'numpy'
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    try:
        bytearray(256 * 2**20)
    except MemoryError:
        print('capped', flush=True)
    time.sleep(5)
sys.modules['devtools.diagnostics.model_health'] = types.SimpleNamespace(main=analyze)
main(1, 128, ['snapshot'])
'''
    child = subprocess.run([sys.executable, '-c', code], capture_output=True, timeout=8)
    assert child.stdout == b'capped\n' and child.returncode == -signal.SIGALRM, child.stderr


def test_gui_arguments(app):
    dialog = gui.NewAnalysis()
    dialog.mode.setCurrentIndex(1)
    dialog.root.setText('snapshot')
    dialog.switches['gradients'].setChecked(True)
    assert '--example' in dialog.arguments()
    dialog.patch_spec.setText('0.conv@1')
    assert '--patch-point' in dialog.arguments() and '--patch-source' not in dialog.arguments()
    dialog.patch_spec.clear()
    dialog.sample.choice.setCurrentIndex(dialog.sample.choice.findData(None))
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


@pytest.mark.parametrize('lags', [15, 19])
def test_token_energy_axes_and_full_extent(app, tmp_path, monkeypatch, lags):
    monkeypatch.setattr(gui, 'LIBRARY', tmp_path/'reports')
    path = tmp_path/'energy.json'
    rows = [dict(component=f'token_{token}', **{
        f'lag_{lag}': float(100*token+lag) if token >= lag else None
        for lag in range(1, lags+1)}) for token in range(32)]
    path.write_text(json.dumps(dict(schema=1, kind='snapshot', elements=1, flags=[],
                                   study='convolution', convolution_token_lag_heatmap=rows)))
    w = gui.Lab(path)
    w.show()
    wait_for(app, lambda: w.path == path)
    w.section.setCurrentIndex(w.section.findData('convolution_token_lag_heatmap'))
    table = w.proxy.sourceModel()
    assert table.rowCount() == 32 and table.columnCount() == lags+1
    assert table.headerData(lags, gui.Qt.Horizontal) == f'Lag\n{lags}'
    assert f'Lag {lags}' in table.headerData(lags, gui.Qt.Horizontal, gui.Qt.ToolTipRole)
    assert table.headerData(31, gui.Qt.Vertical) == 'token 31'
    cell = table.index(31, lags)
    assert cell.data(gui.Qt.UserRole) == 3100.+lags
    tooltip = cell.data(gui.Qt.ToolTipRole)
    assert f'Source token {31-lags} → token 31' in tooltip
    assert f'Lag {lags}' in tooltip and str(3100.+lags) in tooltip
    assert table.index(0, 1).data() == '—'
    assert 'Unavailable' in table.index(0, 1).data(gui.Qt.ToolTipRole)
    assert not w.grab().isNull()
    w.map_values.click()
    assert w.proxy.sourceModel().index(31, lags).data(gui.Qt.UserRole) == 3100.+lags
    w.close()


def test_residual_map_uses_positions_not_ids(app, tmp_path):
    path = tmp_path/'lens.json'
    positions = (0, 7, 27)
    rows = [dict(component=component, position=position, input_id=90-position,
                 target_id=91-position, residual_rms=float(100*layer+position))
            for layer, component in enumerate(('0.attention', 'final_norm'))
            for position in positions]
    path.write_text(json.dumps(dict(schema=1, kind='snapshot', elements=1, flags=[], lens=rows)))
    _, _, sections, _ = gui.prepare(path)
    table = gui.Records(sections['residual_rms_heatmap'], heatmap=True, compact=True,
                        section='residual_rms_heatmap')
    assert table.keys == ['component', 'token_0', 'token_7', 'token_27']
    for column, position in enumerate(positions, 1):
        assert table.headerData(column, gui.Qt.Horizontal) == f'Token\n{position}'
        assert f'Token {position}' in table.headerData(column, gui.Qt.Horizontal, gui.Qt.ToolTipRole)
        for layer, component in enumerate(('0.attention', 'final_norm')):
            cell = table.index(layer, column)
            assert cell.data(gui.Qt.UserRole) == float(100*layer+position)
            assert component in cell.data(gui.Qt.ToolTipRole)
            assert f'Token {position}' in cell.data(gui.Qt.ToolTipRole)


def test_offline_token_energy_keeps_all_positions():
    from xml.etree import ElementTree
    import re
    from devtools.diagnostics.lab_visual import render

    rows = [dict(component=f'token_{token}', lag_1=None if token == 0 else float(token),
                 lag_19=None if token < 19 else float(100+token)) for token in range(32)]
    page = render(dict(kind='snapshot', convolution_token_lag_heatmap=rows))
    plots = [ElementTree.fromstring(svg) for svg in re.findall(r'<svg .*?</svg>', page, re.S)]
    assert len(plots) == 64
    for metric, group in [('lag 1', plots[:32]), ('lag 19', plots[32:])]:
        for token, svg in enumerate(group):
            assert f'· {metric} · component: token_{token}:' in svg.findtext('title')
            supported = token >= (1 if metric == 'lag 1' else 19)
            assert (svg.find('circle') is not None) == supported
            if supported:
                value = float(token if metric == 'lag 1' else 100+token)
                assert svg.findtext('title').endswith(f': {value:.6g}')
    assert 'first 32 of 32' in page and 'first 16 of 32' not in page
    categories = render(dict(kind='snapshot', tensors=[dict(name=f'weight_{i}', rms=1.) for i in range(32)]))
    assert len(re.findall(r'<svg ', categories)) == 16


def test_research_controls(app):
    dialog = gui.NewAnalysis()
    dialog.mode.setCurrentIndex(4)
    study = dialog.study
    study.root.setText('frozen')
    study.probe.setText('probe.npy')
    study.comparison.setText('independent.npy')
    study.baseline.setText('base')
    for i in range(study.kind.count()):
        study.kind.setCurrentIndex(i)
        name = study.kind.currentData()
        args = dialog.arguments()
        assert args[args.index('--study')+1] == name
        assert ('--comparison' in args) == (name in ('causal', 'mechanisms'))
        assert ('--tokens' in args) == (name != 'meaning')
        assert ('--baseline' in args) == (name == 'geometry')
    dialog.mode.setCurrentIndex(5)
    dialog.stream.root.setText('frozen')
    dialog.stream.tokens.setText('probe.npy')
    dialog.stream.device.setText('cuda:1')
    dialog.stream.params['gpu-mib'].setValue(1024)
    with pytest.raises(ValueError, match='approve'):
        dialog.arguments()
    dialog.close()


def test_gui_native_workers(app, tmp_path, monkeypatch):
    from dataclasses import asdict, replace
    import numpy as np
    from mini_llm.backend import BACKEND_NAME
    from mini_llm.checkpoint import save_checkpoint
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    from mini_llm.tokenizer.tokenizer import SimpleBPETokenizer
    from tests.test_model_d import _tiny
    if BACKEND_NAME != 'numpy':
        pytest.skip('CPU lab only')
    cfg = replace(_tiny(), dtype='float32')
    model = DecoderLanguageModel(cfg, rng_seed=3, dtype='float32')
    root = tmp_path/'frozen'
    save_checkpoint(root, {p.name: p.data for p in model.parameters()}, training_state={'step': 3})
    (root/'config.json').write_text(json.dumps(asdict(cfg)))
    SimpleBPETokenizer(vocab_size=512).save(str(root/'tokenizer.json'))
    tokens = tmp_path/'tokens.npy'
    np.save(tokens, np.arange(9)[None])
    monkeypatch.setattr(gui, 'LIBRARY', tmp_path/'library')
    errors = []
    w = gui.Lab()
    w.failure = errors.append
    dialog = gui.NewAnalysis()
    dialog.mode.setCurrentIndex(4)
    dialog.study.root.setText(str(root))
    dialog.study.probe.setText(str(tokens))
    w.run_analysis(dialog.arguments())
    wait_for(app, lambda: errors or w.path is not None)
    assert not errors
    w.section.setCurrentIndex(w.section.findData('convolution_token_lag_heatmap'))
    table = w.proxy.sourceModel()
    assert table.units == 'Energy' and table.scale > 0
    assert table.data(table.index(0, 1)) == '—'
    assert 'cyc/tok' in w.trace.names[0]
    dialog.mode.setCurrentIndex(5)
    dialog.stream.root.setText(str(root))
    dialog.stream.tokens.setText(str(tokens))
    dialog.stream.params['chunk-size'].setValue(4)
    w.run_analysis(dialog.arguments())
    wait_for(app, lambda: errors or w.path.name == 'manifest.json')
    assert not errors and len(list(w.path.parent.glob('*.npy'))) == 3
    assert w.sections['statistics'] and w.library.count() == 2
    dialog.close()
    w.close()


def test_chart_inspection_and_library(app, tmp_path, monkeypatch):
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtTest import QTest

    monkeypatch.setattr(gui, 'LIBRARY', tmp_path/'reports')
    path = tmp_path/'run.json'
    rows = [dict(step=i*3, train_loss=float(30-i)) for i in range(20)]
    rows[5]['train_loss'] = None
    path.write_text(json.dumps(dict(schema=1, kind='training', history=rows, latest=rows[-1],
                                    windows=[dict(ce=1, grad_median=2, tokens_per_second=3)])))
    w = gui.Lab(path)
    w.show()
    wait_for(app, lambda: w.path == path)
    w.library_search.setText('other')
    assert w.library.item(0).isHidden()
    w.library_search.clear()
    assert not w.library.item(0).isHidden()
    w.table.sortByColumn(0, gui.Qt.DescendingOrder)
    w.search.setText('unmatched')
    trace = w.trace
    assert trace.axis == 'Training step' and trace.indices[5] == 6
    QTest.mouseClick(trace, gui.Qt.LeftButton, pos=QPoint(trace.width()-22, 50))
    assert not w.search.text() and w.table.currentIndex().row() == 0
    QTest.keyClick(trace, gui.Qt.Key_Left)
    assert w.proxy.mapToSource(w.table.currentIndex()).row() == 18
    xy = QPointF(trace.rect().center())
    app.sendEvent(trace, QWheelEvent(xy, xy, QPoint(), QPoint(0, 120), gui.Qt.NoButton,
                                    gui.Qt.NoModifier, gui.Qt.NoScrollPhase, False))
    assert trace.stop-trace.first < len(trace.xs)
    QTest.keyClick(trace, gui.Qt.Key_Escape)
    assert (trace.first, trace.stop) == (0, len(trace.xs))
    w.focus_chart.click()
    assert w.table_panel.isHidden()
    w.focus_search()
    assert not w.table_panel.isHidden()
    w.close()


def test_study_chart_contrasts_and_map(app, tmp_path, monkeypatch):
    monkeypatch.setattr(gui, 'LIBRARY', tmp_path/'reports')
    path = tmp_path/'study.json'
    report = dict(schema=1, kind='snapshot', elements=20, study='causal', flags=[])
    rows = [dict(component='0.ffn', arm=arm, contrast='delta_ce', mean=0.1,
                 ci_low=-0.4, ci_high=0.5, n=4) for arm in ('donor', 'matched')]
    path.write_text(json.dumps(dict(report, causal_summaries=rows)))
    _, _, sections, metrics = gui.prepare(path)
    assert metrics == [('donor_delta_ce', 'mean'), ('matched_delta_ce', 'mean')]
    chart = gui.Trace()
    chart.set_series(sections['donor_delta_ce'], 'mean')
    assert chart.low < -.4 and chart.high > .5 and '95%' in chart.caption
    assert not chart.grab().isNull()
    pairs = [dict(layer_a=i, layer_b=j, cka=v, samples=16) for i, j, v in [(0,0,1), (0,1,.7), (1,1,1)]]
    path.write_text(json.dumps(dict(report, study='geometry', geometry_cross_layer=pairs)))
    w = gui.Lab(path)
    w.show()
    wait_for(app, lambda: w.path == path)
    assert w.section.currentData() == 'geometry_cka_heatmap'
    assert w.table.isColumnHidden(0) and w.table.verticalHeader().isVisible()
    cell = w.proxy.index(0, 1)
    rect = w.table.visualRect(cell)
    pixels = w.table.viewport().grab().toImage()
    assert pixels.pixelColor(rect.center()).name() == cell.data(gui.Qt.BackgroundRole).name()
    assert rect.left() == 0
    assert w.proxy.index(1, 1).data(gui.Qt.UserRole) == .7
    assert '0.7' in w.proxy.index(0, 2).data(gui.Qt.ToolTipRole)
    w.map_values.click()
    assert not w.table.isColumnHidden(0) and w.proxy.index(1, 1).data() == '0.7'
    w.close()


def test_benchmark_sample_input(app):
    from devtools.diagnostics.lab_samples import examples
    dialog = gui.NewAnalysis()
    dialog.mode.setCurrentIndex(1)
    dialog.root.setText('model_D')
    assert dialog.arguments()[-2:] == ['--example', 'science_stars_medium']
    bank = examples()
    assert len(bank) == 24
    for name, row in bank.items():
        picker = dialog.sample
        picker.choice.setCurrentIndex(picker.choice.findData(name))
        assert picker.preview.toPlainText() == row['prompt']
        assert dialog.arguments()[-2:] == ['--example', name]
    dialog.mode.setCurrentIndex(4)
    dialog.study.root.setText('model_D')
    assert '--example' in dialog.arguments()
    dialog.study.kind.setCurrentIndex(dialog.study.kind.findData('meaning'))
    assert '--example' not in dialog.arguments()
    dialog.close()


def test_default_studies_and_stream_sources(app):
    dialog = gui.NewAnalysis()
    study = dialog.study
    study.root.setText('snapshot')
    for name, key in [('convolution', 'code_python_medium'), ('geometry', 'story_fantasy_long'),
                      ('sensitivity', 'math_primes_short'), ('causal', 'story_mystery_medium'),
                      ('mechanisms', 'science_fluids_medium')]:
        study.kind.setCurrentIndex(study.kind.findData(name))
        args = study.arguments()
        assert args[args.index('--example')+1] == key and '--comparison' not in args
    study.sample.choice.setCurrentIndex(study.sample.choice.findData('math_general_medium'))
    study.kind.setCurrentIndex(0)
    assert 'math_general_medium' in study.arguments()
    study.probe.setText('input.txt')
    study.kind.setCurrentIndex(study.kind.findData('mechanisms'))
    with pytest.raises(ValueError, match='independent'):
        study.arguments()
    stream = dialog.stream
    stream.root.setText('snapshot')
    assert stream.sample.currentData() == 'auto'
    stream.sample.setCurrentIndex(stream.sample.findData('custom'))
    with pytest.raises(ValueError, match='token file'):
        stream.arguments()
    stream.tokens.setText('custom.npy')
    for key in ('auto', 'natural', 'retrieval', 'synthetic', 'custom'):
        stream.sample.setCurrentIndex(stream.sample.findData(key))
        args = stream.arguments()
        assert ('--tokens' in args) == (key == 'custom')
        assert ('--sample' in args) == (key != 'custom')
        assert ('custom.npy' if key == 'custom' else key) in args
    dialog.close()


@pytest.mark.parametrize('study', ['causal', 'mechanisms', None])
def test_automatic_example_replay(tmp_path, study):
    from devtools.diagnostics.model_health import main
    from devtools.diagnostics.lab_samples import example
    from tests.test_lab_studies import frozen_study
    root = frozen_study.__wrapped__(tmp_path)
    args = ['snapshot', str(root), '--frozen', '--manifest', '--example', 'science_fluids_medium']
    if study:
        args.extend(['--study', study])
    else:
        args.extend(['--patch-point', '0.conv', '--patch-position', '1'])
    main(['--output', str(tmp_path/'run'), *args])
    path = tmp_path/'run/report.json'
    report = json.loads(path.read_text())
    info = report['comparison_sample']
    assert info['domain'] != report['analysis_sample']['domain']
    assert info['sha256'] == example(info['id'])[1]['sha256']
    assert info['tokens'] == 33
    assert info['role'] == ('validation' if study == 'mechanisms' else 'patch donor')
    main(['--output', str(tmp_path/'repeat'), 'replay', str(path), '--frozen'])
    repeat = json.loads((tmp_path/'repeat/report.json').read_text())
    section = {'causal': 'causal_summaries', 'mechanisms': 'mechanisms_sae', None: 'patching'}[study]
    for key in ('manifest', 'comparison_sample', section):
        assert repeat[key] == report[key]
