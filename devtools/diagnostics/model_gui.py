"""Launch with python -m devtools.diagnostics.model_gui [report.json]."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import os
import tempfile
import time
import shutil

from PySide6.QtCore import (QProcess, QProcessEnvironment, QSortFilterProxyModel,
                            Qt, QThread, QTimer, QUrl, Signal)
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox,
    QDialog, QDialogButtonBox, QDockWidget, QTabBar, QFileDialog, QFormLayout, QFrame, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
    QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter, QStackedWidget, QTableView, QVBoxLayout, QWidget)

from .lab_notes import note
from .lab_studies import STUDIES, validate
from .lab_samples import examples
from .ram_storage import inventory
from .lab_study_forms import AnalysisInput, StudyForm, StreamForm
from .lab_widgets import Records, Trace, display, label
from .lab_panels import Benchmarks, Chat, CheckpointPrompt
from PySide6.QtWidgets import QTabWidget

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = Path(__file__).with_name('artifacts')
TITLES = {'lab_stream': 'Long-context activation capture', 'training': 'Training overview', 'snapshot': 'Checkpoint analysis', 'timeline': 'Checkpoint timeline'}
STYLE = '''
QWidget {color:#192f49;font-size:14px;selection-background-color:#c5eee8;selection-color:#123849}
QLabel, QCheckBox {background:transparent}
QScrollArea, QScrollArea > QWidget > QWidget {border:0;background:#f2f5fa}
QScrollBar:vertical {width:13px;background:#eef3f8}
QScrollBar:horizontal {height:13px;background:#eef3f8}
QScrollBar::handle {background:#a5b7c8;border:3px solid #eef3f8;border-radius:6px;min-height:26px;min-width:26px}
QScrollBar::handle:hover {background:#607b92}
QScrollBar::add-line, QScrollBar::sub-line {height:0;width:0}
QCheckBox {spacing:8px}
QPushButton:focus, QComboBox:focus, QSpinBox:focus, QPlainTextEdit:focus {border:1px solid #137cba}
QPushButton:checked {background:#dff4f1;color:#065e59;border-color:#77b9b0}
QLabel#notice {color:#245276;background:#e5effb;border-radius:8px;padding:12px}
QLabel#hint {color:#405a72;font-size:12px}
QFrame#card {background:white;border:1px solid #dce4ed;border-radius:10px}
QFrame#card QLabel#eyebrow {color:#455d75;font-size:12px}
#rail QLabel#mark {color:#0d293f;background:#7be2cf;border-radius:9px;font-weight:800;font-size:16px}
QPushButton#launch {text-align:left;font-weight:600;color:#0a615d;background:#edf9f7;border-color:#bfe1df;padding:10px 14px}
QPushButton#launch:hover {background:#d4f2eb;border-color:#098378}
QTabBar::tab {padding:10px 12px;border-bottom:3px solid #dce6ed;color:#516a7b;font-weight:600}
QTabBar::tab:selected {border-bottom-color:#008579;color:#00766a}
QDockWidget {background:#f2f5fa} QDockWidget::title {padding:9px;background:#e1ebf1}
#chatModes, #chatModes::pane, #chatModes QTabBar::tab {background:#f2f5fa}
#chatModes QTabBar::tab:selected {background:white}
#chatModes QLabel, #chatModes QCheckBox {background:transparent;color:#193247}
#chatModes QLabel#hint {color:#50687b;font-size:12px}
#chatModes QPushButton {padding:4px 9px}
#chatModes QPlainTextEdit:focus {border:1px solid #008579}
#chatModes QPlainTextEdit, #chatModes QLineEdit, #chatModes QSpinBox, #chatModes QDoubleSpinBox {
    background-color:white;color:#112838;selection-background-color:#00675f;selection-color:white;
    placeholder-text-color:#526779;
}
QPlainTextEdit {background:white;border:1px solid #d2dfe6;border-radius:8px;padding:9px;color:#163349}
QMainWindow,QDialog,QWidget#canvas {background:#f2f5fa}
QFrame#panel {background:white;border:1px solid #dfe7ed;border-radius:12px}
QFrame#rail {background:#10253c;border:none}
#rail QLabel {color:#adbfcd} #rail QLabel#brand {color:white;font-size:22px;font-weight:700}
QLabel#eyebrow {color:#426178;font-size:12px;font-weight:700}
QLabel#title {font-size:23px;font-weight:700} QLabel#number {font-size:22px;font-weight:700}
QLabel#muted {color:#475f77} QLabel#section {font-size:15px;font-weight:700}
QPushButton,QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox {background:white;border:1px solid #c8d4e0;border-radius:7px;padding:6px 10px;min-height:20px;placeholder-text-color:#566b81}
QComboBox {padding-right:22px}
QComboBox::drop-down {border:none;width:28px}
QComboBox::down-arrow {image:url("@assets/chevron-down.svg");width:12px;height:9px}
QSpinBox,QDoubleSpinBox {padding-right:26px}
QSpinBox::up-button,QDoubleSpinBox::up-button,QSpinBox::down-button,QDoubleSpinBox::down-button {width:24px;border:none}
QSpinBox::up-arrow,QDoubleSpinBox::up-arrow {image:url("@assets/chevron-up.svg");width:10px;height:8px}
QSpinBox::down-arrow,QDoubleSpinBox::down-arrow {image:url("@assets/chevron-down.svg");width:10px;height:8px}
QTableView#matrix::item {padding:0px}
QTableView#matrix QHeaderView::section {padding:2px;font-size:12px}
QTableView#matrix {selection-background-color:transparent}
QLabel#scale {color:#163649;font-size:12px;font-weight:600}
QFrame#ramp {border-radius:3px;background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #f5fcff,stop:1 #055e6b)}
QLineEdit:disabled,QComboBox:disabled {color:#516478;background:#e9eff5}
QPushButton:hover,QComboBox:hover,QLineEdit:focus {border-color:#098e83}
QPushButton#primary {color:white;background:#047d73;border:1px solid #047d73;font-weight:600}
QPushButton#primary:hover {background:#00675f} QPushButton:disabled {color:#91a6b3;background:#e4ebf0}
QPushButton#flag {background:#fff1d6;color:#89510b;border-color:#f5dca6}
#rail QPushButton {color:#eaf7fa;background:#213f54;border:1px solid #38576a}
#rail QPushButton:hover {background:#34586d}
#rail QLabel#eyebrow {color:#9fbad1}
#rail QLineEdit {color:white;placeholder-text-color:#b9cada;background:#1b3852;border-color:#3d5a74}
#rail QLineEdit:focus {border-color:#75ded1}
#rail QScrollBar {background:#10253c;width:9px}
#rail QScrollBar::handle {background:#466883;border:2px solid #10253c}
QListWidget#library {background:transparent;border:none;color:#dceaf5;outline:0;font-size:13px}
QListWidget#library::item {padding:11px 7px;border-radius:6px;margin-bottom:3px}
QListWidget#library::item:selected {background:#1a505b;color:#d5fff5;border-left:3px solid #62dfc9}
QListWidget#library::item:hover:!selected {background:#1e394f}
QTableView {background:white;alternate-background-color:#f6f9fb;gridline-color:#edf1f5;border:none;selection-background-color:#d9f4ef;selection-color:#13433e}
QHeaderView::section {background:#eef3f6;color:#466176;border:none;padding:7px;font-weight:600}
QSplitter::handle {background:#dce5ee;height:7px;border-radius:3px;margin:2px 0px}
QSplitter::handle:hover {background:#76bcb9}
QTableView::item {padding:4px 7px}
QTableView::item:hover {background:#e3f0fa;color:#152e49}
QHeaderView::section:hover {background:#d9e7f2}
QComboBox QAbstractItemView,QListWidget {background:white;color:#173449;selection-background-color:#d8f1ed;selection-color:#163349}
QMenu {background:white;color:#192f49;border:1px solid #c8d4e0;padding:4px;selection-background-color:#d8f1ed;selection-color:#123849}
QMenu::item {padding:6px 24px}
QMenu::item:selected {background:#d8f1ed;color:#123849}
QMenu::item:disabled {color:#64748b}
QMenu::separator {height:1px;background:#c8d4e0;margin:4px 8px}
QToolTip {background:#173449;color:white;padding:5px}
'''.replace('@assets', Path(__file__).resolve().parent.as_posix())

RAM_HELP = ('Private read-only files in /dev/shm/mini-llm-<uid>-request-*/<checkpoint> '
            '(Linux tmpfs: host RAM, not GPU RAM; may swap).\n'
            'One selected snapshot is reused, not accumulated per prompt or report. '
            'Refresh/model switch temporarily keeps old + new copies; failure keeps the old copy.\n'
            'Size is copied weights/config/tokenizer payload, not process memory. '
            'Consumers may load additional model weights and scratch buffers. '
            'A comparison baseline is a separate copy until analysis finishes.\n'
            'Cancel removes the pending copy; Close checkpoint removes the selected copy. '
            'Normal Lab exit removes both. A crash may leave files until cleanup or reboot.')


def text(value, name=''):
    w = QLabel(value)
    w.setTextFormat(Qt.PlainText)
    w.setObjectName(name)
    return w


def button(title, slot, name=''):
    w = QPushButton(title)
    w.setObjectName(name)
    w.clicked.connect(slot)
    return w


def panel(name='panel'):
    frame = QFrame()
    frame.setObjectName(name)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 13, 16, 13)
    layout.setSpacing(9)
    return frame, layout


class NewAnalysis(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('New analysis · Model Lab')
        self.setStyleSheet(STYLE)
        self.setMinimumWidth(610)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(14)
        layout.addWidget(text('New analysis', 'title'))
        self.mode = QComboBox()
        self.mode.addItems(['Training log', 'Checkpoint', 'Report timeline', 'Replay frozen report',
                            'Research study', 'Long-context capture'])
        self.mode.setAccessibleName('Analysis type')
        layout.addWidget(self.mode)
        stack = QStackedWidget()
        self.mode.currentIndexChanged.connect(stack.setCurrentIndex)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(stack)
        scroll.setMinimumHeight(310)
        self.mode.currentIndexChanged.connect(lambda: scroll.verticalScrollBar().setValue(0))
        layout.addWidget(scroll)
        self.resize(690, min(790, self.screen().availableGeometry().height()-70))

        def page(hint):
            widget = QWidget()
            stack.addWidget(widget)
            form = QFormLayout(widget)
            form.setSpacing(12)
            form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
            form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            notice = text(hint, 'notice')
            notice.setWordWrap(True)
            form.addRow(notice)
            return form

        def field(form, name, pattern, placeholder=''):
            line = QLineEdit()
            line.setPlaceholderText(placeholder)
            line.setAccessibleName(name)
            def choose():
                if pattern:
                    path = QFileDialog.getOpenFileName(self, name, str(ROOT), pattern)[0]
                else:
                    path = QFileDialog.getExistingDirectory(self, name, str(ROOT))
                if path:
                    line.setText(path)
            row = QHBoxLayout()
            row.addWidget(line)
            row.addWidget(button('Browse', choose))
            line.setProperty('form_row', form.rowCount())
            form.addRow(name, row)
            return line

        form = page('Read a point-in-time CSV and its available sidecars. Safe during training. The trainer is never started or stopped.')
        self.csv = field(form, 'Training CSV', 'CSV (*.csv)')
        from .model_d_history import HISTORY
        if HISTORY.is_file():
            self.csv.setText(str(HISTORY))
        self.window = QSpinBox()
        self.window.setRange(2, 100000)
        self.window.setValue(50)
        self.window.setSuffix(' updates')
        form.addRow('Window', self.window)
        form = page('The Lab uses a read-only RAM snapshot. Choose weights only or analyze a text sample on CPU. Gradients need extra RAM.')
        form.addRow(text('1    Model and input', 'section'))
        self.root = field(form, 'Checkpoint', None)
        self.base = field(form, 'Baseline', None, 'Optional comparison checkpoint')
        self.sample = AnalysisInput(form, field, optional=True)
        self.probe = self.sample.file
        form.addRow(text('2    Measurements', 'section'))
        self.switches = {}
        for key, title in [('details', 'Heads, FFNs and convolution'), ('gradients', 'CE backward pass'), ('spectra', 'Matrix spectra · CPU intensive')]:
            self.switches[key] = QCheckBox(title)
            form.addRow(self.switches[key])
        self.lens = QLineEdit()
        self.lens.setPlaceholderText('Optional: 0,3 · one sequence, up to 8 next-token positions')
        form.addRow('Lens positions', self.lens)
        for key, title in [('semantic', 'Arithmetic equivalence · 32 synthetic expressions'),
                           ('manifest', 'Save replay recipe · verify RAM snapshot and input hashes')]:
            self.switches[key] = QCheckBox(title)
            form.addRow(self.switches[key])
        form.addRow(text('3    Optional interventions', 'section'))
        self.donor = field(form, 'Donor IDs', 'Aligned IDs (*.npy)', 'Automatic for benchmark examples')
        self.patch_spec = QLineEdit()
        self.patch_spec.setPlaceholderText('Branch @ position, e.g. 0.ffn@3')
        form.addRow('Patch', self.patch_spec)
        self.circuit = QLineEdit()
        self.circuit.setPlaceholderText('Optional retained branches, e.g. 0.conv+0.ffn')
        form.addRow('Circuit test', self.circuit)
        self.mute = QLineEdit()
        self.mute.setPlaceholderText('0.attention, 0.ffn, 0.attention+0.ffn')
        form.addRow('Ablations', self.mute)
        if getattr(parent, 'ram_path', None):
            self.root.setText(parent.ram_source)
        form = page('Add snapshot report.json files from one lineage. Drag into increasing step order. The tool checks compatibility without loading weights.')
        self.files = QListWidget()
        self.files.setDragDropMode(QAbstractItemView.InternalMove)
        form.addRow(self.files)
        def add():
            paths, _ = QFileDialog.getOpenFileNames(self, 'Snapshot reports', str(LIBRARY), 'Reports (*.json)')
            self.files.addItems(paths)
        form.addRow(button('Add reports', add), button('Remove selected', lambda: self.files.takeItem(self.files.currentRow())))
        form = page('Replay a trusted report using the current RAM snapshot or load its source into RAM. The recorded weights and inputs must match.')
        self.replay = field(form, 'Saved report', 'Reports (*.json)')
        self.study = StudyForm(page('CPU · uses a read-only RAM snapshot and saves a replay recipe. Refresh the checkpoint to use a newer training step.'), field)
        self.stream = StreamForm(page('Save private final-normalized state chunks in the report library. One continuous sequence. RAM is monitored, not hard-capped.'), field)
        if getattr(parent, 'ram_path', None):
            self.study.root.setText(parent.ram_source)
            self.stream.root.setText(parent.ram_source)
        self.error = text('')
        self.error.setWordWrap(True)
        self.error.setStyleSheet('color:#ae441b')
        layout.addWidget(self.error)
        controls = QDialogButtonBox(QDialogButtonBox.Cancel)
        controls.rejected.connect(self.reject)
        controls.addButton(button('Run analysis', self.submit, 'primary'), QDialogButtonBox.AcceptRole)
        layout.addWidget(controls)

    def arguments(self):
        if self.mode.currentIndex() == 0:
            if not Path(self.csv.text()).is_file():
                raise ValueError('Choose a training CSV.')
            return ['log', self.csv.text(), '--window', str(self.window.value())]
        if self.mode.currentIndex() == 2:
            if self.files.count() < 2:
                raise ValueError('Select at least two snapshot reports.')
            return ['timeline', *(self.files.item(i).text() for i in range(self.files.count()))]
        if self.mode.currentIndex() == 3:
            if not Path(self.replay.text()).is_file():
                raise ValueError('Choose a saved report.')
            return ['replay', self.replay.text(), '--frozen']
        if self.mode.currentIndex() == 4:
            return self.study.arguments()
        if self.mode.currentIndex() == 5:
            return self.stream.arguments()
        if not self.root.text():
            raise ValueError('Choose a checkpoint.')
        args = ['snapshot', self.root.text(), '--frozen']
        if self.base.text():
            args.extend(['--baseline', self.base.text()])
        sample = self.sample.arguments()
        args.extend(sample)
        for name, toggle in self.switches.items():
            if toggle.isChecked():
                args.append('--'+name)
        if self.lens.text().strip():
            positions = [v.strip() for v in self.lens.text().split(',')]
            if len(positions) > 8 or not all(v.isdecimal() for v in positions):
                raise ValueError('Enter up to eight comma-separated zero-based positions.')
            args.extend(['--lens', *positions])
        if self.donor.text() or self.patch_spec.text():
            branch, _, pos = self.patch_spec.text().strip().partition('@')
            if not branch or not pos.isdecimal():
                raise ValueError('Enter branch@position.')
            if self.donor.text():
                args.extend(['--patch-source', self.donor.text()])
            elif '--example' not in sample:
                raise ValueError('Choose aligned donor IDs for custom inputs or select a benchmark example.')
            args.extend(['--patch-point', branch, '--patch-position', pos])
        if self.circuit.text().strip():
            args.extend(['--circuit', self.circuit.text().strip()])
        for key in self.mute.text().split(','):
            if key.strip():
                args.extend(['--ablate', key.strip()])
        if not sample and set(args).intersection({'--ablate', '--details', '--gradients', '--lens', '--patch-source', '--circuit'}):
            raise ValueError('Choose an analysis sample (probe): a benchmark example, text document or token ID file.')
        return args

    def submit(self):
        try:
            self.args = self.arguments()
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        self.accept()


def prepare(path, live=None):
    if live:
        from .model_health import training
        from .model_d_history import refresh
        refresh(live[0])
        data = training(*live)
        data.update(schema=1, created_utc=datetime.now(timezone.utc).isoformat())
    else:
        data = json.loads(path.read_text(encoding='utf-8'))
    if isinstance(data, dict) and data.get('kind') == 'lab_stream' and data.get('version') == 1:
        tokens, width = data['shape']
        cards = [('Tokens', tokens), ('Channels', width), ('Chunks', data['chunks']), ('RMS', data['stats']['rms'])]
        sections = {}
        metrics = []
        if data.get('trajectory'):
            sections['trajectory'] = data['trajectory']
            metrics = [('trajectory', k) for k in ('rms', 'std', 'mean', 'min', 'max')]
        for key, values in [('sample', data.get('sample')), ('statistics', data['stats']), ('capture', data)]:
            if values:
                sections[key] = [dict(metric=label(k), value=v) for k, v in values.items()
                                 if k not in ('stats', 'trajectory', 'sample')]
        return data, cards, sections, metrics
    if not isinstance(data, dict) or data.get('kind') == 'lab_stream' or data.get('schema') != 1 or data.get('kind') not in TITLES:
        raise ValueError('Expected a schema 1 Model Lab report.')
    kind = data['kind']
    if kind == 'training':
        last, window = data['latest'], data['windows'][-1]
        cards = [('Update', last['step']), ('Window CE', window['ce']), ('Median gradient', window['grad_median']),
                 ('Targets / sec', round(window['tokens_per_second']))]
        order = ['history', 'windows', 'validation', 'sources', 'memory_samples']
        charts = ['history', 'validation']
    elif kind == 'timeline':
        seq = data['snapshots']
        cards = [('Snapshots', len(seq)), ('First step', seq[0]['step']), ('Last step', seq[-1]['step']),
                 ('Changes', len(data['changes']))]
        order, charts = ['snapshots', 'changes'], ['snapshots']
    else:
        vocab = data.get('vocabulary', {})
        cards = [('Step', data.get('step')), ('Parameters', data['elements']), ('Common energy', vocab.get('common_energy')),
                 ('Sample CE (nats)', data.get('prediction', {}).get('ce'))]
        order = ['branches', 'lens', 'heads', 'feed_forward', 'ablations', 'gradients', 'tensors']
        charts = ['branches', 'features', 'convolution_outputs', 'heads', 'feed_forward', 'tensors']
    study = data.get('study')
    if study:
        order = [key for key in data if key.startswith(study+'_') and isinstance(data[key], list)] + order
        charts = []
        options = data.get('study_options', {})
        cards = [('Step', data.get('step')), ('Model', data.get('architecture', {}).get('family')),
                 ('Layers', data.get('architecture', {}).get('layers')), ('Layer tested', options.get('layer', 'All'))]
    sections = {}
    for key in dict.fromkeys(order + list(data)):
        value = data.get(key)
        if isinstance(value, dict):
            sections[key] = [{'metric': label(k), 'value': v} for k, v in value.items()]
        elif isinstance(value, list) and value and key != 'flags':
            if not all(isinstance(row, dict) for row in value):
                raise ValueError(f'Invalid rows in {key}')
            sections[key] = value
    sections['metadata'] = [{'metric': label(k), 'value': v} for k,v in data.items() if not isinstance(v, (list, dict))]
    study_metrics = []
    def series(group, fields):
        if group in sections:
            study_metrics.extend((group, key) for key in fields if any(
                type(r.get(key)) in (int, float) for r in sections[group]))

    if study == 'convolution':
        series('convolution_frequency_response', ['rms_gain'])
        series('convolution_receptive_field', ['logit_l2', 'delta_nll'])
        cards[-2:] = [('Token position', options.get('position')), ('Layer / group', f"{options.get('layer')} / {options.get('group')}")]
    elif study == 'geometry':
        pairs = sections.get('geometry_cross_layer', [])
        layers = sorted({r[k] for r in pairs for k in ('layer_a', 'layer_b')})
        if layers:
            values = {(r['layer_a'], r['layer_b']): r['cka'] for r in pairs}
            matrix = [dict(component=f'Layer {i}', **{f'layer_{j}': values.get((min(i,j), max(i,j)))
                                                      for j in layers}) for i in layers]
            sections = {'geometry_cka_heatmap': matrix, **sections}
            cards[-1] = ('Matched samples', pairs[0]['samples'])
    elif study == 'causal':
        for row in sections.get('causal_summaries', []):
            name = f"{row['arm']}_{row['contrast']}"
            sections.setdefault(name, []).append(row)
            if len(sections[name]) == 1:
                study_metrics.append((name, 'mean'))
        if 'causal_summaries' in sections:
            cards[-2] = ('Paired rows', sections['causal_summaries'][0]['n'])
    elif study == 'meaning':
        for row in sections.get('meaning_scores', []):
            name = 'contrast_' + row['task']
            source = f"Block {row['layer']}" if row['source'] == 'block' else row['source'].upper()
            sections.setdefault(name, []).append(dict(row, component=source))
        for task in ('quantity', 'binding', 'logic'):
            series('contrast_'+task, ['mean_margin', 'accuracy'])
        if 'meaning_jepa' in sections:
            cards[-1] = ('JEPA head', sections['meaning_jepa'][0]['status'])
    elif study == 'mechanisms':
        for row in sections.get('mechanisms_attribution', []):
            sections.setdefault(row['family']+'_branches', []).append(row)
        for family in ('discovery', 'validation'):
            series(family+'_branches', ['exact_delta_ce', 'discovery_estimate', 'absolute_error'])
        series('mechanisms_interventions', ['delta_ce', 'top1_changed'])
    if study == 'sensitivity':
        for key, x in [('sensitivity_jacobian', 'iteration'), ('sensitivity_propagation', 'token')]:
            for row in sections.get(key, []):
                group = key + (f"_direction_{row['direction']}" if 'direction' in row else '_estimate')
                if group not in sections:
                    sections[group] = []
                sections[group].append(dict(row, step=row[x], component=f'{x} {row[x]}'))
        for group in sections:
            if group.endswith('_estimate') or '_direction_' in group:
                series(group, [k for k in sections[group][0] if k not in ('step','iteration','token','direction','component')])
    heat = {}
    for row in sections.get('lens', []):
        component = row['component']
        heat.setdefault(component, {'component': component})[f"token_{row['position']}"] = row['residual_rms']
        group = 'lens_position_' + str(row['position'])
        if group not in sections:
            sections[group] = []
            charts.append(group)
        sections[group].append(row)
    if heat:
        sections = {'residual_rms_heatmap': list(heat.values()), **sections}
    metrics = study_metrics
    for group in charts:
        if group not in sections:
            continue
        names = dict.fromkeys(k for row in sections[group] for k,v in row.items()
                              if type(v) in (int, float) and k not in ('step', 'elements', 'position', 'input_id', 'target_id', 'top_id'))
        metrics.extend((group, k) for k in names)
    return data, cards, sections, metrics


class Reader(QThread):
    ready = Signal(object)
    failed = Signal(str)

    def __init__(self, path, parent, live=None, *, replay=False):
        super().__init__(parent)
        self.path = path
        self.live = live
        self.replay = replay

    def run(self):
        try:
            if self.replay:
                from .model_health import replay_sources
                self.ready.emit(replay_sources(self.path))
            else:
                self.ready.emit(prepare(self.path, self.live))
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            self.failed.emit(str(exc))


class VisualReport(QThread):
    ready = Signal(str)
    failed = Signal(str)

    def __init__(self, report, parent):
        super().__init__(parent)
        self.report = report

    def run(self):
        try:
            from .lab_visual import render
            html = render(self.report)
            LIBRARY.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=LIBRARY, prefix='visual-',
                                             suffix='.html', delete=False) as output:
                output.write(html)
            self.ready.emit(output.name)
        except Exception as exc:
            self.failed.emit(str(exc))


class Lab(QMainWindow):
    def __init__(self, initial=None):
        super().__init__()
        self.setWindowTitle('Model Lab  /  MyLocal LLM')
        area = self.screen().availableGeometry()
        self.resize(min(1440, max(1000, int(area.width()*.91))), min(960, max(690, int(area.height()*.91))))
        self.setMinimumSize(840, 620)
        self.setStyleSheet(STYLE)
        self.reader = self.process = self.path = None
        self.sections = {}
        canvas = QWidget()
        canvas.setObjectName('canvas')
        self.setCentralWidget(canvas)
        body = QHBoxLayout(canvas)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        rail, side = panel('rail')
        self.rail = rail
        rail.setFixedWidth(244)
        body.addWidget(rail)
        identity = QHBoxLayout()
        mark = text('ML', 'mark')
        mark.setAlignment(Qt.AlignCenter)
        mark.setFixedSize(40, 40)
        identity.addWidget(mark)
        identity.addSpacing(4)
        identity.addWidget(text('Model Lab', 'brand'), 1)
        side.addLayout(identity)
        side.addSpacing(14)
        side.addWidget(text('CHECKPOINT  /  RAM', 'eyebrow'))
        self.open_button = button('Open report…', self.browse)
        self.ram_path = self.ram_dir = self.ram_worker = None
        self.ram_info = text('No checkpoint loaded')
        self.ram_info.setWordWrap(True)
        self.ram_info.setToolTip(RAM_HELP)
        self.ram_add = button('Open checkpoint…', self.choose_ram)
        self.ram_refresh = button('Refresh checkpoint', self.refresh_ram)
        self.ram_release = button('Close checkpoint', self.release_ram)
        self.ram_refresh.hide()
        self.ram_release.hide()
        for item in (self.ram_add, self.ram_info, self.ram_refresh, self.ram_release):
            side.addWidget(item)
        self.ram_timer = QTimer(self)
        self.ram_timer.timeout.connect(self.describe_ram)
        self.ram_timer.start(10000)
        side.addSpacing(16)
        side.addWidget(text('REPORT LIBRARY', 'eyebrow'))
        side.addWidget(self.open_button)
        self.library_search = QLineEdit()
        self.library_search.setPlaceholderText('Find a report…')
        self.library_search.setAccessibleName('Search saved reports')
        self.library_search.setClearButtonEnabled(True)
        self.library_search.textChanged.connect(self.filter_library)
        side.addWidget(self.library_search)
        self.library = QListWidget()
        self.library.setObjectName('library')
        self.library.setTextElideMode(Qt.ElideMiddle)
        self.library.itemClicked.connect(lambda item: self.load(Path(item.data(Qt.UserRole))))
        self.library.itemActivated.connect(lambda item: self.load(Path(item.data(Qt.UserRole))) if self.library.isEnabled() else None)
        self.library.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        side.addWidget(self.library, 1)
        self.visual = button('Visual report', self.open_visual, 'launch')
        self.visual.setToolTip('Create an offline HTML copy with charts and measurement notes in the Lab library')
        self.visual.setEnabled(False)
        side.addWidget(self.visual)
        self.folder = button('Show report folder', self.open_folder)
        self.folder.setEnabled(False)
        side.addWidget(self.folder)
        side.addWidget(text('Ctrl+O  Open    ·    Ctrl+B  Sidebar', 'hint'))
        self.saved = {}
        self.live_source = None
        self.timer = QTimer(self)
        self.timer.setInterval(30000)
        self.timer.timeout.connect(self.refresh)
        outer = QVBoxLayout()
        outer.setContentsMargins(18, 10, 18, 10)
        outer.setSpacing(10)
        body.addLayout(outer, 1)
        nav = QHBoxLayout()
        self.rail_toggle = button('☰', self.toggle_rail)
        self.rail_toggle.setToolTip('Show or hide report library  ·  Ctrl+B')
        self.rail_toggle.setAccessibleName('Toggle sidebar')
        nav.addWidget(self.rail_toggle)
        self.tabs = QTabBar()
        self.tabs.setDrawBase(False)
        for name in ('Training', 'Checkpoints', 'Benchmarks'):
            self.tabs.addTab(name)
        nav.addWidget(self.tabs)
        nav.addStretch()
        self.study_button = button('Research…', lambda: self.new(mode=4))
        self.capture_button = button('Capture…', lambda: self.new(mode=5))
        self.study_button.setToolTip('Start a research study  ·  Ctrl+R')
        self.capture_button.setToolTip('Stream long-context activations')
        nav.addWidget(self.study_button)
        nav.addWidget(self.capture_button)
        from .lab_agent import LabAgent
        self.chat = Chat(LabAgent(self))
        self.dock = QDockWidget('Model chat', self)
        self.prompt_panel = CheckpointPrompt()
        self.prompt_panel.prepare_checkpoint = self.prepare_checkpoint
        modes = QTabWidget()
        modes.setObjectName('chatModes')
        modes.addTab(self.prompt_panel, 'Checkpoint')
        modes.addTab(self.chat, 'Local server')
        modes.setCurrentWidget(self.chat)
        self.dock.setWidget(modes)
        self.dock.setMinimumWidth(330)
        self.dock.visibilityChanged.connect(self.chat_visibility)
        self.addDockWidget(Qt.RightDockWidgetArea, self.dock)
        self.dock.hide()
        nav.addWidget(button('Chat', self.dock.toggleViewAction().trigger))
        outer.addLayout(nav)
        self.workspace = QStackedWidget()
        outer.addWidget(self.workspace, 1)
        analysis = QWidget()
        self.workspace.addWidget(analysis)
        self.bench = Benchmarks()
        self.bench.prepare_checkpoint = self.prepare_checkpoint
        self.baseline_dir = None
        self.workspace.addWidget(self.bench)
        main = QVBoxLayout(analysis)
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(9)
        line = QHBoxLayout()
        heading = QVBoxLayout()
        self.title = text('Welcome to Model Lab', 'title')
        self.subtitle = text('Open a saved report or run a new analysis.', 'muted')
        heading.addWidget(self.title)
        self.subtitle.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        heading.addWidget(self.subtitle)
        line.addLayout(heading, 1)
        self.flags = button('', self.show_flags, 'flag')
        self.flags.hide()
        line.addWidget(self.flags)
        self.follow = QCheckBox('Follow · 30 s')
        self.follow.setToolTip('Refresh from the source CSV in memory. Does not rewrite the saved report.')
        self.follow.toggled.connect(self.toggle_follow)
        self.follow.hide()
        line.addWidget(self.follow)
        self.run_button = button('+  Training log', self.new, 'primary')
        line.addWidget(self.run_button)
        main.addLayout(line)
        self.pages = QStackedWidget()
        main.addWidget(self.pages, 1)
        empty, intro = panel()
        intro.addWidget(text('Start an investigation', 'title'))
        intro.addWidget(text('Choose a workflow or open a saved report from the library.', 'muted'))
        intro.addSpacing(8)
        for mode, title, hint in [(0, 'Training log', 'Review loss, throughput and validation over time.'),
                                  (1, 'Checkpoint', 'Inspect parameters, predictions and residuals.'),
                                  (4, 'Research study', 'Test mechanisms, geometry, semantics and sensitivity.'),
                                  (5, 'Long-context capture', 'Store final activations in chunks with explicit budgets.'),
                                  (2, 'Timeline', 'Compare reports from one checkpoint lineage.'),
                                  (3, 'Replay', 'Verify inputs and repeat a saved experiment.')]:
            row = QHBoxLayout()
            launch = button(title, lambda checked=False, m=mode: self.new(mode=m), 'launch')
            launch.setMinimumWidth(200)
            row.addWidget(launch)
            row.addSpacing(9)
            description = text(hint, 'muted')
            description.setWordWrap(True)
            row.addWidget(description, 1)
            intro.addLayout(row)
        intro.addStretch()
        self.pages.addWidget(empty)
        page = QWidget()
        self.pages.addWidget(page)
        content = QVBoxLayout(page)
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(9)
        cards = QHBoxLayout()
        self.cards = []
        for _ in range(4):
            card, layout = panel('card')
            layout.setContentsMargins(13, 9, 13, 9)
            layout.setSpacing(3)
            title, value = text('', 'eyebrow'), text('', 'number')
            for widget in (title, value):
                widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
                layout.addWidget(widget)
            cards.addWidget(card, 1)
            self.cards.append((title, value))
        content.addLayout(cards)
        splitter = QSplitter(Qt.Vertical)
        splitter.setChildrenCollapsible(False)
        content.addWidget(splitter, 1)
        self.plot, layout = panel()
        layout.setContentsMargins(14, 9, 14, 7)
        layout.setSpacing(5)
        controls = QHBoxLayout()
        controls.addWidget(text('Metric', 'section'))
        self.metric_picker, self.range = QComboBox(), QComboBox()
        self.metric_picker.setMinimumContentsLength(10)
        self.metric_picker.setAccessibleName('Chart metric')
        self.range.setAccessibleName('Chart range')
        self.metric_picker.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.range.addItems(['All samples', 'Last 500', 'Last 100'])
        for combo in (self.metric_picker, self.range):
            combo.currentIndexChanged.connect(self.draw)
            controls.addWidget(combo, int(combo is self.metric_picker))
        controls.addWidget(button('Reset', lambda: self.trace.reset_zoom()))
        self.focus_chart = button('Expand', self.expand_chart)
        self.focus_chart.setCheckable(True)
        controls.addWidget(self.focus_chart)
        layout.addLayout(controls)
        self.trace = Trace()
        self.trace.rowPicked.connect(self.pick_row)
        layout.addWidget(self.trace, 1)
        self.chart_note = text('', 'hint')
        self.chart_note.setWordWrap(True)
        layout.addWidget(self.chart_note)
        splitter.addWidget(self.plot)
        table_panel, layout = panel()
        self.table_panel = table_panel
        layout.setContentsMargins(14, 9, 14, 8)
        layout.setSpacing(6)
        tools = QHBoxLayout()
        tools.addWidget(text('Data', 'section'))
        self.section = QComboBox()
        self.section.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.section.setMinimumContentsLength(10)
        self.section.setAccessibleName('Report section')
        self.section.currentIndexChanged.connect(self.populate)
        self.search = QLineEdit()
        self.search.setPlaceholderText('Filter rows  ·  Ctrl+F')
        self.search.setClearButtonEnabled(True)
        self.search.setAccessibleName('Filter all columns')
        self.count = text('', 'muted')
        tools.addWidget(self.section, 3)
        tools.addWidget(self.count)
        tools.addWidget(self.search, 2)
        layout.addLayout(tools)
        self.table_note = text('', 'hint')
        self.table_note.setWordWrap(True)
        layout.addWidget(self.table_note)
        self.map_tools = QWidget()
        legend = QHBoxLayout(self.map_tools)
        legend.setContentsMargins(0, 0, 0, 0)
        self.scale_low = text('', 'scale')
        legend.addWidget(self.scale_low)
        ramp = QFrame()
        ramp.setObjectName('ramp')
        ramp.setFixedSize(98, 12)
        legend.addWidget(ramp)
        self.scale_high = text('', 'scale')
        legend.addWidget(self.scale_high)
        legend.addWidget(text('   —  Unavailable', 'hint'))
        legend.addStretch()
        self.map_values = QCheckBox('Values')
        self.map_values.setToolTip('Show full numbers instead of compact heatmap cells')
        self.map_values.toggled.connect(self.populate)
        legend.addWidget(self.map_values)
        self.map_tools.hide()
        layout.addWidget(self.map_tools)
        self.table = QTableView()
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table.setWordWrap(False)
        self.table.setAccessibleName('Report values')
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.proxy = QSortFilterProxyModel(self)
        self.proxy.setSortRole(Qt.UserRole)
        self.proxy.setFilterKeyColumn(-1)
        self.proxy.setFilterCaseSensitivity(Qt.CaseInsensitive)
        self.table.setModel(self.proxy)
        self.search.textChanged.connect(self.filter_rows)
        layout.addWidget(self.table)
        splitter.addWidget(table_panel)
        splitter.setSizes([355, 290])
        bottom = QHBoxLayout()
        self.status = text('Ready', 'muted')
        self.cancel = button('Cancel analysis', self.stop)
        self.cancel.hide()
        bottom.addWidget(self.status, 1)
        bottom.addWidget(self.cancel)
        main.addLayout(bottom)
        self.tabs.currentChanged.connect(self.switch)
        QShortcut(QKeySequence('Ctrl+B'), self, activated=self.toggle_rail)
        QShortcut(QKeySequence('Ctrl+R'), self, activated=lambda: self.new(mode=4))
        QShortcut(QKeySequence.Find, self, activated=self.focus_search)
        for i in range(3):
            QShortcut(QKeySequence(f'Alt+{i+1}'), self, activated=lambda t=i: self.tabs.setCurrentIndex(t) if self.tabs.isEnabled() else None)
        QShortcut(QKeySequence.Open, self, activated=self.browse)
        QShortcut(QKeySequence.New, self, activated=self.new)
        reports = sorted([*LIBRARY.glob('*/report.json'), *LIBRARY.glob('*_stream/manifest.json')], key=lambda f: f.stat().st_mtime, reverse=True)
        for path in reports:
            self.add_item(path)
        if initial or reports:
            self.load(Path(initial) if initial else reports[0])

    def toggle_rail(self):
        self.rail.setVisible(self.rail.isHidden())

    def chat_visibility(self, visible):
        if visible:
            self.restore_rail = not self.rail.isHidden() and self.width() < 1410
            if self.restore_rail:
                self.rail.hide()
            if not self.dock.isFloating() and not getattr(self, 'chat_sized', False):
                self.resizeDocks([self.dock], [min(520, max(350, self.width()//3))], Qt.Horizontal)
                self.chat_sized = True
        elif getattr(self, 'restore_rail', False):
            self.rail.show()

    def filter_library(self, query):
        for i in range(self.library.count()):
            item = self.library.item(i)
            item.setHidden(query.casefold() not in item.text().casefold())

    def focus_search(self):
        if self.pages.currentIndex() == 1 and self.workspace.currentIndex() == 0:
            self.expand_chart(False)
            if self.map_tools.isVisible():
                self.map_values.setChecked(True)
            self.search.setFocus()
            self.search.selectAll()
        else:
            self.rail.show()
            self.library_search.setFocus()

    def expand_chart(self, expanded):
        self.focus_chart.setChecked(expanded)
        self.focus_chart.setText('Show data' if expanded else 'Expand')
        self.table_panel.setVisible(not expanded)

    def pick_row(self, row):
        group, _ = self.metric_picker.currentData()
        self.expand_chart(False)
        self.section.setCurrentIndex(self.section.findData(group))
        index = self.proxy.mapFromSource(self.proxy.sourceModel().index(row, 0))
        if not index.isValid():
            self.search.clear()
            index = self.proxy.mapFromSource(self.proxy.sourceModel().index(row, 0))
        if index.isValid():
            self.table.selectRow(index.row())
            self.table.scrollTo(index, QAbstractItemView.PositionAtCenter)

    def switch(self, tab):
        self.follow.setChecked(False)
        self.workspace.setCurrentIndex(int(tab == 2))
        self.visual.setEnabled(False)
        if tab == 2:
            return
        self.run_button.setText('+  Training log' if tab == 0 else '+  Checkpoint analysis')
        if tab in self.saved:
            self.load(self.saved[tab])
        else:
            self.pages.setCurrentIndex(0)
            self.title.setText('Training overview' if tab == 0 else 'Checkpoint analysis')
            self.subtitle.setText('Choose a training CSV.' if tab == 0 else 'Inspect a decoder or compare saved snapshots.')
            self.library.clearSelection()
            self.folder.setEnabled(False)
            self.flags.hide()
            self.follow.hide()
            self.status.setText('Ready')

    def toggle_follow(self, active):
        if active and self.live_source:
            self.timer.start()
            self.refresh()
        else:
            self.timer.stop()

    def refresh(self):
        if self.live_source and self.run_button.isEnabled() and self.tabs.currentIndex() == 0:
            self.load(self.path, self.live_source)

    def add_item(self, path):
        item = QListWidgetItem(path.parent.name if path.name in ('report.json', 'manifest.json') else path.stem)
        item.setData(Qt.UserRole, str(path))
        item.setToolTip(str(path))
        self.library.addItem(item)
        item.setHidden(self.library_search.text().casefold() not in item.text().casefold())
        return item

    def busy(self, message=None):
        for widget in (self.run_button, self.library, self.open_button, self.tabs, self.follow, self.study_button, self.capture_button):
            widget.setEnabled(not message)
        self.status.setText(message or 'Ready')

    def browse(self):
        if self.open_button.isEnabled():
            path, _ = QFileDialog.getOpenFileName(self, 'Open report', str(LIBRARY), 'Model Lab (*.json)')
            if path:
                self.load(Path(path))

    def open_visual(self):
        self.visual.setEnabled(False)
        self.busy('Rendering visual report…')
        self.reader = VisualReport(self.report, self)
        self.reader.ready.connect(self.visual_ready)
        self.reader.failed.connect(self.failure)
        self.reader.finished.connect(self.reader.deleteLater)
        self.reader.finished.connect(self.enable_visual)
        self.reader.start()

    def enable_visual(self):
        self.visual.setEnabled(True)

    def visual_ready(self, path):
        self.busy()
        opened = QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        self.status.setText(('Visual report: ' if opened else 'Open manually: ') + path)
        self.status.setToolTip(path)

    def open_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path.parent)))

    def load(self, path, live=None, *, completed=None):
        if not live:
            self.follow.setChecked(False)
        self.busy('Reading report…')
        self.reader = Reader(path.resolve(), self, live)
        self.reader.ready.connect(self.show_report)
        if completed is None:
            self.reader.failed.connect(self.failure)
        else:
            self.reader.ready.connect(lambda prepared: completed(path.resolve(), prepared, None))
            def failed(reason):
                self.busy()
                completed(None, None, reason)
            self.reader.failed.connect(failed)
        self.reader.finished.connect(self.reader.deleteLater)
        self.reader.start()

    def show_report(self, result):
        self.path = self.sender().path
        data, cards, self.sections, metrics = result
        self.report = data
        self.visual.setEnabled(True)
        tab = 0 if data['kind'] == 'training' else 1
        if not self.ram_path and data['kind'] == 'snapshot' and data.get('checkpoint'):
            self.prompt_panel.select(data['checkpoint'], data.get('step'))
        self.saved[tab] = self.path
        self.tabs.blockSignals(True)
        self.tabs.setCurrentIndex(tab)
        self.tabs.blockSignals(False)
        self.workspace.setCurrentIndex(0)
        self.run_button.setText('+  Training log' if tab == 0 else '+  Checkpoint analysis')
        self.live_source = (Path(data['path']), data['window']) if tab == 0 and data.get('path') else None
        self.follow.setVisible(bool(self.live_source))
        keep = self.sender().live
        if keep:
            choices = (self.metric_picker.currentText(), self.range.currentIndex(), self.section.currentText(), self.search.text())
        matches = (self.library.item(i) for i in range(self.library.count()))
        item = next((it for it in matches if it.data(Qt.UserRole) == str(self.path)), None)
        item = item or self.add_item(self.path)
        if item.isHidden():
            self.library_search.clear()
        self.library.setCurrentItem(item)
        self.folder.setEnabled(True)
        self.title.setText(label(data['study']) if data.get('study') else TITLES[data['kind']])
        self.title.setToolTip(STUDIES[data['study']][2] if data.get('study') in STUDIES else '')
        stamp = data.get('created_utc', '')[:16].replace('T', ' ')
        self.subtitle.setText(item.text() + (f'   /   {stamp} UTC' if stamp else ''))
        self.subtitle.setToolTip(str(self.path))
        if data['kind'] == 'lab_stream' and data.get('sample'):
            source = data['sample']
            reason = source.get('fallback_reason')
            self.subtitle.setText(f"{label(source['kind'])} · Hidden states, not retrieval accuracy" +
                                  (' · Fallback: see Sample' if reason else ''))
            self.subtitle.setToolTip(reason or str(self.path))
        self.messages = data.get('flags', [])
        self.flags.setVisible(bool(self.messages))
        self.flags.setText(f'{len(self.messages)} alert' + ('s' if len(self.messages) != 1 else ''))
        for (title, value), (name, v) in zip(self.cards, cards):
            title.setText(name.upper())
            value.setText(display(v))
            value.setStyleSheet('font-size: 17px' if len(value.text()) >= 10 else '')
            value.setToolTip(f'{name}: {v}' if v is not None else 'Not measured')
            title.setToolTip(name)
        self.pages.setCurrentIndex(1)
        self.expand_chart(False)
        self.plot.setVisible(bool(metrics))
        self.metric_picker.clear()
        self.range.setCurrentIndex(0)
        for group, key in metrics:
            self.metric_picker.addItem(f'{label(group)}   /   {label(key)}', (group, key))
        self.section.clear()
        for key in self.sections:
            self.section.addItem(label(key), key)
        if keep:
            self.metric_picker.setCurrentText(choices[0])
            self.range.setCurrentIndex(choices[1])
            self.section.setCurrentText(choices[2])
            self.search.setText(choices[3])
        hint = self.status.text()
        self.busy()
        self.status.setText(hint)

    def draw(self):
        metric = self.metric_picker.currentData()
        if metric:
            group, key = metric
            explanation = note(group, key) or note(group)
            self.chart_note.setText(explanation)
            self.chart_note.setVisible(bool(explanation))
            self.metric_picker.setToolTip(explanation or self.metric_picker.currentText())
            self.trace.set_series(self.sections[group], key, [0, 500, 100][self.range.currentIndex()])

    def populate(self):
        name = self.section.currentData()
        if not name:
            return
        self.search.clear()
        old = self.proxy.sourceModel()
        self.table.sortByColumn(-1, Qt.AscendingOrder)
        heat = name in ('geometry_cka_heatmap', 'residual_rms_heatmap', 'convolution_token_lag_heatmap', 'convolution_group_lag_heatmap')
        compact = heat and not self.map_values.isChecked()
        self.table_note.setText(note(name))
        self.table_note.setVisible(bool(self.table_note.text()))
        model = Records(self.sections[name], self.proxy, heatmap=heat, compact=compact, section=name)
        self.table.setSortingEnabled(not compact)
        self.proxy.setSourceModel(model)
        if old is not None:
            old.deleteLater()
        self.map_tools.setVisible(heat)
        self.search.setVisible(not compact)
        if heat:
            axis = {'geometry_cka_heatmap':'layer', 'residual_rms_heatmap':'token'}.get(name, 'lag')
            self.scale_low.setText(f'{model.units} by {axis}    0')
            self.scale_high.setText(f'{model.scale:.4g}')
        self.table.setObjectName('matrix' if compact else 'values')
        self.table.style().unpolish(self.table)
        self.table.style().polish(self.table)
        self.table.setSelectionMode(QAbstractItemView.NoSelection if compact else QAbstractItemView.ExtendedSelection)
        self.table.verticalHeader().setVisible(compact)
        self.table.verticalHeader().setDefaultSectionSize(25 if compact else 30)
        self.table.setShowGrid(compact)
        self.table.setColumnHidden(0, False)
        header = self.table.horizontalHeader()
        header.setStretchLastSection(not compact)
        header.setResizeContentsPrecision(50)
        header.setMinimumSectionSize(23)
        if compact:
            width = max(25, min(45, (self.table.width()-140)//max(1, model.columnCount()-1)))
            for col in range(1, model.columnCount()):
                self.table.setColumnWidth(col, width)
            # Hide after header sizing; Fusion otherwise reserves a phantom section.
            self.table.setColumnHidden(0, True)
        else:
            self.table.resizeColumnsToContents()
            for col in range(self.proxy.columnCount()):
                self.table.setColumnWidth(col, min(410, self.table.columnWidth(col)))
        if compact:
            self.status.setText('Hover a cell for the exact value   ·   Select Values to sort and filter')
        elif self.plot.isHidden():
            self.status.setText('Read-only data   ·   Sort by column   ·   Ctrl+F to filter')
        else:
            self.status.setText('Wheel to zoom   ·   Click a point for its row   ·   Double-click to reset')
        self.section.setToolTip(self.section.currentText())
        self.filter_rows('')

    def filter_rows(self, query):
        self.proxy.setFilterFixedString(query)
        n = self.proxy.rowCount()
        self.count.setText(f'{n:,} / {len(self.proxy.sourceModel().rows):,}' if query else f"{n:,} row{'s' if n != 1 else ''}")

    def show_flags(self):
        QMessageBox.information(self, 'Review alerts', '\n\n'.join(self.messages[:30]))

    def failure(self, reason):
        self.follow.setChecked(False)
        self.busy()
        self.status.setText('Analysis or report could not be opened')
        box = QMessageBox(QMessageBox.Warning, 'Model Lab', 'Check the inputs and try again.', parent=self)
        box.setDetailedText(reason)
        box.setInformativeText(reason.strip().splitlines()[-1][:220] if reason.strip() else 'No details available')
        box.exec()

    def prepare_checkpoint(self, source, ready, expected=None, *, failed=None):
        if not self.ram_worker and self.ram_path and Path(source).resolve() in (self.ram_path, Path(self.ram_source)):
            if expected is not None and expected != self.ram_state['step']:
                message = 'Report step differs from loaded checkpoint'
                self.prompt_panel.status.setText(message)
                if failed:
                    failed(message)
                return
            ready(self.ram_path)
        else:
            self.capture_ram(source, ready, expected, failed=failed)

    def choose_ram(self, source=None):
        source = source or QFileDialog.getExistingDirectory(self, 'Native checkpoint folder', str(ROOT))
        if not source:
            return
        self.capture_ram(source)

    def refresh_ram(self):
        self.capture_ram(self.ram_source)

    def capture_ram(self, source, ready=None, expected=None, *, baseline=False, failed=None):
        if self.ram_worker:
            message = 'RAM snapshot load already in progress; retry when idle.'
            if failed:
                failed(message)
            else:
                self.prompt_panel.status.setText(message)
            return
        try:
            pending_source = str(Path(source).resolve())
            self.pending_dir = tempfile.TemporaryDirectory(dir='/dev/shm', prefix=f'mini-llm-{os.getuid()}-request-')
        except (AttributeError, OSError, MemoryError) as exc:
            message = str(exc) or type(exc).__name__
            if failed:
                failed(message)
            else:
                QMessageBox.warning(self, 'RAM snapshot unavailable', message)
            return
        self.pending_source = pending_source
        self.pending_ready, self.pending_step, self.pending_base = ready, expected, baseline
        self.pending_failed = failed
        self.ram_add.setEnabled(False)
        self.ram_refresh.setEnabled(False)
        self.ram_release.setText('Cancel request')
        self.ram_release.show()
        self.ram_info.setText('Loading private read-only RAM snapshot…')
        self.ram_info.setToolTip(f'Source: {self.pending_source}\nPending files: {self.pending_dir.name}\n\n{RAM_HELP}')
        self.busy('Copying the published checkpoint to RAM…')
        proc = self.ram_worker = QProcess(self)
        proc.setWorkingDirectory(str(ROOT))
        env = QProcessEnvironment.systemEnvironment()
        env.insert('MINI_LLM_BACKEND', 'numpy')
        env.insert('OPENBLAS_NUM_THREADS', '1')
        proc.setProcessEnvironment(env)
        proc.finished.connect(self.ram_finished)
        proc.errorOccurred.connect(self.ram_error)
        proc.start(sys.executable, ['-B', '-m', 'devtools.diagnostics.lab_ram', self.pending_source,
                                    self.pending_dir.name])

    def ram_error(self, error):
        if error == QProcess.FailedToStart:
            self.ram_finished(1)

    def ram_finished(self, code, *_):
        proc = self.sender()
        proc.deleteLater()
        if proc is not self.ram_worker:
            return
        self.ram_worker = None
        ready, self.pending_ready = self.pending_ready, None
        failed, self.pending_failed = self.pending_failed, None
        folder, self.pending_dir = self.pending_dir, None
        error = ''
        try:
            if code:
                raise ValueError(bytes(proc.readAllStandardError()).decode(errors='replace').strip() or proc.errorString())
            if self.process or self.bench.process or not self.prompt_panel.send_btn.isEnabled() or QApplication.activeModalWidget():
                raise ValueError('Lab is busy. Previous snapshot retained; request again when idle.')
            path = Path(folder.name) / Path(self.pending_source).name
            state = json.loads((path / 'training_state.json').read_text())
            meta = json.loads((path / 'ram_snapshot.json').read_text())
            if self.pending_step is not None and state['step'] != self.pending_step:
                raise ValueError('Report step differs from published checkpoint')
            if self.pending_base:
                if self.baseline_dir:
                    self.baseline_dir.cleanup()
                self.baseline_dir = folder
            else:
                self.prompt_panel.select(str(path), state['step'])
                self.prompt_panel.status.setText('Checkpoint ready')
                if self.ram_dir:
                    self.ram_dir.cleanup()
                self.ram_dir = folder
                self.ram_source = self.pending_source
                self.ram_path, self.ram_state, self.ram_meta = path, state, meta
                self.bench.ram_path = Path(self.ram_source)
        except (ValueError, KeyError, OSError, MemoryError, TypeError) as exc:
            error = (str(exc) or type(exc).__name__).splitlines()[-1]
            folder.cleanup()
        self.describe_ram()
        self.busy()
        if error:
            self.prompt_panel.status.setText('RAM capture failed · previous selection retained')
            if failed:
                failed(error)
            else:
                QMessageBox.warning(self, 'Checkpoint unavailable', error)
        elif ready:
            ready(path)

    def describe_ram(self):
        if self.ram_worker:
            return
        self.ram_add.setEnabled(True)
        self.ram_refresh.setEnabled(True)
        self.ram_refresh.setVisible(bool(self.ram_path))
        self.ram_release.setText('Close checkpoint')
        self.ram_release.setVisible(bool(self.ram_path))
        if not self.ram_path:
            self.ram_info.setText('No checkpoint loaded')
            self.ram_info.setToolTip(RAM_HELP)
            return
        available = next((int(s.split()[1]) * 1024 for s in Path('/proc/meminfo').read_text().splitlines()
                          if s.startswith('MemAvailable:')), 0)
        age = max(0, int(time.time() - self.ram_meta['created']))
        self.ram_info.setText(f"Private read-only · {self.ram_path.name} · step {self.ram_state['step']}\n"
                              f"{self.ram_state.get('supervised_tokens_total', '—')} targets · {age}s old\n"
                              f"{self.ram_meta['bytes']/2**30:.2f} GiB · {available/2**30:.1f} GiB RAM free\n"
                              f"{shutil.disk_usage('/dev/shm').free/2**30:.1f} GiB tmpfs free")
        self.ram_info.setToolTip(f'Source: {self.ram_source}\nPrivate RAM files: {self.ram_path}\n'
                                f"Copied payload: {self.ram_meta['bytes']:,} bytes "
                                f"({self.ram_meta['bytes']/2**30:.2f} GiB)\n\n{RAM_HELP}")

    def release_ram(self, *, notify=True):
        failed = None
        if self.ram_worker:
            self.pending_ready = None
            failed, self.pending_failed = self.pending_failed, None
            proc, self.ram_worker = self.ram_worker, None
            proc.kill()
            proc.waitForFinished(3000)
            folder, self.pending_dir = self.pending_dir, None
            folder.cleanup()
            self.prompt_panel.status.setText('RAM capture cancelled')
            self.busy()
        elif self.ram_path:
            if self.process or self.bench.process:
                QMessageBox.information(self, 'RAM snapshot', 'Finish analysis and benchmarking before release.')
                return
            if self.prompt_panel.path == str(self.ram_path):
                self.prompt_panel.select(None, None)
            self.ram_dir.cleanup()
            self.bench.ram_path = self.ram_path = self.ram_dir = None
        self.describe_ram()
        if failed and notify:
            failed('RAM capture cancelled')

    def new(self, checked=False, *, mode=None, study=None):
        if not self.run_button.isEnabled():
            return
        if mode is None and self.tabs.currentIndex() == 2:
            if not self.bench.process:
                self.bench.plan()
            return
        dialog = NewAnalysis(self)
        dialog.mode.setCurrentIndex(mode if mode is not None else self.tabs.currentIndex())
        if study is not None:
            dialog.study.kind.setCurrentIndex(dialog.study.kind.findData(study))
        if dialog.exec():
            self.run_analysis(dialog.args)
        dialog.deleteLater()

    def run_analysis(self, args):
        if args[0] == 'replay':
            self.busy('Reading replay inputs…')
            self.reader = Reader(Path(args[1]), self, replay=True)
            self.reader.ready.connect(self.replay_ready)
            self.reader.failed.connect(self.failure)
            self.reader.finished.connect(self.reader.deleteLater)
            self.reader.start()
        elif args[0] in ('snapshot', 'stream'):
            baseline = args[args.index('--baseline')+1] if '--baseline' in args else None
            self.run_from_ram(args, args[1], baseline)
        else:
            self.start_analysis(args)

    def replay_ready(self, sources):
        self.busy()
        self.run_from_ram(['replay', str(self.sender().path), '--frozen'], *sources)

    def run_from_ram(self, args, source, baseline):
        def analyze(path):
            def launch(base=None):
                resolved = list(args)
                if args[0] == 'replay':
                    resolved.extend(['--ram-checkpoint', str(path)])
                    if base:
                        resolved.extend(['--ram-baseline', str(base)])
                else:
                    resolved[1] = str(path)
                    if base:
                        resolved[resolved.index('--baseline')+1] = str(base)
                self.start_analysis(resolved)

            if not baseline:
                launch()
            elif Path(baseline).resolve() in (path, Path(self.ram_source)):
                launch(path)
            else:
                self.capture_ram(baseline, launch, baseline=True)

        self.prepare_checkpoint(source, analyze)

    def _study_snapshot(self):
        if (self.process or self.ram_worker or self.bench.process or not self.run_button.isEnabled()
                or not self.prompt_panel.send_btn.isEnabled()):
            raise ValueError('Wait for the current task to finish before reviewing a study.')
        path = self.ram_path
        if not path:
            raise ValueError('Load a RAM snapshot before reviewing a study.')
        meta = json.loads((path / 'ram_snapshot.json').read_text())
        state = json.loads((path / 'training_state.json').read_text())
        if meta != self.ram_meta or state != self.ram_state or meta['source'] != self.ram_source:
            raise ValueError('RAM snapshot changed. Reload and review again.')
        return path, meta, state, inventory(path)

    def review_study(self, plan):
        """Review one agent proposal; return True only when a launch was requested."""
        try:
            if (type(plan) is not dict or set(plan) != {'study', 'options', 'sample', 'hypothesis', 'controls'}
                    or type(plan['options']) is not dict or type(plan['study']) is not str
                    or any(type(plan[k]) is not str or not plan[k].strip() for k in ('hypothesis', 'controls'))):
                raise ValueError('Invalid study plan.')
            name, options, sample = plan['study'], plan['options'].copy(), plan['sample']
            validate(name, options, None)
            if name == 'meaning':
                if sample is not None:
                    raise ValueError('Meaning uses built-in cases only.')
            elif type(sample) is not str or sample not in examples():
                raise ValueError('Choose a benchmark example ID.')
            snapshot = self._study_snapshot()
            path, meta, state, _ = snapshot
            args = ['snapshot', str(path), '--frozen', '--manifest', '--study', name]
            if sample is not None:
                args.extend(['--example', sample])
            for key in STUDIES[name][1]:
                args.extend(['--'+key.replace('_', '-'), str(options[key])])

            from PySide6.QtWidgets import QPlainTextEdit
            dialog = QDialog(self)
            dialog.setWindowTitle('Review CPU study')
            form = QFormLayout(dialog)
            details = QPlainTextEdit()
            details.setReadOnly(True)
            details.setPlainText(json.dumps(dict(plan=plan, ram=str(path), source=meta['source'],
                                                 step=state['step'], snapshot_bytes=meta['bytes'],
                                                 captured=meta['created'], arguments=args), indent=2))
            form.addRow(details)
            available = next(int(s.split()[1]) // 1024 for s in Path('/proc/meminfo').read_text().splitlines()
                             if s.startswith('MemAvailable:'))
            form.addRow(QLabel(f'CPU only · {available:,} MiB available · snapshot already resident.\n'
                                'Child RAM limit includes virtual mappings. Exceeding either limit aborts the run.'))
            seconds, mib = QSpinBox(), QSpinBox()
            seconds.setRange(1, 86400)
            seconds.setValue(600)
            mib.setRange(1, min(available, 2147483647))
            mib.setValue(min(available // 2, max(2048, 1024 + 3 * meta['bytes'] // 2**20)))
            form.addRow('Wall time (seconds)', seconds)
            form.addRow('Child address space (MiB)', mib)
            buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
            approve = buttons.addButton('Approve and run', QDialogButtonBox.AcceptRole)
            approve.setAutoDefault(False)
            buttons.button(QDialogButtonBox.Cancel).setDefault(True)
            buttons.rejected.connect(dialog.reject)
            approve.clicked.connect(dialog.accept)
            form.addRow(buttons)
            dialog.resize(640, 600)
            accepted = dialog.exec() == QDialog.Accepted
            limits = seconds.value(), mib.value()
            dialog.deleteLater()
            if not accepted:
                return False
            if self._study_snapshot() != snapshot:
                raise ValueError('RAM snapshot changed. Review again.')
        except (ValueError, OSError, KeyError) as exc:
            QMessageBox.warning(self, 'Study unavailable', str(exc))
            return False
        self.follow.setChecked(False)
        self.start_analysis(args, limits=limits)
        return True

    def start_analysis(self, args, *, limits=None, completed=None):
        self.analysis_completed = completed
        self.destination = LIBRARY / datetime.now().strftime('%Y%m%d_%H%M%S_%f_'+args[0])
        proc = self.process = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        for key, value in [('MINI_LLM_BACKEND', 'numpy'), ('OPENBLAS_NUM_THREADS', '2'), ('OMP_NUM_THREADS', '1')]:
            env.insert(key, value)
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(str(ROOT))
        self.streaming = args[0] == 'stream'
        if self.streaming:
            LIBRARY.mkdir(parents=True, exist_ok=True)
            proc.readyReadStandardOutput.connect(self.stream_progress)
        else:
            proc.setProcessChannelMode(QProcess.MergedChannels)
        proc.finished.connect(self.done)
        proc.errorOccurred.connect(self.process_error)
        self.cancelled = False
        self.cancel.show()
        if self.streaming:
            self.busy('Preparing long-context capture…')
            proc.start(sys.executable, ['-B', '-m', 'devtools.diagnostics.lab_stream', *args[1:],
                                        '--output', str(self.destination)])
            return
        self.busy('Running CPU analysis…  You can still explore the current report.')
        command = ['devtools.diagnostics.model_health']
        if limits is not None:
            command = ['devtools.diagnostics.lab_agent_run', *map(str, limits)]
            self.status.setText(f'CPU study · {limits[0]} s · {limits[1]} MiB address-space limit')
        proc.start(sys.executable, ['-B', '-m', *command, '--output', str(self.destination), *args])

    def stream_progress(self):
        proc = self.sender()
        while proc.canReadLine():
            event = json.loads(bytes(proc.readLine()))
            if 'done' in event:
                self.status.setText(f"Stored {event['done']:,} / {event['total']:,} tokens · {event['chunks']} chunks")

    def stop(self):
        if self.process:
            self.cancelled = True
            if self.streaming:
                self.process.terminate()
            else:
                self.process.kill()

    def process_error(self, error):
        if error == QProcess.FailedToStart:
            self.done(1)

    def done(self, code, *_):
        proc, self.process = self.process, None
        completed, self.analysis_completed = getattr(self, 'analysis_completed', None), None
        if self.baseline_dir:
            self.baseline_dir.cleanup()
            self.baseline_dir = None
        self.cancel.hide()
        proc.deleteLater()
        if self.cancelled:
            self.busy()
            self.status.setText('Analysis cancelled')
            if completed:
                completed(None, None, 'Analysis cancelled')
        elif code:
            output = proc.readAllStandardError() if self.streaming else proc.readAllStandardOutput()
            reason = bytes(output).decode(errors='replace')[-4000:] or proc.errorString()
            if 'devtools.diagnostics.lab_agent_run' in proc.arguments():
                reason = 'CPU study failed (check time and memory limits).\n' + reason
            if completed:
                self.busy()
                self.status.setText('CPU analysis failed · see chat for details')
                completed(None, None, reason)
            else:
                self.failure(reason)
        else:
            self.load(self.destination / ('manifest.json' if self.streaming else 'report.json'), completed=completed)

    def closeEvent(self, event):
        if self.bench.process:
            if QMessageBox.question(self, 'Close Model Lab', 'Cancel the benchmark task and exit?') != QMessageBox.Yes:
                event.ignore()
                return
            worker = self.bench.process
            self.bench.stop()
            worker.waitForFinished(3000)
        if self.process:
            if QMessageBox.question(self, 'Close Model Lab', 'Cancel the current analysis and exit?') != QMessageBox.Yes:
                event.ignore()
                return
            self.stop()
            if not self.process.waitForFinished(3000):
                event.ignore()
                return
        self.prompt_panel.stop()
        if self.ram_worker:
            # A load callback can advance the private chat; never restart it during exit.
            self.release_ram(notify=False)
        if self.ram_path:
            self.release_ram()
        if self.baseline_dir:
            self.baseline_dir.cleanup()
            self.baseline_dir = None
        self.chat.stop()
        if self.chat.query_worker is not None:
            self.chat.query_worker.wait()
        for thread in self.findChildren(VisualReport):
            thread.wait()
        for thread in self.findChildren(Reader):
            thread.wait()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    lab = Lab(sys.argv[1] if len(sys.argv) > 1 else None)
    lab.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
