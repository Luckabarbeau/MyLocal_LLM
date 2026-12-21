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
    QPushButton, QSpinBox, QSplitter, QStackedWidget, QTableView, QVBoxLayout, QWidget)

from .lab_widgets import Records, Trace, display, label
from .lab_panels import Benchmarks, Chat, CheckpointPrompt
from PySide6.QtWidgets import QTabWidget

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = Path(__file__).with_name('artifacts')
TITLES = {'training': 'Training overview', 'snapshot': 'Checkpoint analysis', 'timeline': 'Checkpoint timeline'}
STYLE = '''
QWidget {color:#193247;font-size:13px}
QTabBar::tab {padding:10px 15px;border-bottom:3px solid #dce6ed;color:#516a7b;font-weight:600}
QTabBar::tab:selected {border-bottom-color:#008579;color:#00766a}
QDockWidget {background:#f1f5f8} QDockWidget::title {padding:9px;background:#e1ebf1}
#chatModes, #chatModes::pane, #chatModes QTabBar::tab {background:#f1f5f8}
#chatModes QTabBar::tab:selected {background:white}
#chatModes QLabel, #chatModes QCheckBox {background:#f1f5f8;color:#193247}
#chatModes QPlainTextEdit, #chatModes QLineEdit, #chatModes QSpinBox, #chatModes QDoubleSpinBox {
    background-color:white;color:#112838;selection-background-color:#00675f;selection-color:white;
    placeholder-text-color:#526779;
}
QPlainTextEdit {background:white;border:1px solid #d2dfe6;border-radius:8px;padding:9px;color:#163349}
QMainWindow,QDialog,QWidget#canvas {background:#f1f5f8}
QFrame#panel {background:white;border:1px solid #dfe7ed;border-radius:12px}
QFrame#rail {background:#132a3d;border:none}
#rail QLabel {color:#adbfcd} #rail QLabel#brand {color:white;font-size:22px;font-weight:700}
QLabel#eyebrow {color:#598094;font-size:11px;font-weight:700}
QLabel#title {font-size:24px;font-weight:700} QLabel#number {font-size:21px;font-weight:700}
QLabel#muted {color:#61768a} QLabel#section {font-size:15px;font-weight:700}
QPushButton,QLineEdit,QComboBox,QSpinBox {background:white;border:1px solid #d2dfe6;border-radius:7px;padding:7px 11px;min-height:18px}
QPushButton:hover,QComboBox:hover,QLineEdit:focus {border-color:#098e83}
QPushButton#primary {color:white;background:#047d73;border:1px solid #047d73;font-weight:600}
QPushButton#primary:hover {background:#00675f} QPushButton:disabled {color:#91a6b3;background:#e4ebf0}
QPushButton#flag {background:#fff1d6;color:#89510b;border-color:#f5dca6}
#rail QPushButton {color:#eaf7fa;background:#213f54;border:1px solid #38576a}
#rail QPushButton:hover {background:#34586d}
QListWidget#library {background:transparent;border:none;color:#cbdbe6;outline:0}
QListWidget#library::item {padding:11px 7px;border-radius:6px;margin-bottom:3px}
QListWidget#library::item:selected {background:#21535b;color:#b8fff1}
QListWidget#library::item:hover:!selected {background:#1e394f}
QTableView {background:white;alternate-background-color:#f6f9fb;gridline-color:#edf1f5;border:none;selection-background-color:#d9f4ef;selection-color:#13433e}
QHeaderView::section {background:#eef3f6;color:#466176;border:none;padding:7px;font-weight:600}
QSplitter::handle {background:transparent;height:9px}
QComboBox QAbstractItemView,QListWidget {background:white;color:#173449;selection-background-color:#d8f1ed;selection-color:#163349}
QToolTip {background:#173449;color:white;padding:5px}
'''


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
        self.setWindowTitle('New analysis')
        self.setMinimumWidth(610)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(14)
        layout.addWidget(text('New analysis', 'title'))
        self.mode = QComboBox()
        self.mode.addItems(['Training log', 'Checkpoint', 'Report timeline', 'Replay frozen report'])
        layout.addWidget(self.mode)
        stack = QStackedWidget()
        self.mode.currentIndexChanged.connect(stack.setCurrentIndex)
        layout.addWidget(stack)

        def page(hint):
            widget = QWidget()
            stack.addWidget(widget)
            form = QFormLayout(widget)
            form.setSpacing(12)
            notice = text(hint, 'muted')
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
        form = page('CPU only. Probes load the full model into host memory; gradients require additional RAM.')
        self.root = field(form, 'Checkpoint', None)
        self.base = field(form, 'Baseline', None, 'Optional comparison checkpoint')
        self.probe = field(form, 'Probe', 'Probe (*.txt *.npy)', 'Optional short text or token IDs')
        self.switches = {}
        for key, title in [('details', 'Heads, FFNs and convolution'), ('gradients', 'CE backward pass'), ('spectra', 'Matrix spectra · CPU intensive')]:
            self.switches[key] = QCheckBox(title)
            form.addRow(self.switches[key])
        self.lens = QLineEdit()
        self.lens.setPlaceholderText('Optional: 0,3 · one sequence, up to 8 next-token positions')
        form.addRow('Lens positions', self.lens)
        for key, title in [('semantic', 'Arithmetic equivalence · 32 synthetic expressions'),
                           ('manifest', 'Replayable · inactive disk checkpoints only, bypass RAM copy')]:
            self.switches[key] = QCheckBox(title)
            form.addRow(self.switches[key])
        self.donor = field(form, 'Donor IDs', 'Aligned IDs (*.npy)', 'Optional aligned sequence')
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
        form = page('Replay a trusted local manifest. Original inactive files must remain at their recorded paths.')
        self.replay = field(form, 'Saved report', 'Reports (*.json)')
        self.error = text('')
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
        if not self.root.text():
            raise ValueError('Choose a checkpoint.')
        args = ['snapshot', self.root.text(), '--frozen']
        if self.base.text():
            args.extend(['--baseline', self.base.text()])
        if self.probe.text():
            args.extend(['--tokens' if self.probe.text().endswith('.npy') else '--text', self.probe.text()])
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
            if not self.donor.text() or not branch or not pos.isdecimal():
                raise ValueError('Choose donor IDs and enter branch@position.')
            args.extend(['--patch-source', self.donor.text(), '--patch-point', branch, '--patch-position', pos])
        if self.circuit.text().strip():
            args.extend(['--circuit', self.circuit.text().strip()])
        for key in self.mute.text().split(','):
            if key.strip():
                args.extend(['--ablate', key.strip()])
        if not self.probe.text() and set(args).intersection({'--ablate', '--details', '--gradients', '--lens', '--patch-source', '--circuit'}):
            raise ValueError('Select a short .txt or .npy probe for functional diagnostics.')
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
    if not isinstance(data, dict) or data.get('schema') != 1 or data.get('kind') not in TITLES:
        raise ValueError('Expected a schema 1 Model Lab report.')
    kind = data['kind']
    if kind == 'training':
        last, window = data['latest'], data['windows'][-1]
        cards = [('Update', last['step']), ('Window CE', window['ce']), ('Median gradient', window['grad_median']),
                 ('Targets / sec', round(window['tokens_per_second']))]
        order = ['windows', 'validation', 'sources', 'memory_samples', 'history']
        charts = ['history', 'validation']
    elif kind == 'timeline':
        seq = data['snapshots']
        cards = [('Snapshots', len(seq)), ('First step', seq[0]['step']), ('Last step', seq[-1]['step']),
                 ('Changes', len(data['changes']))]
        order, charts = ['snapshots', 'changes'], ['snapshots']
    else:
        vocab = data.get('vocabulary', {})
        cards = [('Step', data.get('step')), ('Parameters', data['elements']), ('Common energy', vocab.get('common_energy')),
                 ('Probe CE', data.get('prediction', {}).get('ce'))]
        order = ['branches', 'lens', 'heads', 'feed_forward', 'ablations', 'gradients', 'tensors']
        charts = ['branches', 'features', 'convolution_outputs', 'heads', 'feed_forward', 'tensors']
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
    metrics = []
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

    def __init__(self, path, parent, live=None):
        super().__init__(parent)
        self.path = path
        self.live = live

    def run(self):
        try:
            self.ready.emit(prepare(self.path, self.live))
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            self.failed.emit(str(exc))


class Lab(QMainWindow):
    def __init__(self, initial=None):
        super().__init__()
        self.setWindowTitle('Model Lab  /  MyLocal LLM')
        self.resize(1320, 870)
        self.setMinimumSize(990, 680)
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
        rail.setFixedWidth(238)
        body.addWidget(rail)
        side.addSpacing(9)
        side.addWidget(text('Model Lab', 'brand'))
        side.addWidget(text('B  /  D   •   Diagnostics'))
        side.addSpacing(18)
        self.open_button = button('Open report…', self.browse)
        side.addWidget(self.open_button)
        self.ram_path = self.ram_dir = self.ram_worker = None
        self.ram_info = text('No checkpoint loaded')
        self.ram_info.setWordWrap(True)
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
        self.library = QListWidget()
        self.library.setObjectName('library')
        self.library.setTextElideMode(Qt.ElideMiddle)
        self.library.itemClicked.connect(lambda item: self.load(Path(item.data(Qt.UserRole))))
        side.addWidget(self.library, 1)
        self.folder = button('Show report folder', self.open_folder)
        self.folder.setEnabled(False)
        side.addWidget(self.folder)
        side.addWidget(text('Local only   /   CPU analysis'))
        self.saved = {}
        self.live_source = None
        self.timer = QTimer(self)
        self.timer.setInterval(30000)
        self.timer.timeout.connect(self.refresh)
        outer = QVBoxLayout()
        outer.setContentsMargins(24, 12, 24, 16)
        outer.setSpacing(14)
        body.addLayout(outer, 1)
        nav = QHBoxLayout()
        self.tabs = QTabBar()
        self.tabs.setDrawBase(False)
        for name in ('Training', 'Checkpoints', 'Benchmarks'):
            self.tabs.addTab(name)
        nav.addWidget(self.tabs)
        nav.addStretch()
        self.chat = Chat()
        self.dock = QDockWidget('Model chat', self)
        self.prompt_panel = CheckpointPrompt()
        self.prompt_panel.prepare_checkpoint = self.prepare_checkpoint
        modes = QTabWidget()
        modes.setObjectName('chatModes')
        modes.addTab(self.prompt_panel, 'Checkpoint')
        modes.addTab(self.chat, 'Local server')
        self.dock.setWidget(modes)
        self.dock.setMinimumWidth(312)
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
        main.setSpacing(13)
        line = QHBoxLayout()
        heading = QVBoxLayout()
        self.title = text('Welcome to Model Lab', 'title')
        self.subtitle = text('Open a saved report or run a new analysis.', 'muted')
        heading.addWidget(self.title)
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
        intro.addStretch()
        for title, hint in [('Training log', 'Review convergence, validation, throughput and GPU samples.'),
                            ('Checkpoint', 'Inspect a decoder, probe its components or mute selected branches.'),
                            ('Timeline', 'Compare compatible snapshots from the same training lineage.')]:
            intro.addWidget(text(title, 'section'))
            intro.addWidget(text(hint, 'muted'))
            intro.addSpacing(20)
        intro.addStretch()
        self.pages.addWidget(empty)
        page = QWidget()
        self.pages.addWidget(page)
        content = QVBoxLayout(page)
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(12)
        cards = QHBoxLayout()
        self.cards = []
        for _ in range(4):
            card, layout = panel()
            title, value = text('', 'eyebrow'), text('', 'number')
            layout.addWidget(title)
            layout.addWidget(value)
            cards.addWidget(card, 1)
            self.cards.append((title, value))
        content.addLayout(cards)
        splitter = QSplitter(Qt.Vertical)
        splitter.setChildrenCollapsible(False)
        content.addWidget(splitter, 1)
        self.plot, layout = panel()
        controls = QHBoxLayout()
        controls.addWidget(text('Explore', 'section'))
        controls.addStretch()
        self.metric_picker, self.range = QComboBox(), QComboBox()
        self.metric_picker.setMinimumContentsLength(32)
        self.metric_picker.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.range.addItems(['All samples', 'Last 500', 'Last 100'])
        for combo in (self.metric_picker, self.range):
            combo.currentIndexChanged.connect(self.draw)
            controls.addWidget(combo)
        layout.addLayout(controls)
        self.trace = Trace()
        layout.addWidget(self.trace, 1)
        splitter.addWidget(self.plot)
        table_panel, layout = panel()
        tools = QHBoxLayout()
        self.section = QComboBox()
        self.section.currentIndexChanged.connect(self.populate)
        self.search = QLineEdit()
        self.search.setPlaceholderText('Filter rows…')
        self.count = text('', 'muted')
        tools.addWidget(self.section)
        tools.addWidget(self.count)
        tools.addStretch()
        tools.addWidget(self.search)
        layout.addLayout(tools)
        self.table = QTableView()
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().hide()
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
        splitter.setSizes([320, 305])
        bottom = QHBoxLayout()
        self.status = text('Ready', 'muted')
        self.cancel = button('Cancel analysis', self.stop)
        self.cancel.hide()
        bottom.addWidget(self.status, 1)
        bottom.addWidget(self.cancel)
        main.addLayout(bottom)
        self.tabs.currentChanged.connect(self.switch)
        QShortcut(QKeySequence.Open, self, activated=self.browse)
        QShortcut(QKeySequence.New, self, activated=self.new)
        reports = sorted(LIBRARY.glob('*/report.json'), key=lambda f: f.stat().st_mtime, reverse=True)
        for path in reports:
            self.add_item(path)
        if initial or reports:
            self.load(Path(initial) if initial else reports[0])

    def switch(self, tab):
        self.follow.setChecked(False)
        self.workspace.setCurrentIndex(int(tab == 2))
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
        item = QListWidgetItem(path.parent.name if path.name == 'report.json' else path.stem)
        item.setData(Qt.UserRole, str(path))
        item.setToolTip(str(path))
        self.library.addItem(item)
        return item

    def busy(self, message=None):
        for widget in (self.run_button, self.library, self.open_button, self.tabs, self.follow):
            widget.setEnabled(not message)
        self.status.setText(message or 'Ready')

    def browse(self):
        if self.open_button.isEnabled():
            path, _ = QFileDialog.getOpenFileName(self, 'Open report', str(LIBRARY), 'Model Lab (*.json)')
            if path:
                self.load(Path(path))

    def open_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path.parent)))

    def load(self, path, live=None):
        if not live:
            self.follow.setChecked(False)
        self.busy('Reading report…')
        self.reader = Reader(path.resolve(), self, live)
        self.reader.ready.connect(self.show_report)
        self.reader.failed.connect(self.failure)
        self.reader.finished.connect(self.reader.deleteLater)
        self.reader.start()

    def show_report(self, result):
        self.path = self.sender().path
        data, cards, self.sections, metrics = result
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
        self.library.setCurrentItem(item or self.add_item(self.path))
        self.folder.setEnabled(True)
        self.title.setText(TITLES[data['kind']])
        self.subtitle.setText(f'{item.text()[:38] if item else self.path.parent.name[:38]}   /   {data.get("created_utc", "")[:16].replace("T", " ")} UTC')
        self.messages = data.get('flags', [])
        self.flags.setVisible(bool(self.messages))
        self.flags.setText(f'{len(self.messages)} alert' + ('s' if len(self.messages) != 1 else ''))
        for (title, value), (name, v) in zip(self.cards, cards):
            title.setText(name.upper())
            value.setText(display(v))
        self.pages.setCurrentIndex(1)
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
        self.busy()
        self.status.setText('Read-only report   ·   Hover for values   ·   Click a column to sort')

    def draw(self):
        metric = self.metric_picker.currentData()
        if metric:
            group, key = metric
            self.trace.set_series(self.sections[group], key, [0, 500, 100][self.range.currentIndex()])

    def populate(self):
        name = self.section.currentData()
        if not name:
            return
        self.search.clear()
        old = self.proxy.sourceModel()
        self.table.sortByColumn(-1, Qt.AscendingOrder)
        self.proxy.setSourceModel(Records(self.sections[name], self.proxy, heatmap=name == 'residual_rms_heatmap'))
        if old is not None:
            old.deleteLater()
        self.table.horizontalHeader().setResizeContentsPrecision(50)
        self.table.resizeColumnsToContents()
        self.filter_rows('')

    def filter_rows(self, query):
        self.proxy.setFilterFixedString(query)
        self.count.setText(f'{self.proxy.rowCount():,} rows')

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

    def prepare_checkpoint(self, source, ready, expected=None):
        if self.ram_worker:
            self.ram_info.setText('Loading checkpoint…')
            return
        if self.ram_path and Path(source).resolve() in (self.ram_path, Path(self.ram_source)):
            if expected is not None and expected != self.ram_state['step']:
                self.prompt_panel.status.setText('Report step differs from loaded checkpoint')
                return
            ready(self.ram_path)
        else:
            self.capture_ram(source, ready, expected)

    def choose_ram(self, source=None):
        source = source or QFileDialog.getExistingDirectory(self, 'Native checkpoint folder', str(ROOT))
        if not source:
            return
        self.capture_ram(source)

    def refresh_ram(self):
        self.capture_ram(self.ram_source)

    def capture_ram(self, source, ready=None, expected=None, *, baseline=False):
        if self.ram_worker:
            return
        try:
            self.pending_dir = tempfile.TemporaryDirectory(dir='/dev/shm', prefix=f'mini-llm-{os.getuid()}-request-')
        except (AttributeError, OSError) as exc:
            QMessageBox.warning(self, 'RAM snapshot unavailable', str(exc))
            return
        self.pending_source = str(Path(source).resolve())
        self.pending_ready, self.pending_step, self.pending_base = ready, expected, baseline
        self.ram_add.setEnabled(False)
        self.ram_refresh.setEnabled(False)
        self.ram_release.setText('Cancel request')
        self.ram_release.show()
        self.ram_info.setText('Loading checkpoint…')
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
        error = ''
        try:
            if code:
                raise ValueError(bytes(proc.readAllStandardError()).decode(errors='replace').strip() or proc.errorString())
            if self.process or self.bench.process or not self.prompt_panel.send_btn.isEnabled() or QApplication.activeModalWidget():
                raise ValueError('Lab is busy. Previous snapshot retained; request again when idle.')
            path = Path(self.pending_dir.name) / Path(self.pending_source).name
            state = json.loads((path / 'training_state.json').read_text())
            meta = json.loads((path / 'ram_snapshot.json').read_text())
            if self.pending_step is not None and state['step'] != self.pending_step:
                raise ValueError('Report step differs from published checkpoint')
            if self.pending_base:
                self.baseline_dir, self.pending_dir = self.pending_dir, None
            else:
                self.prompt_panel.select(str(path), state['step'])
                self.prompt_panel.status.setText('Checkpoint ready')
                if self.ram_dir:
                    self.ram_dir.cleanup()
                self.ram_dir, self.pending_dir = self.pending_dir, None
                self.ram_source = self.pending_source
                self.ram_path, self.ram_state, self.ram_meta = path, state, meta
                self.bench.ram_path = Path(self.ram_source)
        except (ValueError, KeyError, OSError) as exc:
            error = str(exc).splitlines()[-1]
            self.pending_dir.cleanup()
        self.describe_ram()
        if error:
            self.prompt_panel.status.setText('RAM capture failed · previous selection retained')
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
            return
        available = next((int(s.split()[1]) * 1024 for s in Path('/proc/meminfo').read_text().splitlines()
                          if s.startswith('MemAvailable:')), 0)
        age = max(0, int(time.time() - self.ram_meta['created']))
        self.ram_info.setText(f"{self.ram_path.name} · step {self.ram_state['step']}\n"
                              f"{self.ram_state.get('supervised_tokens_total', '—')} targets · {age}s old\n"
                              f"{self.ram_meta['bytes']/2**30:.2f} GiB · {available/2**30:.1f} GiB RAM free\n"
                              f"{shutil.disk_usage('/dev/shm').free/2**30:.1f} GiB tmpfs free")
        self.ram_info.setToolTip(self.ram_source)

    def release_ram(self):
        if self.ram_worker:
            self.pending_ready = None
            proc, self.ram_worker = self.ram_worker, None
            proc.kill()
            proc.waitForFinished(3000)
            self.pending_dir.cleanup()
            self.prompt_panel.status.setText('RAM capture cancelled')
        elif self.ram_path:
            if self.process or self.bench.process:
                QMessageBox.information(self, 'RAM snapshot', 'Finish analysis and benchmarking before release.')
                return
            if self.prompt_panel.path == str(self.ram_path):
                self.prompt_panel.select(None, None)
            self.ram_dir.cleanup()
            self.bench.ram_path = self.ram_path = self.ram_dir = None
        self.describe_ram()

    def new(self):
        if not self.run_button.isEnabled():
            return
        if self.tabs.currentIndex() == 2:
            if not self.bench.process:
                self.bench.plan()
            return
        dialog = NewAnalysis(self)
        if self.tabs.currentIndex() == 0:
            dialog.mode.setEnabled(False)
        else:
            dialog.mode.setCurrentIndex(1)
            dialog.mode.model().item(0).setEnabled(False)
        if dialog.exec():
            self.run_analysis(dialog.args)
        dialog.deleteLater()

    def run_analysis(self, args):
        if args[0] != 'snapshot' or '--manifest' in args:
            self.start_analysis(args)
            return

        def analyze(path):
            resolved = list(args)
            resolved[1] = str(path)
            if '--baseline' not in args:
                self.start_analysis(resolved)
                return
            index = args.index('--baseline') + 1
            def compare(base):
                resolved[index] = str(base)
                self.start_analysis(resolved)
            if Path(args[index]).resolve() in (path, Path(self.ram_source)):
                compare(path)
            else:
                self.capture_ram(args[index], compare, baseline=True)

        self.prepare_checkpoint(args[1], analyze)

    def start_analysis(self, args):
        self.destination = LIBRARY / datetime.now().strftime('%Y%m%d_%H%M%S_%f_'+args[0])
        proc = self.process = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        for key, value in [('MINI_LLM_BACKEND', 'numpy'), ('OPENBLAS_NUM_THREADS', '2'), ('OMP_NUM_THREADS', '1')]:
            env.insert(key, value)
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(str(ROOT))
        proc.setProcessChannelMode(QProcess.MergedChannels)
        proc.finished.connect(self.done)
        proc.errorOccurred.connect(self.process_error)
        self.cancelled = False
        self.cancel.show()
        self.busy('Running CPU analysis…  You can still explore the current report.')
        proc.start(sys.executable, ['-B', '-m', 'devtools.diagnostics.model_health', '--output', str(self.destination), *args])

    def stop(self):
        if self.process:
            self.cancelled = True
            self.process.kill()

    def process_error(self, error):
        if error == QProcess.FailedToStart:
            self.done(1)

    def done(self, code, *_):
        proc, self.process = self.process, None
        if self.baseline_dir:
            self.baseline_dir.cleanup()
            self.baseline_dir = None
        self.cancel.hide()
        proc.deleteLater()
        if self.cancelled:
            self.busy()
            self.status.setText('Analysis cancelled')
        elif code:
            self.failure(bytes(proc.readAllStandardOutput()).decode(errors='replace')[-4000:] or proc.errorString())
        else:
            self.load(self.destination / 'report.json')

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
            self.process.waitForFinished(3000)
        self.prompt_panel.stop()
        if self.ram_worker:
            self.release_ram()
        if self.ram_path:
            self.release_ram()
        self.chat.stop()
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
