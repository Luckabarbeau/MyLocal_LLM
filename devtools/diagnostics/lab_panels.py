"""Model Lab's local chat and benchmark workspace."""
from datetime import datetime
import json
import os
from pathlib import Path
import sys

from PySide6.QtCore import QElapsedTimer, QProcess, QProcessEnvironment, QThread, QTimer, Qt, QUrl, Slot
from PySide6.QtGui import QKeySequence, QShortcut, QTextCursor
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkProxy, QNetworkRequest
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
    QFrame, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter, QTableView, QVBoxLayout, QWidget)

from .lab_chat_widgets import Composer, Transcript, read_answer
from .lab_widgets import Records, Trace, label
from .lab_notes import note

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'benchmarks/results'


def action(title, slot, primary=False):
    btn = QPushButton(title)
    if primary:
        btn.setObjectName('primary')
    btn.clicked.connect(slot)
    return btn


def caption(text, role='muted', buddy=None):
    item = QLabel(text)
    item.setObjectName(role)
    if buddy is not None:
        item.setBuddy(buddy)
        buddy.setAccessibleName(text.replace('&', ''))
    return item


def panel(parent):
    frame = QFrame()
    frame.setObjectName('panel')
    parent.addWidget(frame)
    box = QVBoxLayout(frame)
    box.setContentsMargins(12, 10, 12, 10)
    box.setSpacing(8)
    return box


def flexible(combo):
    combo.setMinimumContentsLength(6)
    combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    combo.currentTextChanged.connect(combo.setToolTip)
    combo.setToolTip(combo.currentText())


def shortcut(scope, key, callback):
    binding = QShortcut(QKeySequence(key), scope)
    binding.setContext(Qt.WidgetWithChildrenShortcut)
    binding.activated.connect(callback)


class CheckpointPrompt(QWidget):
    def __init__(self):
        super().__init__()
        self.process = None
        self.path = self.step = None
        outer = QVBoxLayout(self)
        layout = panel(outer)
        layout.addWidget(caption('Native checkpoint', 'section'))
        self.target = QLabel('Open a checkpoint report or choose a model.')
        self.target.setTextFormat(Qt.PlainText)
        self.target.setWordWrap(True)
        self.target.setObjectName('muted')
        self.target.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.target.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        layout.addWidget(self.target)
        self.choose_btn = action('Choose checkpoint…', self.choose)
        layout.addWidget(self.choose_btn)
        self.device = QComboBox()
        self.device.addItem('CPU · NumPy', 'numpy')
        self.device.addItem('GPU · CuPy', 'cupy')
        self.sampling = QComboBox()
        self.sampling.addItems(['Greedy', 'Temperature', 'Top-K', 'Top-P'])
        row = QHBoxLayout()
        for name, field in (('&Device', self.device), ('&Sampling', self.sampling)):
            column = QVBoxLayout()
            column.addWidget(caption(name, buddy=field))
            column.addWidget(field)
            row.addLayout(column, 1)
        layout.addLayout(row)
        self.gpu_notice = QLabel('Uses the first visible GPU. Check that it is idle before generating.')
        self.gpu_notice.setWordWrap(True)
        self.gpu_notice.hide()
        layout.addWidget(self.gpu_notice)
        toggle = QPushButton('Show inference settings')
        toggle.setCheckable(True)
        layout.addWidget(toggle)
        self.settings = QWidget()
        form = QFormLayout(self.settings)
        form.setContentsMargins(0, 0, 0, 0)
        self.threads = QSpinBox()
        self.threads.setRange(1, os.cpu_count() or 1)
        self.threads.setValue(2)
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(.01, 5.)
        self.temperature.setSingleStep(.05)
        self.temperature.setValue(.8)
        self.top_k = QSpinBox()
        self.top_k.setRange(1, 1000000)
        self.top_k.setValue(40)
        self.top_p = QDoubleSpinBox()
        self.top_p.setRange(.01, 1.)
        self.top_p.setSingleStep(.05)
        self.top_p.setValue(.95)
        self.seed = QSpinBox()
        self.seed.setRange(-1, 2147483647)
        self.seed.setSpecialValueText('Random')
        self.seed.setValue(42)
        self.keep = QCheckBox('Keep model loaded')
        self.keep.setChecked(True)
        for name, widget in [('CPU threads', self.threads), ('Temperature', self.temperature),
                             ('Top-K', self.top_k), ('Top-P', self.top_p), ('Seed', self.seed)]:
            form.addRow(name, widget)
        form.addRow(self.keep)
        settings_view = QScrollArea()
        settings_view.setWidgetResizable(True)
        settings_view.setFrameShape(QFrame.NoFrame)
        settings_view.setWidget(self.settings)
        settings_view.setMaximumHeight(200)
        settings_view.hide()
        layout.addWidget(settings_view)
        toggle.toggled.connect(settings_view.setVisible)
        toggle.toggled.connect(lambda on: toggle.setText('Hide inference settings' if on else 'Show inference settings'))
        self.sampling.currentIndexChanged.connect(self.update_sampling)
        self.update_sampling()
        self.device.currentIndexChanged.connect(self.stop)
        self.threads.valueChanged.connect(self.stop)
        self.keep.toggled.connect(lambda checked: None if checked else self.stop())
        self.history = QPlainTextEdit()
        self.history.setReadOnly(True)
        layout = panel(outer)
        outer.setStretch(1, 1)
        self.history.setAccessibleName('Checkpoint responses')
        self.history.setPlaceholderText('Generated text will appear here. Choose a checkpoint, then enter a prompt below.')
        self.clear_btn = action('Clear conversation', self.clear)
        self.turns = []
        self.conversation = QCheckBox('Include history')
        self.conversation.setToolTip('Include earlier conversation turns using User: and Assistant: labels.')
        actions = QHBoxLayout()
        actions.addWidget(self.conversation)
        actions.addStretch()
        actions.addWidget(self.clear_btn)
        layout.addLayout(actions)
        layout.addWidget(self.history, 1)
        self.prompt = QPlainTextEdit()
        self.prompt.setTabChangesFocus(True)
        self.prompt.setMaximumHeight(110)
        layout.addWidget(caption('&Prompt · Ctrl+Enter to generate', buddy=self.prompt))
        self.conversation.toggled.connect(self.change_mode)
        self.change_mode(False)
        layout.addWidget(self.prompt)
        controls = QHBoxLayout()
        self.tokens = QSpinBox()
        self.tokens.setRange(1, 512)
        self.tokens.setValue(64)
        self.tokens.setSuffix(' tokens')
        self.send_btn = action('Generate', self.send, True)
        self.unload = action('Unload', self.stop)
        self.unload.setEnabled(False)
        shortcut(self.prompt, 'Ctrl+Return', self.send_btn.click)
        shortcut(self.prompt, 'Ctrl+Enter', self.send_btn.click)
        self.tokens.setAccessibleName('Maximum new tokens')
        self.tokens.setToolTip('Maximum number of new tokens')
        for widget in (self.tokens, self.unload, self.send_btn):
            controls.addWidget(widget)
        layout.addLayout(controls)
        self.status = caption('Ready · local inference without a server')
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

    def update_sampling(self):
        mode = self.sampling.currentText()
        form = self.settings.layout()
        form.setRowVisible(self.temperature, mode != 'Greedy')
        form.setRowVisible(self.seed, mode != 'Greedy')
        form.setRowVisible(self.top_k, mode == 'Top-K')
        form.setRowVisible(self.top_p, mode == 'Top-P')

    def change_mode(self, enabled):
        self.prompt.setPlaceholderText('Message · includes earlier conversation turns' if enabled else
                                       'Raw prompt · each completion starts fresh')

    def clear(self):
        self.turns.clear()
        self.history.clear()
        self.prompt.clear()
        self.prompt.setFocus()

    def set_busy(self, busy):
        for widget in (self.device, self.settings, self.sampling, self.tokens, self.send_btn, self.choose_btn, self.clear_btn, self.conversation):
            widget.setEnabled(not busy)
        self.unload.setEnabled(self.process is not None)
        self.unload.setText('Stop' if busy else 'Unload')

    def environment(self):
        env = QProcessEnvironment.systemEnvironment()
        env.insert('MINI_LLM_BACKEND', self.device.currentData())
        for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
            env.insert(key, str(self.threads.value()) if self.device.currentData() == 'numpy' else '1')
        return env

    def choose(self):
        path = QFileDialog.getExistingDirectory(self, 'Native checkpoint', str(ROOT))
        if path:
            self.select(path, None)

    def select(self, path, step):
        self.stop()
        self.path, self.step = path, step
        self.target.setText(f'{path} · step {step}' if step is not None else str(path or 'Choose a checkpoint.'))
        self.turns.clear()
        self.history.clear()

    def send(self):
        prompt = self.prompt.toPlainText()
        if not self.path or not prompt.strip():
            self.status.setText('Choose a checkpoint and enter a prompt.')
            return
        if not self.send_btn.isEnabled():
            return
        self.prepare_checkpoint(self.path, lambda path: self.generate(path, prompt), self.step)

    def generate(self, path, prompt):
        mode = self.sampling.currentText()
        options = dict(temperature=0. if mode == 'Greedy' else self.temperature.value(),
                       top_k=self.top_k.value() if mode == 'Top-K' else None,
                       top_p=self.top_p.value() if mode == 'Top-P' else 1.,
                       seed=self.seed.value() if mode != 'Greedy' and self.seed.value() >= 0 else None)
        chat = self.conversation.isChecked()
        self.pending_prompt = prompt
        self.reply_parts = []
        label = 'You' if chat else 'Prompt'
        self.history.appendPlainText(f'{label} · {mode}\n' + prompt)
        if self.process is None:
            self.status.setText(f'Loading checkpoint · {self.device.currentText()}…')
            proc = self.process = QProcess(self)
            proc.setWorkingDirectory(str(ROOT))
            proc.setProcessEnvironment(self.environment())
            proc.readyReadStandardOutput.connect(self.receive)
            proc.finished.connect(self.finished)
            proc.errorOccurred.connect(self.failed)
            proc.start(sys.executable, ['-B', '-u', '-m', 'devtools.diagnostics.lab_prompt'])
        self.set_busy(True)
        request = dict(path=str(path), step=self.step, prompt=prompt, tokens=self.tokens.value(), sampling=options)
        if chat:
            request['turns'] = self.turns
        self.process.write((json.dumps(request) + '\n').encode())

    def receive(self):
        proc = self.sender()
        while proc is self.process and proc.canReadLine():
            event = json.loads(bytes(proc.readLine()))
            if 'step' in event:
                self.history.appendPlainText(f"Model · step {event['step']}\n")
                self.status.setText(f'Generating · {self.device.currentText()}…')
            elif 'text' in event:
                from PySide6.QtGui import QTextCursor
                self.history.moveCursor(QTextCursor.End)
                self.reply_parts.append(event['text'])
                self.history.insertPlainText(event['text'])
            elif 'done' in event:
                latency = '—' if event['first_ms'] is None else f"{event['first_ms']:.0f} ms"
                summary = (f"{event['tokens']} tokens · {event['done']} · first token {latency}"
                           f" · {event['rate']:.2f} tok/s")
                if self.conversation.isChecked():
                    dropped = event['dropped']
                    del self.turns[:dropped]
                    self.turns.append((self.pending_prompt, ''.join(self.reply_parts)))
                    if self.prompt.toPlainText() == self.pending_prompt:
                        self.prompt.clear()
                    if dropped:
                        summary += f' · {dropped} older turns omitted'
                self.reply_parts.clear()
                self.pending_prompt = None
                if self.keep.isChecked():
                    self.set_busy(False)
                    summary += f' · model resident on {self.device.currentText()}'
                else:
                    self.stop()
                    summary += ' · unloaded'
                self.status.setText(summary)

    def failed(self, error):
        if error == QProcess.FailedToStart:
            self.finished()

    def finished(self, *_):
        proc = self.sender()
        if proc is self.process:
            errors = bytes(proc.readAllStandardError()).decode(errors='replace').splitlines()
            self.status.setText(errors[-1][:400] if errors else proc.errorString())
            self.process = None
            self.set_busy(False)
        proc.deleteLater()

    def stop(self):
        proc, self.process = self.process, None
        if proc:
            proc.kill()
            proc.waitForFinished(3000)
        self.set_busy(False)
        gpu = self.device.currentData() == 'cupy'
        self.gpu_notice.setVisible(gpu)
        self.settings.layout().setRowVisible(self.threads, not gpu)
        self.status.setText('Ready · no server')


class ReportQuery(QThread):
    def __init__(self, parent, command, question):
        super().__init__(parent)
        self.command, self.question = command, question
        self.reports = parent.private.reports
        lab = parent.agent.lab
        self.ram_root = str(lab.ram_path) if lab.ram_path else None
        self.ram_source = getattr(lab, 'ram_source', None)
        self.library_sources = dict(parent.library_sources)
        self.library_truncated = lab.library.count() > len(self.library_sources)
        self.result = None

    def run(self):
        from .lab_agent_tools import query
        try:
            if self.command == 'library':
                from .lab_agent_reports import catalogue
                result = catalogue(self.library_sources, self.isInterruptionRequested)
                result['truncated'] = result['truncated'] or self.library_truncated
            else:
                result = query(self.reports, self.command, self.isInterruptionRequested,
                               ram_root=self.ram_root, ram_source=self.ram_source)
            json.dumps(result, allow_nan=False)
            self.result = result
        except InterruptedError:
            return
        except KeyError as exc:
            missing = str(exc.args[0]) if exc.args else ''
            if missing.startswith('L') and missing[1:].isdigit():
                self.result = dict(error=f'{missing} is a library ID, not a pinned report. Use inspect {missing}, then the returned R#.',
                                   recovery=f'inspect {missing}', pinned_reports=list(self.reports))
            else:
                self.result = dict(error=f'Unknown report, table or column: {missing[:96]}. Use find R# all or provenance R#.',
                                   pinned_reports=list(self.reports))
        except (OSError, ValueError, ArithmeticError, TypeError, AttributeError) as exc:
            self.result = {'error': str(exc)[:180]}


class Chat(QWidget):
    def __init__(self, agent=None):
        super().__init__()
        self.agent = agent
        self.query_worker = None
        self.workspace_busy = False
        self.execution_active = False
        self.library_sources = {}
        self.draft = self.attachment = self.plan = None
        self.pending_action = self.observation = None
        self.network = QNetworkAccessManager(self)
        self.network.setProxy(QNetworkProxy(QNetworkProxy.NoProxy))
        self.reply = None
        self.messages = []
        outer = QVBoxLayout(self)
        layout = panel(outer)
        outer.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(5)
        header = QHBoxLayout()
        self.server_name = caption('Local server', 'section')
        self.server_name.setTextFormat(Qt.PlainText)
        self.server_name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        header.addWidget(self.server_name, 1)
        self.settings_btn = QPushButton('Server settings')
        self.settings_btn.setCheckable(True)
        self.settings_btn.setChecked(True)
        header.addWidget(self.settings_btn)
        layout.addLayout(header)
        self.server_settings = QWidget()
        settings = QVBoxLayout(self.server_settings)
        settings.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.server_settings)
        self.settings_btn.toggled.connect(self.server_settings.setVisible)
        self.port = QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(8095)
        server = QHBoxLayout()
        server.addWidget(caption('127.0.0.1 · &Port', buddy=self.port))
        server.addWidget(self.port)
        self.connect_btn = action('Connect', self.discover)
        server.addWidget(self.connect_btn)
        settings.addLayout(server)
        self.model = QComboBox()
        flexible(self.model)
        self.model.setPlaceholderText('Connect to list models')
        self.model.model().rowsInserted.connect(self.select_first_model)
        self.model.setAccessibleName('Local server model')
        settings.addWidget(self.model)
        options = QHBoxLayout()
        layout.addLayout(options)
        self.assist = QCheckBox('Lab agent')
        self.assist.setToolTip('Enable checkpoint discovery, full-table tools, report exploration and automatic navigation. Costly studies require review.')
        self.assist.setVisible(agent is not None)
        self.assist.toggled.connect(self.clear)
        options.addWidget(self.assist)
        self.background = QCheckBox('Tools & navigation')
        self.background.setToolTip('Enabled by default for the agent. Uncheck for review-only mode: proposals do not execute. Clear releases report pins, not RAM weights.')
        self.background.hide()
        self.background.toggled.connect(self.clear)
        self.assist.toggled.connect(self.background.setVisible)
        self.assist.toggled.connect(self.reset_background)
        options.addWidget(self.background)
        options.addStretch()
        self.private = None
        self.pin_btn = action('Pin current report', self.pin_report)
        self.pin_btn.hide()
        self.background.toggled.connect(self.pin_btn.setVisible)
        private_tools = QHBoxLayout()
        private_tools.addWidget(self.pin_btn)
        self.notebook_btn = action('Notebook', self.open_notebook)
        self.notebook_btn.hide()
        self.background.toggled.connect(self.notebook_btn.setVisible)
        private_tools.addWidget(self.notebook_btn)
        layout.addLayout(private_tools)
        self.review_btn = action('Review proposed CPU study…', self.review_plan)
        self.review_btn.hide()
        layout.addWidget(self.review_btn)
        self.notice = caption('', 'hint')
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        self.execution_controls = QWidget()
        execution_form = QFormLayout(self.execution_controls)
        execution_form.setContentsMargins(0, 0, 0, 0)
        self.allow_execution = QCheckBox('Allow bounded CPU measurements')
        self.allow_execution.setToolTip('Let the agent run short snapshot/convolution analyses on the loaded read-only RAM copy. No GPU, training, arbitrary files or shell commands.')
        execution_form.addRow(self.allow_execution)
        self.run_seconds, self.run_mib = QSpinBox(), QSpinBox()
        self.run_seconds.setRange(1, 86400)
        self.run_seconds.setValue(600)
        self.run_mib.setRange(1, 1048576)
        self.run_mib.setValue(8192)
        execution_form.addRow('CPU job wall time (s)', self.run_seconds)
        execution_form.addRow('Child address-space cap (MiB)', self.run_mib)
        self.run_mib.setToolTip('A hard child-process limit, not model-response tokens or a reservation. Available host memory and minimum model size are checked before launch; estimates may exceed actual use.')
        self.execution_controls.hide()
        self.background.toggled.connect(self.execution_controls.setVisible)
        layout.addWidget(self.execution_controls)
        layout = panel(outer)
        outer.setStretch(1, 1)
        layout.setSpacing(5)
        toolbar = QHBoxLayout()
        self.state = caption('Conversation', 'section')
        self.state.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        toolbar.addWidget(self.state, 1)
        self.copy_btn = action('Copy', self.copy_latest)
        self.copy_btn.setToolTip('Copy the last complete answer as Markdown')
        self.read_btn = action('Expand', self.read_latest)
        self.read_btn.setToolTip('Open the latest answer in a larger reading window')
        self.report_btn = action('Save report', self.save_report)
        self.report_btn.setToolTip('Save the full interpretation and evidence as JSON and an offline HTML report, without copying model weights.')
        toolbar.addWidget(self.copy_btn)
        toolbar.addWidget(self.read_btn)
        toolbar.addWidget(self.report_btn)
        self.elapsed = QElapsedTimer()
        self.clock = QTimer(self)
        self.clock.setInterval(1000)
        self.clock.timeout.connect(self.update_elapsed)
        self.activity = caption('● Working', 'section')
        self.activity.setAccessibleName('Chat request in progress')
        self.activity.setToolTip('The local model or a lab tool is still working on this request.')
        self.activity.hide()
        toolbar.addWidget(self.activity)
        self.duration = caption('', 'hint')
        toolbar.addWidget(self.duration)
        layout.addLayout(toolbar)
        self.history = Transcript()
        layout.addWidget(self.history, 1)
        self.apply_btn = action('Apply', self.apply_action)
        self.apply_btn.hide()
        layout.addWidget(self.apply_btn)
        self.prompt = Composer()
        self.prompt.returnPressed.connect(self.send)
        layout.addWidget(caption('Enter to send   ·   Shift+Enter for a new line', 'hint'))
        layout.addWidget(self.prompt)
        row = QHBoxLayout()
        self.clear_btn = action('Clear', self.clear)
        self.send_btn = action('Send', self.send, True)
        self.stop_btn = action('Stop', self.stop)
        row.addWidget(self.clear_btn)
        row.addStretch()
        row.addWidget(self.stop_btn)
        row.addWidget(self.send_btn)
        layout.addLayout(row)
        self.port.valueChanged.connect(self.model.clear)
        self.model.currentIndexChanged.connect(self.clear)
        self.controls()

    def save_report(self):
        from .lab_agent_publication import publish, save_entry
        from .model_gui import LIBRARY
        if not self.draft:
            return
        try:
            directory = LIBRARY / 'agent_notebook'
            saved = save_entry(directory, self.draft)
            html = publish(directory, [self.draft])
            self.history.appendPlainText(f'Report saved · {saved}\nVisual report · {html}')
        except (OSError, ValueError) as exc:
            self.history.appendPlainText(f'Report save failed: {exc}')

    def read_latest(self):
        if self.messages:
            read_answer(self, self.model.currentText(), self.messages[-1]['content'])

    def copy_latest(self):
        from PySide6.QtWidgets import QApplication
        if self.messages:
            QApplication.clipboard().setText(self.messages[-1]['content'])

    def update_elapsed(self):
        elapsed = self.elapsed.elapsed() // 1000
        self.duration.setText(f'{elapsed//60}:{elapsed%60:02}')

    def open_notebook(self):
        from .lab_agent_notebook import Notebook
        from .model_gui import LIBRARY
        dialog = Notebook(self, LIBRARY / 'agent_notebook')
        dialog.exec()
        dialog.deleteLater()

    def review_plan(self):
        if self.plan and self.private and self.agent.lab.review_study(self.plan):
            self.history.appendPlainText('CPU study approved · monitor progress in the main window.')
            self.review_btn.hide()
            self.plan = None

    def reset_background(self, enabled):
        self.background.setChecked(enabled)

    def pin_report(self):
        from .lab_agent import PrivateWorkspace
        if self.private is None:
            self.private = PrivateWorkspace()
        try:
            key = self.agent.pin(self.private)
        except ValueError as exc:
            self.history.appendPlainText(str(exc))
            return False
        report = self.private.reports[key]['report']
        self.history.appendPlainText(f"Pinned {key} · {report['kind']} · step {report.get('step', '—')}")
        self.update_pins()
        return True

    def update_pins(self):
        self.pin_btn.setText(f'Pin report · {len(self.private.reports)}/4')
        self.pin_btn.setToolTip('\n'.join(f"{k} · {v['report']['kind']} · step {v['report'].get('step', '—')}" for k,v in self.private.reports.items()))

    def source_pin(self, path):
        if path is None:
            return None
        path = Path(path).resolve()
        return next((ref for ref, source in self.private.sources.items()
                     if Path(source).resolve() == path), None)

    def select_first_model(self):
        if self.model.currentIndex() < 0 and self.model.count():
            self.model.setCurrentIndex(0)

    def controls(self):
        busy = self.reply is not None or self.query_worker is not None or self.workspace_busy
        name = self.model.currentText() or 'Local server'
        self.server_name.setText(name)
        self.server_name.setToolTip(f'{name} · 127.0.0.1:{self.port.value()}')
        self.copy_btn.setEnabled(bool(self.messages))
        self.read_btn.setEnabled(bool(self.messages))
        self.copy_btn.setVisible(not busy)
        self.read_btn.setVisible(not busy)
        self.report_btn.setEnabled(bool(self.draft) and not busy)
        self.activity.setVisible(busy)
        self.duration.setVisible(busy)
        if busy and not self.clock.isActive():
            self.elapsed.start()
            self.update_elapsed()
            self.clock.start()
        elif not busy:
            self.clock.stop()
        if self.background.isChecked():
            self.notice.setText('Tools active · saved reports are passive; fresh run commands require Allow bounded CPU measurements · Stop anytime.')
        elif self.assist.isChecked():
            self.notice.setText('Review-only mode · proposals do not execute. Enable Tools & navigation for autonomous exploration.')
        else:
            self.notice.setText('No report attached. Servers may forward messages. Switching modes clears chat.')
        self.assist.setEnabled(not busy)
        self.background.setEnabled(not busy)
        self.pin_btn.setEnabled(not busy)
        self.notebook_btn.setEnabled(not busy)
        self.review_btn.setEnabled(not busy)
        for control in (self.allow_execution, self.run_seconds, self.run_mib):
            control.setEnabled(not busy)
        self.prompt.setPlaceholderText('Explain this plot or suggest a study…' if self.assist.isChecked() else 'Message the selected model…')
        for widget in (self.connect_btn, self.port, self.model, self.clear_btn, self.prompt):
            widget.setEnabled(not busy)
        self.state.setText(('Waiting for reply…' if self.model.count() else 'Finding models…') if busy else 'Conversation')
        self.history.setPlaceholderText('Send a message to start a conversation.' if self.model.count() else
                                        'Enter the port of a running local server and select Connect.')
        self.stop_btn.setVisible(busy)
        self.send_btn.setEnabled(not busy and self.model.count() > 0)

    def apply_action(self):
        if self.pending_action and self.assist.isChecked():
            action, self.pending_action = self.pending_action, None
            self.apply_btn.hide()
            self.history.appendPlainText('Lab · ' + self.agent.apply(action, self.observation))

    def clear(self):
        self.private = None
        self.library_sources = {}
        self.draft = self.attachment = self.plan = None
        self.review_btn.hide()
        self.pin_btn.setText('Pin current report')
        self.pin_btn.setToolTip('Pin the displayed report for independent exploration')
        self.pending_action = self.observation = None
        self.apply_btn.hide()
        self.messages.clear()
        self.history.clear()
        self.prompt.clear()
        self.controls()

    def discover(self):
        self.model.clear()
        self.start('models')

    def send(self):
        value = self.prompt.text().strip()
        if not value or not self.send_btn.isEnabled():
            return
        if self.background.isChecked():
            from .lab_agent import PrivateWorkspace
            if self.private is None:
                self.private = PrivateWorkspace()
                if self.agent.lab.pages.currentIndex() == 1 and self.agent.lab.run_button.isEnabled():
                    self.pin_report()
            self.private.begin()
            self.plan = None
            self.review_btn.hide()
        self.cancelled = False
        self.pending_action = None
        self.apply_btn.hide()
        self.history.message('You', value)
        self.prompt.clear()
        self.start('chat/completions', value)

    def start(self, endpoint, value=None):
        request = QNetworkRequest(QUrl(f'http://127.0.0.1:{self.port.value()}/v1/{endpoint}'))
        request.setAttribute(QNetworkRequest.RedirectPolicyAttribute, QNetworkRequest.ManualRedirectPolicy)
        # A non-streaming reasoning model may send no bytes until generation ends.
        request.setTransferTimeout(120000 if value is None else 0)
        key = os.getenv('MYLOCAL_LLM_API_KEY')
        if key and self.port.value() == 8000:
            request.setRawHeader(b'Authorization', ('Bearer '+key).encode())
        if value is None:
            self.reply = self.network.get(request)
        else:
            request.setHeader(QNetworkRequest.ContentTypeHeader, 'application/json')
            payload = dict(model=self.model.currentText(), stream=False,
                           messages=self.messages+[dict(role='user', content=value)])
            if self.assist.isChecked():
                from .lab_agent import INSTRUCTIONS, PRIVATE_INSTRUCTIONS, NATIVE_INSTRUCTIONS, QUERY_TOOL
                private = self.private if self.background.isChecked() else None
                self.observation = self.private_observation() if private else self.agent.observe()
                content = dict(question=value, observation=self.observation[0])
                instructions = INSTRUCTIONS
                if private:
                    instructions = PRIVATE_INSTRUCTIONS
                    if private.native:
                        instructions = NATIVE_INSTRUCTIONS
                        payload['tools'] = [QUERY_TOOL]
                    if not private.exchange:
                        content['previous_views'] = private.steps
                    if self.attachment:
                        content['prior_notebook_text_not_verified_evidence'] = self.attachment
                payload['messages'].insert(0, dict(role='system', content=instructions))
                payload['messages'][-1]['content'] = json.dumps(content)
                if private:
                    payload['messages'].extend(private.exchange)

            self.reply = self.network.post(request, json.dumps(payload).encode())
        self.controls()
        if value and self.private:
            self.state.setText(f'Exploring {self.private.current} · request {len(self.private.steps)+1}')
        # A closure capturing self can destroy the manager during reply deletion.
        self.pending_message = value
        self.reply.finished.connect(self.finished)

    @Slot()
    def finished(self):
        value, self.pending_message = self.pending_message, None
        reply, self.reply = self.reply, None
        reply.deleteLater()
        if value and self.cancelled:
            self.history.appendPlainText('Stopped.')
            self.controls()
            return
        try:
            status = reply.attribute(QNetworkRequest.HttpStatusCodeAttribute)
            if status != 200:
                if (value and self.private and self.private.native and not self.private.exchange
                        and status in (400, 422) and b'tool' in bytes(reply.readAll()).lower()):
                    self.private.native = False
                    self.history.appendPlainText('Server rejected tools · using JSON actions instead.')
                    self.start('chat/completions', value)
                    return
                raise ValueError(reply.errorString())
            body = json.loads(bytes(reply.readAll()))
            if value is None:
                ids = [item['id'] for item in body['data']]
                if not ids:
                    raise ValueError('No models available')
                self.model.addItems(ids)
                self.settings_btn.setChecked(False)
            else:
                choice = body['choices'][0]
                answer = choice['message'].get('content')
                finish = choice.get('finish_reason')
                calls = choice['message'].get('tool_calls')
                if calls and finish in ('tool_calls', 'stop', None):
                    if not self.private or not self.private.native:
                        raise ValueError('Unexpected tool call outside private exploration.')
                    self.private.accept_calls(calls)
                    self.advance_private(value)
                    return
                if finish not in (None, 'stop') or not isinstance(answer, str) or not answer.strip():
                    if isinstance(answer, str) and answer.strip():
                        self.history.appendPlainText(f'Partial response · {self.model.currentText()}\n{answer}\n')
                    usage = body.get('usage') or {}
                    reasoning = (usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
                    detail = f' · {reasoning} reasoning tokens' if reasoning is not None else ''
                    reason = 'server length limit' if finish == 'length' else (finish or 'no final text')
                    raise ValueError(f'Incomplete server answer ({reason}{detail}). No action taken.')
                if self.assist.isChecked():
                    from .lab_agent import proposal
                    raw = answer
                    try:
                        answer, self.pending_action = proposal(raw, self.observation[1], tools=self.private is not None)
                    except ValueError as exc:
                        if not self.private or str(exc) in self.private.rejected:
                            raise
                        self.private.rejected.add(str(exc))
                        self.history.appendPlainText(f'Lab rejected · {exc}')
                        self.private.exchange.append(dict(role='user', content=json.dumps(dict(error=str(exc), retry='Use lab_query or give a final answer.'))))
                        self.start('chat/completions', value)
                        return
                    if self.private and self.pending_action:
                        move, self.pending_action = self.pending_action, None
                        self.advance_private(value, move)
                        return
                    if self.pending_action:
                        self.history.appendPlainText('Proposed · ' + self.pending_action)
                        self.apply_btn.setText('Apply · ' + self.pending_action[:34])
                        self.apply_btn.setToolTip(self.pending_action)
                        self.apply_btn.show()
                if self.private:
                    from .lab_agent_notebook import draft
                    self.draft = draft(value, answer, raw, self.observation[0]['reports'], self.private.steps, self.model.currentText())
                    self.attachment = None
                    self.history.appendPlainText('Draft ready · Notebook → Save copy or Publish HTML')
                self.messages.extend([dict(role='user', content=value), dict(role='assistant', content=answer)])
                self.history.message(self.model.currentText(), answer, assistant=True)
        except (KeyError, IndexError, TypeError, ValueError) as error:
            self.history.appendPlainText(f'Request failed: {error}')
            self.prompt.setText(value or '')
        self.controls()
        if not self.private:
            self.prompt.setFocus()

    def private_observation(self):
        data, actions = self.private.observe()
        data = dict(data)
        actions = dict(actions)
        app_actions = ['library'] + [f'inspect {key}' for key in self.library_sources]
        app_actions += ['workspace ' + name for name in ('training', 'checkpoints', 'benchmarks')]
        current = self.private.current
        if current in self.private.sources:
            view = self.private.reports[current]
            if view['table']:
                app_actions.append('show table')
            if view['chart']:
                app_actions.append('show chart')
        actions.update({name: ('application', None) for name in app_actions})
        lab = self.agent.lab
        data['screen_workspace'] = lab.tabs.tabText(lab.tabs.currentIndex())
        visible = (lab.tabs.currentIndex() != 2 and lab.pages.currentIndex() == 1
                   and lab.workspace.currentIndex() == 0 and lab.path is not None)
        data['displayed_view'] = dict(workspace=data['screen_workspace'], ready=lab.run_button.isEnabled(),
                                      report=self.source_pin(lab.path) if visible else None,
                                      kind=lab.report.get('kind') if visible else None,
                                      study=lab.report.get('study') if visible else None,
                                      step=lab.report.get('step') if visible else None,
                                      table=lab.section.currentData() if visible else None,
                                      chart=lab.metric_picker.currentData() if visible else None)
        data['library_pins'] = {key: ref for key, path in self.library_sources.items()
                                if (ref := self.source_pin(path)) is not None}
        data['execution'] = dict(enabled=self.allow_execution.isChecked(), device='CPU only',
            modes=['snapshot', 'convolution'], seconds=self.run_seconds.value(), mib=self.run_mib.value(),
            input='samples benchmark IDs; at most 512 prediction positions per text',
            permission='User-controlled Allow bounded CPU measurements; readonly weights may be analyzed without modifying the checkpoint.')
        if lab.ram_path:
            data['loaded_checkpoint'] = dict(name=Path(lab.ram_source).name,
                                             step=lab.ram_state.get('step'),
                                             bytes=lab.ram_meta.get('bytes'), read_only=True)
        else:
            data['loaded_checkpoint'] = None
        data['available_actions'] = list(data['available_actions']) + app_actions
        return data, actions

    def workspace_action(self, command, question):
        lab = self.agent.lab
        if command == 'library':
            known = {path.resolve() for path in self.library_sources.values()}
            for i in range(lab.library.count()):
                path = Path(lab.library.item(i).data(Qt.UserRole)).resolve()
                if path not in known and len(self.library_sources) < 128:
                    self.library_sources[f'L{len(self.library_sources)+1}'] = path
                    known.add(path)
            self.query_worker = ReportQuery(self, command, question)
            self.query_worker.finished.connect(self.query_finished)
            self.controls()
            self.state.setText('Reading saved-report metadata…')
            self.query_worker.start()
            return
        if command.startswith('workspace '):
            lab.tabs.setCurrentIndex(('training', 'checkpoints', 'benchmarks').index(command.split()[1]))
            self.finish_private_query(command, question, dict(shown=command))
            return
        if not lab.run_button.isEnabled():
            self.finish_private_query(command, question, dict(error='Lab is busy; finish the current application task first.'))
            return
        if command.startswith('inspect '):
            path = self.library_sources[command.split()[1]]
            ref = self.source_pin(path)
            if ref:
                self.private.current = ref
                self.update_pins()
                self.finish_private_query(command, question, dict(pinned=ref, reused=True,
                    note='Reused the original frozen report and selection. Unpin it before rereading changed data.',
                    observation=self.private_observation()[0]))
                return
            if len(self.private.reports) >= 4:
                self.finish_private_query(command, question, dict(error='Four reports pinned. Release one reference before inspecting another source.',
                    recovery=['unpin '+ref for ref in self.private.reports]))
                return
        self.workspace_busy = True
        self.controls()
        if command.startswith('inspect '):
            from .model_gui import Reader
            path = self.library_sources[command.split()[1]]
            worker = self.query_worker = Reader(path, self)
            def inspected(prepared):
                self.query_worker = None
                self.workspace_busy = False
                if self.cancelled:
                    self.controls()
                    return
                report, _, sections, metrics = prepared
                try:
                    ref = self.private.pin(report, sections, metrics, next(iter(sections), None), metrics[0] if metrics else None,
                                           source=path)
                    self.update_pins()
                    result = dict(pinned=ref, reused=False, observation=self.private_observation()[0])
                except ValueError as exc:
                    result = dict(error=str(exc))
                self.finish_private_query(command, question, result)
            def failed(error):
                self.query_worker = None
                self.workspace_busy = False
                self.finish_private_query(command, question, dict(error=error))
            worker.ready.connect(inspected)
            worker.failed.connect(failed)
            worker.finished.connect(worker.deleteLater)
            worker.start()
            return
        view = self.private.reports[self.private.current]
        path = self.private.sources[self.private.current]
        def shown(_):
            self.workspace_busy = False
            if not self.cancelled:
                if command == 'show table':
                    lab.expand_chart(False)
                    index = lab.section.findData(view['table'])
                    if index < 0:
                        self.finish_private_query(command, question, dict(error='Selected table is no longer present in the displayed report.'))
                        return
                    lab.section.setCurrentIndex(index)
                else:
                    index = next((i for i in range(lab.metric_picker.count())
                                  if lab.metric_picker.itemData(i) == view['chart']), -1)
                    if index < 0:
                        self.finish_private_query(command, question, dict(error='Selected chart is no longer present in the displayed report.'))
                        return
                    lab.metric_picker.setCurrentIndex(index)
                    lab.expand_chart(True)
            self.finish_private_query(command, question, dict(shown=command, report=self.private.current,
                displayed_view=self.private_observation()[0]['displayed_view']))
        def failed(error):
            self.workspace_busy = False
            self.finish_private_query(command, question, dict(error=error))
        lab.load(path)
        lab.reader.ready.connect(shown)
        lab.reader.failed.connect(failed)

    def advance_private(self, question, move=None):
        from .lab_agent_tools import valid
        space = self.private
        while move or space.pending_calls:
            self.observation = self.private_observation()
            if not move:
                try:
                    move = space.next_action(self.observation[1])
                except ValueError as exc:
                    if str(exc) in space.rejected:
                        self.history.appendPlainText(f'Repeated invalid call · {exc}')
                        self.prompt.setText(question)
                        self.controls()
                        return
                    space.rejected.add(str(exc))
                    self.history.appendPlainText(f'Lab rejected · {exc}')
                    space.respond(dict(error=str(exc), retry='Correct the command syntax or give a final answer.'))
                    continue
            self.history.appendPlainText(f'Exploring · {space.current or "application"} → {move}')
            previous = next((s for s in space.steps if s.get('action') == move), None)
            if (previous and 'error' not in previous.get('result', {}) and valid(move)
                    and all(part in space.reports for part in move.split() if part.startswith('R') and part[1:].isdigit())
                    and move.split()[0] not in ('load', 'checkpoints', 'weights', 'weightstats', 'run')):
                self.history.appendPlainText('Reusing completed measurement · ' + move)
                result = dict(previous['result'], cached=True,
                              cache_note='Identical measurement already completed in this investigation; use this result rather than querying it again.')
                self.finish_private_query(move, question, result)
                return
            if self.observation[1].get(move, (None,))[0] == 'application':
                self.workspace_action(move, question)
                return
            if valid(move):
                if move.split()[0] == 'run' and not self.allow_execution.isChecked():
                    self.finish_private_query(move, question, dict(error='Fresh execution is available but not authorized. Enable Allow bounded CPU measurements and set the job limits, then retry run.'))
                    return
                self.query_worker = ReportQuery(self, move, question)
                self.query_worker.finished.connect(self.query_finished)
                self.controls()
                self.state.setText('Computing from pinned results…')
                self.query_worker.start()
                return
            space.navigate(self.observation, move)
            self.update_pins()
            if space.pending_calls:
                space.respond(self.private_observation()[0])
            move = None
        self.start('chat/completions', question)

    @Slot()
    def query_finished(self):
        worker, self.query_worker = self.query_worker, None
        command, question, result = worker.command, worker.question, worker.result
        worker.deleteLater()
        if self.cancelled or result is None:
            self.history.appendPlainText('Stopped.')
            self.controls()
            return
        if 'execution' in result:
            self.run_execution(command, question, result['execution'])
            return
        if command == 'library':
            for entry in result.get('library', []):
                source = self.library_sources.get(entry['id'])
                entry['pinned_as'] = self.source_pin(source)
        if 'load_checkpoint' in result:
            ref = result['load_checkpoint']
            if ref in self.private.reports:
                source = self.private.reports[ref]['report'].get('checkpoint')
            else:
                source = str(ROOT / 'checkpoints' / result['published_checkpoint'])
            if not source:
                result = {'error': 'Pinned report has no checkpoint source.'}
            else:
                self.workspace_busy = True
                self.controls()
                self.state.setText(f"Loading published {result['published_checkpoint']} as read-only RAM…")
                def loaded(path):
                    self.workspace_busy = False
                    loaded_result = dict(result, loaded=True,
                                         loaded_step=self.agent.lab.ram_state['step'],
                                         optimizer_state='not copied')
                    self.history.appendPlainText(f"RAM snapshot ready · {result['published_checkpoint']} · step {loaded_result['loaded_step']} · historical reports unchanged")
                    self.finish_private_query(command, question, loaded_result)
                def failed(error):
                    self.workspace_busy = False
                    self.finish_private_query(command, question, {'error': f'Checkpoint RAM load failed: {error}'})
                self.agent.lab.capture_ram(source, loaded, failed=failed)
                return
        if 'plan' in result:
            self.plan = result['plan']
            self.review_btn.show()
        if 'plot' in result:
            plot = result['plot']
            self.history.appendPlainText(f"Plot ready · {plot['y']} vs {plot['x']} · {len(plot['points'])}/{plot['total']} points · Publish HTML to view")
        else:
            summary = [f'{k}: {result[k]}' for k in ('error', 'unavailable', 'load_checkpoint', 'n', 'total', 'excluded', 'mean', 'pearson', 'p_value', 'split_row') if k in result]
            for key in ('groups', 'ranked', 'rows', 'tables'):
                if isinstance(result.get(key), list):
                    summary.append(f'{len(result[key])} {key}')
            if 'plan' in result:
                summary.append(result['plan']['study'] + ' study ready for review')
            if 'loaded_step' in result:
                summary.append(f"loaded read-only RAM at step {result['loaded_step']}")
            self.history.appendPlainText('Lab result · ' + (' · '.join(summary) or 'Recorded in notebook draft'))
        self.finish_private_query(command, question, result)

    def run_execution(self, command, question, job):
        lab = self.agent.lab
        try:
            if not self.allow_execution.isChecked():
                raise ValueError('Enable Allow bounded CPU measurements to authorize fresh analysis.')
            path, _, state, _ = lab._study_snapshot()
            if Path(job['arguments'][1]).resolve() != path or job['loaded_step'] != state['step']:
                raise ValueError('Loaded RAM snapshot changed during planning; retry run.')
            seconds, mib = self.run_seconds.value(), self.run_mib.value()
            available = next(int(line.split()[1]) // 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:'))
            minimum = (job['memory_estimate_bytes']['fp32_weights'] + 2**20-1)//2**20 + 512
            if mib < minimum:
                raise ValueError(f'Child cap {mib} MiB is below the FP32 model plus runtime allowance ({minimum} MiB). Increase the user-controlled cap.')
            if mib + 1024 > available:
                raise ValueError(f'Need the selected {mib} MiB child cap plus 1024 MiB reserve; {available} MiB currently available. Lower the cap or free RAM, keeping at least {minimum} MiB for this model.')
        except (ValueError, OSError, KeyError) as exc:
            self.finish_private_query(command, question, dict(error=str(exc), executed=False,
                estimated_mib=job.get('estimated_mib')))
            return
        self.execution_active = self.workspace_busy = True
        self.controls()
        self.state.setText(f"CPU measurement · {job['mode']} · step {job['loaded_step']} · {job['sample']}")
        self.history.appendPlainText(f"Running fresh CPU {job['mode']} · {job['sample']} · step {job['loaded_step']} · {seconds}s / {mib} MiB cap")
        if job['estimated_mib'] > mib:
            self.history.appendPlainText(f"Conservative estimate {job['estimated_mib']} MiB exceeds the selected hard cap; the bounded job may abort. The estimate is not a measured peak.")
        def completed(report_path, prepared, error):
            self.execution_active = self.workspace_busy = False
            if self.cancelled:
                self.controls()
                return
            if error:
                self.finish_private_query(command, question, dict(error=str(error)[-1800:], executed=False,
                    requested_step=job['loaded_step'], sample=job['sample']))
                return
            data, _, sections, metrics = prepared
            if data.get('step') != job['loaded_step']:
                self.finish_private_query(command, question, dict(error='Fresh report step does not match the requested RAM snapshot.', executed=False))
                return
            library_ref = next((key for key, value in self.library_sources.items()
                                if value.resolve() == report_path.resolve()), None)
            if library_ref is None:
                library_ref = f'L{len(self.library_sources)+1}'
                self.library_sources[library_ref] = report_path
            ref, pin_error = None, None
            try:
                ref = self.private.pin(data, sections, metrics, next(iter(sections), None),
                                       metrics[0] if metrics else None, source=report_path)
                self.update_pins()
            except ValueError as exc:
                pin_error = str(exc)
            from .lab_agent_reports import describe
            result = dict(executed=True, measured_step=data['step'], sample=job['sample'], report=ref,
                          library_entry=library_ref, provenance=describe(data),
                          observation=self.private_observation()[0],
                          limitation='Fresh CPU teacher-forced measurements on this short sample only; not long-context retrieval accuracy.')
            if pin_error:
                result.update(pin_note=pin_error, recovery=['unpin '+key for key in self.private.reports],
                              next_action='inspect '+library_ref)
            self.history.appendPlainText(f"Fresh report ready · step {data['step']} · {ref or library_ref}")
            self.finish_private_query(command, question, result)
        lab.follow.setChecked(False)
        lab.start_analysis(job['arguments'], limits=(seconds, mib), completed=completed)

    def finish_private_query(self, command, question, result):
        if self.cancelled:
            self.history.appendPlainText('Stopped.')
            self.controls()
            return
        from .lab_agent_tools import valid
        if valid(command):
            self.private.record_result(command, result)
        else:
            self.private.steps.append(dict(action=command, result=result))
        if self.private.pending_calls:
            self.private.respond(result)
        elif self.private.exchange:
            self.private.exchange.append(dict(role='user', content=json.dumps(self.private.steps[-1])))
        self.advance_private(question)

    def stop(self):
        self.cancelled = True
        if self.execution_active and self.agent and self.agent.lab.process:
            self.agent.lab.stop()
        if self.workspace_busy and self.agent and self.agent.lab.ram_worker:
            self.agent.lab.release_ram()
        if self.query_worker is not None:
            self.cancelled = True
            self.query_worker.requestInterruption()
        if self.reply is not None:
            self.cancelled = True
            self.reply.abort()


class BenchmarkDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle('Plan benchmark')

        form = QFormLayout(self)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        form.addRow(caption('Benchmark setup', 'section'))
        form.addRow(caption('Preview inputs before confirming a CPU run.'))
        self.kind = QComboBox()
        self.kind.addItems(['Generation prompts', 'Checkpoint suite'])
        form.addRow('&Evaluation', self.kind)
        self.checkpoint = QLineEdit()
        self.suite = QLineEdit()
        for field_name, edit in [('Checkpoint', self.checkpoint), ('Definition', self.suite)]:
            row = QHBoxLayout()
            row.addWidget(edit)
            row.addWidget(action('Browse', lambda checked=False, field=edit: self.browse(field)))
            field_label = QLabel('&' + field_name)
            field_label.setBuddy(edit)
            form.addRow(field_label, row)
        self.ids = QLineEdit()
        self.ids.setPlaceholderText('Comma-separated IDs · blank selects all')
        self.tokens = QSpinBox()
        self.tokens.setRange(1, 4096)
        self.tokens.setValue(64)
        self.seeds = QLineEdit('42')
        form.addRow('Selected &IDs', self.ids)
        form.addRow('Max new tokens', self.tokens)
        form.addRow('&Seeds (comma-separated)', self.seeds)
        self.confirm = QCheckBox('I trust this benchmark definition')
        form.addRow(self.confirm)
        self.suite.textChanged.connect(lambda: self.confirm.setChecked(False))
        if parent.ram_path:
            self.checkpoint.setText(str(parent.ram_path))
        self.error = QLabel()
        self.error.setWordWrap(True)
        form.addRow(self.error)
        controls = QDialogButtonBox(QDialogButtonBox.Cancel)
        controls.rejected.connect(self.reject)
        controls.addButton(action('Preview plan', self.submit, True), QDialogButtonBox.AcceptRole)
        form.addRow(controls)
        self.kind.currentIndexChanged.connect(self.defaults)
        self.defaults(0)
        self.resize(600, self.sizeHint().height())

    def browse(self, edit):
        if edit is self.suite:
            path = QFileDialog.getOpenFileName(self, 'Definition', str(ROOT/'benchmarks'), 'JSON (*.json)')[0]
        else:
            path = QFileDialog.getExistingDirectory(self, 'Checkpoint', str(ROOT))
        if path:
            edit.setText(path)

    def defaults(self, index):
        self.suite.setText('' if index else str(ROOT/'benchmarks/generation_prompts_v1.json'))
        self.ids.clear()
        self.tokens.setEnabled(not index)
        self.seeds.setEnabled(not index)

    def submit(self):
        if not self.confirm.isChecked() or not self.checkpoint.text() or not self.suite.text():
            self.error.setText('Choose both paths and confirm you trust the benchmark definition.')
            return
        legacy = bool(self.kind.currentIndex())
        try:
            seeds = [] if legacy else [int(s) for s in self.seeds.text().split(',')]
        except ValueError:
            self.error.setText('Use comma-separated integer seeds.')
            return
        self.options = dict(action='plan', legacy=legacy, checkpoint=self.checkpoint.text(),
                            suite=self.suite.text(), seeds=seeds, tokens=self.tokens.value(),
                            ids=[s.strip() for s in self.ids.text().split(',') if s.strip()],
                            output=str(RESULTS/'model_lab'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
        self.accept()


class Benchmarks(QWidget):
    def __init__(self):
        super().__init__()
        self.process = None
        self.ram_path = None
        self.groups = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        title = QLabel('Benchmarks')
        title.setObjectName('title')
        top.addWidget(title, 1)
        self.browse_btn = action('Open results…', self.browse)
        self.plan_btn = action('New benchmark', self.plan, True)
        self.cancel = action('Cancel', self.stop)
        self.cancel.hide()
        for widget in (self.browse_btn, self.plan_btn, self.cancel):
            top.addWidget(widget)
        layout.addLayout(top)
        self.runs = QComboBox()
        self.runs.addItem('Select saved results…')
        from .model_d_history import HISTORY, SUITES
        unified = HISTORY.is_file()
        if unified:
            self.runs.addItem('model_D', str(HISTORY))
        for root in (RESULTS, RESULTS/'model_lab'):
            for path in sorted(set(p.parent for pattern in ('*/metrics.csv', '*/manifest.json') for p in root.glob(pattern))):
                if unified and root == RESULTS and path.name in SUITES:
                    continue
                if (path/'metrics.csv').exists() or (path/'results.jsonl').exists():
                    self.runs.addItem(str(path.relative_to(RESULTS)), str(path))
        self.runs.activated.connect(self.open_run)
        filters = panel(layout)
        flexible(self.runs)
        source = QHBoxLayout()
        source.addWidget(caption('Saved &run', 'section', self.runs))
        source.addWidget(self.runs, 1)
        filters.addLayout(source)
        self.status = caption('Open a folder with metrics.csv or a generation run. Reviewing results loads no model.')
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        filters.addWidget(self.status)
        options = QHBoxLayout()
        self.group = QComboBox()
        self.measure = QComboBox()
        self.group.currentIndexChanged.connect(self.select_group)
        self.measure.currentIndexChanged.connect(self.draw)
        for name, combo in (('&Group', self.group), ('&Metric', self.measure)):
            flexible(combo)
            combo.setEnabled(False)
            combo.setPlaceholderText('No results')
            options.addWidget(caption(name, buddy=combo))
            options.addWidget(combo, 1)
        filters.addLayout(options)
        self.measure_note = caption('', 'hint')
        self.measure_note.setWordWrap(True)
        filters.addWidget(self.measure_note)
        self.empty = caption('Choose a saved run, open results or preview a new benchmark.', 'section')
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setWordWrap(True)
        layout.addWidget(self.empty, 1)
        splitter = self.splitter = QSplitter(Qt.Vertical)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(8)
        splitter.hide()
        chart = panel(splitter)
        self.trace = Trace()
        header = QHBoxLayout()
        self.points = caption('', 'section')
        header.addWidget(self.points, 1)
        if hasattr(self.trace, 'rowPicked'):
            self.trace.rowPicked.connect(self.pick_row)
            hint = caption('Click a point to inspect its row')
            hint.setWordWrap(True)
            header.addWidget(hint)
        if hasattr(self.trace, 'reset_zoom'):
            reset = action('Reset zoom', self.trace.reset_zoom)
            reset.setToolTip('Reset zoom (Ctrl+0)')
            shortcut(self, 'Ctrl+0', reset.click)
            header.addWidget(reset)
        chart.addLayout(header)
        chart.addWidget(self.trace, 1)
        results = panel(splitter)
        self.table = QTableView()
        self.row_count = caption('&Results', 'section', self.table)
        results.addWidget(self.row_count)
        results.addWidget(self.table, 1)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setTabKeyNavigation(False)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setPlaceholderText('Select a row to inspect scores or generated text.')
        inspector = panel(splitter)
        self.detail_title = caption('Row &details', 'section', self.detail)
        inspector.addWidget(self.detail_title)
        inspector.addWidget(self.detail, 1)
        splitter.setSizes([300, 230, 150])
        layout.addWidget(splitter, 1)

    def open_run(self, index):
        if self.runs.itemData(index):
            self.start(dict(action='read', output=self.runs.itemData(index)))

    def browse(self):
        root = QFileDialog.getExistingDirectory(self, 'Benchmark result directory', str(RESULTS))
        if root:
            self.start(dict(action='read', output=root))

    def plan(self):
        dialog = BenchmarkDialog(self)
        if dialog.exec():
            self.start(dialog.options)
        dialog.deleteLater()

    def start(self, options):
        if self.process:
            return
        if options['action'] == 'plan':
            self.prepare_checkpoint(options['checkpoint'], lambda path: self.start_worker(dict(options, checkpoint=str(path))))
            return
        self.start_worker(options)

    def start_worker(self, options):
        self.request = options
        self.result = None
        self.cancelled = False
        self.status.setText({'read':'Reading results…', 'plan':'Validating inputs without loading weights…',
                             'run':'Running on CPU…'}[options['action']])
        for widget in (self.runs, self.browse_btn, self.plan_btn):
            widget.setEnabled(False)
        self.cancel.show()
        proc = self.process = QProcess(self)
        proc.setWorkingDirectory(str(ROOT))
        env = QProcessEnvironment.systemEnvironment()
        for key, value in [('MINI_LLM_BACKEND', 'numpy'), ('OPENBLAS_NUM_THREADS', '2'), ('OMP_NUM_THREADS', '1')]:
            env.insert(key, value)
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(self.receive)
        proc.finished.connect(self.done)
        proc.errorOccurred.connect(self.failed)
        proc.start(sys.executable, ['-B', '-m', 'devtools.diagnostics.lab_benchmark'])
        proc.write(json.dumps(options).encode())
        proc.closeWriteChannel()

    def receive(self):
        while self.process.canReadLine():
            message = json.loads(bytes(self.process.readLine()))
            if 'progress' in message:
                i, n = message['progress']
                self.status.setText(f'CPU generation  ·  {i} / {n} samples saved')
            else:
                self.result = message['result']

    def failed(self, error):
        if error == QProcess.FailedToStart:
            self.done(1)

    def done(self, code, *_):
        self.receive()
        proc, self.process = self.process, None
        proc.deleteLater()
        for widget in (self.runs, self.browse_btn, self.plan_btn):
            widget.setEnabled(True)
        self.cancel.hide()
        if self.cancelled:
            self.status.setText('Cancelled. Any partial output has been preserved.')
        elif code or self.result is None:
            reason = bytes(proc.readAllStandardError()).decode(errors='replace').strip()
            self.status.setText(reason.splitlines()[-1][:400] if reason else proc.errorString())
        elif self.request['action'] == 'plan':
            count = self.result.get('expected', 'Suite-defined')
            prompt = QMessageBox(QMessageBox.Question, 'Confirm benchmark',
                f'Run on CPU?  Samples: {count}\n{self.request["suite"]}\n\nOutput: {self.request["output"]}',
                QMessageBox.Yes | QMessageBox.No, self)
            prompt.setDefaultButton(QMessageBox.No)
            prompt.setDetailedText(json.dumps(self.result, indent=2))
            self.status.setText('Plan validated. No weights loaded.')
            if prompt.exec() == QMessageBox.Yes:
                self.start(dict(self.request, action='run', preview=self.result))
        else:
            root = self.request['output']
            if self.runs.findData(root) < 0:
                self.runs.addItem(Path(root).name, root)
            self.runs.setCurrentIndex(self.runs.findData(root))
            self.status.setText(self.result['summary'])
            self.groups = self.result['groups']
            self.group.clear()
            self.group.addItems(list(self.groups))
            if self.groups:
                self.group.setCurrentIndex(0)
            else:
                self.select_group()

    def select_group(self):
        self.rows = self.groups.get(self.group.currentText(), [])
        self.detail.clear()
        old = self.table.model()
        self.table.setModel(Records(self.rows, self.table, section='benchmark'))
        if old is not None:
            old.deleteLater()
        self.table.selectionModel().currentRowChanged.connect(self.selected)
        self.table.horizontalHeader().setResizeContentsPrecision(30)
        self.table.resizeColumnsToContents()
        for col in range(self.table.model().columnCount()):
            self.table.setColumnWidth(col, min(280, self.table.columnWidth(col)))
        self.group.setEnabled(bool(self.groups))
        self.splitter.setVisible(bool(self.rows))
        self.empty.setVisible(not self.rows)
        self.empty.setText('No rows in this group. Choose another group.' if self.groups else
                           'No results found. Open another run or preview a new benchmark.')
        self.row_count.setText(f'&Results · {len(self.rows):,} rows')
        self.measure.clear()
        fields = dict.fromkeys(k for row in self.rows for k,v in row.items()
                               if isinstance(v, (int,float)) and k not in ('step','seed','supervised_tokens_total'))
        self.measure.setEnabled(bool(fields))
        self.measure.setPlaceholderText('No numeric metrics')
        for key in fields:
            self.measure.addItem(label(key), key)
        if fields:
            self.measure.setCurrentIndex(0)
        if not fields:
            self.trace.set_series([], '')
            self.points.setText('No numeric metrics to plot')
            self.trace.hide()
        if self.rows:
            self.table.selectRow(0)

    def draw(self):
        key = self.measure.currentData()
        self.measure_note.setText(note('benchmark', key) or note('benchmark'))
        if key is None:
            return
        self.trace.set_series(self.rows, key)
        count = len(self.trace.ys)
        self.trace.setVisible(bool(count))
        self.points.setText(f'{count:,} plotted' if count else 'No finite values to plot')

    def pick_row(self, index):
        model = self.table.model()
        if model is not None and 0 <= index < model.rowCount():
            self.table.selectRow(index)
            self.table.scrollTo(model.index(index, 0), QAbstractItemView.PositionAtCenter)
            self.table.setFocus()

    def selected(self, current, _):
        if current.isValid():
            self.detail_title.setText(f'Row &details · {current.row() + 1:,} of {len(self.rows):,}')
            row = self.rows[current.row()]
            self.detail.setPlainText(row.get('text') or json.dumps(row, indent=2))

    def stop(self):
        if self.process:
            self.cancelled = True
            self.process.kill()
