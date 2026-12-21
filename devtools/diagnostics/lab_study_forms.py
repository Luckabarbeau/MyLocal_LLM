"""Qt configuration for frozen studies; execution belongs to the CLI workers."""
from PySide6.QtWidgets import QCheckBox, QComboBox, QLabel, QLineEdit, QPlainTextEdit, QSpinBox

from .lab_samples import DEFAULT_EXAMPLES, examples

from .lab_studies import DEFAULTS, STUDIES


def numbers(form, specs):
    controls = {}
    for key, title, default, minimum, maximum in specs:
        box = QSpinBox()
        box.setRange(minimum, maximum)
        box.setValue(default)
        form.addRow(title, box)
        controls[key] = box
    return controls


class AnalysisInput:
    """Select exactly one teacher-forced document or a batch of token IDs."""
    def __init__(self, form, field, *, optional=False):
        self.form = form
        self.choice = QComboBox()
        self.choice.setAccessibleName('Analysis sample')
        self.choice.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.choice.setMinimumContentsLength(20)
        if optional:
            self.choice.addItem('Weights only · no text evaluation', None)
        self.records = examples()
        for key, row in self.records.items():
            topic = row['topic'].replace('_', ' ').title()
            length = row['length']
            self.choice.addItem(f"{topic} · {length}" + (' · recommended' if key == DEFAULT_EXAMPLES['checkpoint'] and optional else ''), key)
        self.choice.addItem('My own text or token file…', 'file')
        form.addRow('Analysis sample', self.choice)
        self.help = QLabel('A sample (probe) is text the model reads so you can inspect its internal activity. '
                           'Prediction scores use the next token in that text. No training or generation.')
        self.help.setWordWrap(True)
        self.help.setObjectName('hint')
        form.addRow(self.help)
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setAccessibleName('Exact benchmark text')
        self.preview.setFixedHeight(96)
        form.addRow('Benchmark text', self.preview)
        self.file = field(form, 'Custom input', 'Text or token IDs (*.txt *.npy)', 'UTF-8 .txt or integer .npy [batch, length]')
        self.custom = False
        self.recommend('checkpoint' if optional else 'convolution')
        self.choice.currentIndexChanged.connect(self.selected)
        self.visible = True
        self.file.textChanged.connect(self.use_file)
        self.choice.currentIndexChanged.connect(self.update)
        self.update()

    def selected(self):
        self.custom = True

    def recommend(self, name):
        if not self.custom and name in DEFAULT_EXAMPLES:
            self.choice.setCurrentIndex(self.choice.findData(DEFAULT_EXAMPLES[name]))
            self.custom = False

    def use_file(self, path):
        if path:
            self.choice.setCurrentIndex(self.choice.findData('file'))

    def set_visible(self, visible):
        self.visible = visible
        self.update()

    def update(self):
        key = self.choice.currentData()
        self.form.setRowVisible(self.choice, self.visible)
        self.form.setRowVisible(self.help, self.visible)
        self.form.setRowVisible(self.preview, self.visible and key in self.records)
        self.form.setRowVisible(self.file.property('form_row'), self.visible and key == 'file')
        if key in self.records:
            self.preview.setPlainText(self.records[key]['prompt'])
            self.preview.setToolTip(f'Generation benchmark v1 · {key} · tokenized with the selected checkpoint')

    def arguments(self):
        key = self.choice.currentData()
        if not self.visible or key is None:
            return []
        if key != 'file':
            return ['--example', key]
        path = self.file.text().strip()
        if not path:
            raise ValueError('Choose a benchmark example or a .txt / .npy input file.')
        return ['--tokens' if path.lower().endswith('.npy') else '--text', path]


class StudyForm:
    def __init__(self, form, field):
        self.form = form
        self.kind = QComboBox()
        for key, (title, _, _) in STUDIES.items():
            self.kind.addItem(title, key)
        form.addRow('Study', self.kind)
        self.notes = QLabel()
        self.notes.setWordWrap(True)
        form.addRow(self.notes)
        self.root = field(form, 'Checkpoint', None, 'Loaded into private read-only RAM')
        self.sample = AnalysisInput(form, field)
        self.probe = self.sample.file
        self.baseline = field(form, 'Baseline checkpoint', None, 'Optional, identical architecture and tokenizer')
        self.comparison = field(form, 'Second dataset', 'Token IDs (*.npy)')
        self.params = numbers(form, [(key, key.replace('_', ' ').capitalize(), DEFAULTS[key],
                                      int(key in ('lag', 'top_k')), 2147483647) for key in DEFAULTS])
        self.params['position'].setValue(1)
        self.kind.currentIndexChanged.connect(self.update)
        self.update()

    def update(self):
        name = self.kind.currentData()
        _, keys, notes = STUDIES[name]
        self.notes.setText(notes)
        for key, widget in self.params.items():
            self.form.setRowVisible(widget, key in keys)
        self.sample.recommend(name)
        self.sample.set_visible(name != 'meaning')
        for widget, enabled in ((self.baseline, name == 'geometry'),
                                (self.comparison, name in ('causal', 'mechanisms'))):
            self.form.setRowVisible(widget.property('form_row'), enabled)
        self.comparison.setPlaceholderText('Auto for examples; otherwise independent IDs' if name == 'mechanisms'
                                           else 'Auto for examples; optional aligned donor IDs')

    def arguments(self):
        name = self.kind.currentData()
        if not self.root.text():
            raise ValueError('Select a checkpoint to load into RAM.')
        args = ['snapshot', self.root.text(), '--frozen', '--manifest', '--study', name]
        args.extend(self.sample.arguments())
        if name == 'geometry' and self.baseline.text():
            args.extend(['--baseline', self.baseline.text()])
        if name == 'mechanisms' and not self.comparison.text() and '--example' not in args:
            raise ValueError('Select an independent validation dataset.')
        if name in ('causal', 'mechanisms') and self.comparison.text():
            args.extend(['--comparison', self.comparison.text()])
        if name == 'convolution' and self.params['position'].value() < self.params['lag'].value():
            raise ValueError('Position must be at least the selected lag.')
        for key in STUDIES[name][1]:
            args.extend(['--'+key.replace('_', '-'), str(self.params[key].value())])
        return args


class StreamForm:
    def __init__(self, form, field):
        self.root = field(form, 'Checkpoint', None, 'Loaded into private read-only RAM')
        self.sample = QComboBox()
        for key, label in [('auto', 'Automatic'), ('natural', 'Natural text'),
                           ('retrieval', 'Retrieval'), ('synthetic', 'Synthetic'), ('custom', 'My token file…')]:
            self.sample.addItem(label, key)
        form.addRow('Stream sample', self.sample)
        hint = QLabel('Automatic uses Natural Long Context v2 when compatible, otherwise synthetic recall. '
                      'Retrieval uses a controlled archive fact. Capture measures hidden states, not answer accuracy.')
        hint.setWordWrap(True)
        hint.setObjectName('hint')
        form.addRow(hint)
        self.tokens = field(form, 'One sequence', 'Token IDs (*.npy)')
        row = self.tokens.property('form_row')
        form.setRowVisible(row, False)
        self.sample.currentIndexChanged.connect(lambda: form.setRowVisible(row, self.sample.currentData() == 'custom'))
        self.tokens.textChanged.connect(lambda path: path and self.sample.setCurrentIndex(self.sample.findData('custom')))
        self.device = QLineEdit('cpu')
        self.device.setPlaceholderText('cpu or cuda:N')
        form.addRow('Device', self.device)
        self.params = numbers(form, [
            ('max-tokens', 'Token limit', 65536, 1, 65536), ('chunk-size', 'Tokens per chunk', 256, 1, 65536),
            ('ram-mib', 'RAM MiB · sampled', 16384, 1, 1048576), ('gpu-mib', 'GPU pool MiB', 0, 0, 1048576),
            ('output-mib', 'Disk MiB', 512, 1, 1048576), ('seconds', 'Time limit (s)', 14400, 1, 604800)])
        self.approved = QCheckBox('I verified the selected GPU is idle and approve its use')
        form.addRow(self.approved)

    def arguments(self):
        device = self.device.text().strip()
        sample = self.sample.currentData()
        if not self.root.text() or (sample == 'custom' and not self.tokens.text().strip()):
            raise ValueError('Select a checkpoint and a token file.')
        gpu = self.params['gpu-mib'].value()
        if device == 'cpu':
            if gpu:
                raise ValueError('Set GPU pool MiB to zero for CPU.')
        elif not (device.startswith('cuda:') and device[5:].isdecimal() and gpu and self.approved.isChecked()):
            raise ValueError('Use cpu or approve an idle cuda:N device with a positive GPU budget.')
        if self.params['chunk-size'].value() > self.params['max-tokens'].value():
            raise ValueError('Chunk size exceeds the token limit.')
        source = ['--tokens', self.tokens.text().strip()] if sample == 'custom' else ['--sample', sample]
        args = ['stream', self.root.text(), '--frozen', *source, '--device', device]
        for key, widget in self.params.items():
            args.extend(['--'+key, str(widget.value())])
        return args
