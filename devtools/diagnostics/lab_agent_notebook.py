"""Explicit user review of private-agent drafts, evidence and study proposals."""
from datetime import datetime, timezone
import json

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel,
                               QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout)

from .lab_agent_publication import publish, read_entries, save_entry


def draft(question, answer, raw, reports, steps, model):
    try:
        obj = json.loads(raw.strip().removeprefix('```json').removesuffix('```'))
    except ValueError:
        obj = {}
    plan = next((s['result']['plan'] for s in reversed(steps) if 'plan' in s.get('result', {})), {})
    entry = dict(question=question, answer=answer, reports=reports, steps=list(steps),
                 created_utc=datetime.now(timezone.utc).isoformat(), model=model)
    for key in ('hypothesis', 'controls', 'unresolved'):
        value = obj.get(key) if isinstance(obj, dict) else None
        entry[key] = value[:4000] if isinstance(value, str) and value.strip() else plan.get(key, '')
    return entry


class Notebook(QDialog):
    def __init__(self, chat, directory):
        super().__init__(chat)
        self.chat = chat
        self.directory = directory
        self.setWindowTitle('Research notebook · local drafts and evidence')
        self.resize(800, 720)
        layout = QVBoxLayout(self)
        self.picker = QComboBox()
        layout.addWidget(self.picker)
        self.saved = read_entries(directory)
        self.entries = ([chat.draft] if chat.draft else []) + self.saved
        for entry in self.entries:
            title = 'Latest draft' if entry is chat.draft else str(entry.get('created_utc', 'Saved'))[:19]
            self.picker.addItem(title + ' · ' + str(entry.get('question', ''))[:75])
        self.info = QLabel()
        self.info.setTextFormat(Qt.PlainText)
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        form = QFormLayout()
        self.fields = {}
        for key in ('hypothesis', 'controls', 'answer', 'unresolved'):
            edit = QPlainTextEdit()
            edit.setMaximumHeight(130 if key == 'answer' else 62)
            self.fields[key] = edit
            form.addRow('Interpretation' if key == 'answer' else key.title(), edit)
        layout.addLayout(form)
        layout.addWidget(QLabel('Recorded observations and queries · read-only'))
        self.evidence = QPlainTextEdit()
        self.evidence.setReadOnly(True)
        layout.addWidget(self.evidence, 1)
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        for title, slot in [('Save copy', self.save), ('Publish HTML', self.export),
                            ('Publish saved entries', self.collection), ('Use in next question', self.attach)]:
            btn = QPushButton(title)
            btn.clicked.connect(slot)
            btn.setEnabled(bool(self.saved if slot == self.collection else self.entries))
            buttons.addWidget(btn)
        self.picker.currentIndexChanged.connect(self.select)
        self.select(self.picker.currentIndex())

    def select(self, index):
        if index < 0:
            self.info.setText('Ask a question in private exploration to create a draft. Save a copy before asking another question.')
            return
        entry = self.entries[index]
        self.info.setText(str(entry.get('question', '')) + '\nSave a copy before changing entries. Only “Use in next question” shares these notes.')
        for key, edit in self.fields.items():
            edit.setPlainText(str(entry.get(key, '')))
        self.evidence.setPlainText(json.dumps({k: entry.get(k) for k in ('model', 'reports', 'steps')}, indent=2, ensure_ascii=False))

    def edited(self):
        return dict(self.entries[self.picker.currentIndex()], **{k: e.toPlainText() for k,e in self.fields.items()})

    def save(self):
        try:
            path = save_entry(self.directory, self.edited())
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, 'Save failed', str(exc))
            return
        self.chat.history.appendPlainText(f'Notebook saved · {path}')
        self.accept()

    def export(self):
        self.write_report([self.edited()])

    def collection(self):
        self.write_report(list(reversed(self.saved)))

    def write_report(self, entries):
        try:
            path = publish(self.directory, entries)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, 'Publication failed', str(exc))
            return
        self.chat.history.appendPlainText(f'Scientific report · {path}')
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))

    def attach(self):
        entry = self.edited()
        self.chat.attachment = {k: str(entry.get(k,''))[:1200] for k in ('question','hypothesis','controls','answer','unresolved')}
        self.chat.history.appendPlainText('Notebook text attached to next question · Clear to remove before sending.')
        self.accept()
