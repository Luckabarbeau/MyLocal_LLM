"""Presentation-only controls for the local server. Never interpret model HTML or load resources."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import (QColor, QFont, QTextBlockFormat, QTextCharFormat, QTextCursor,
                           QTextDocument, QTextDocumentFragment)
from PySide6.QtWidgets import (QApplication, QDialog, QHBoxLayout, QPlainTextEdit,
                               QPushButton, QTextBrowser, QVBoxLayout)


class Composer(QPlainTextEdit):
    returnPressed = Signal()

    def __init__(self):
        super().__init__()
        self.setTabChangesFocus(True)
        self.setAccessibleName('Message · Enter to send, Shift+Enter for a new line')
        self.setFixedHeight(68)
        self.blockCountChanged.connect(self.adjust_height)
        self.setToolTip('Enter or Ctrl+Enter to send · Shift+Enter for a new line')

    def adjust_height(self, lines):
        self.setFixedHeight(min(120, 68 + max(0, lines-2)*self.fontMetrics().lineSpacing()))

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not event.modifiers() & Qt.ShiftModifier:
            self.returnPressed.emit()
            return
        super().keyPressEvent(event)

    def text(self):
        return self.toPlainText()

    def setText(self, value):
        self.setPlainText(value)
        self.moveCursor(QTextCursor.End)


class Transcript(QTextBrowser):
    def __init__(self):
        super().__init__()
        self.setOpenLinks(False)
        self.setOpenExternalLinks(False)
        self.setAccessibleName('Server conversation')
        self.setStyleSheet('QTextBrowser {background:white; color:#183249; border:1px solid #d7e3eb;'
                           'border-radius:9px; padding:7px; selection-background-color:#00766a; selection-color:white;}')
        self.setMinimumHeight(105)
        self.document().setDocumentMargin(5)
        self.answer_start = None
        self.verticalScrollBar().actionTriggered.connect(self.release_anchor)

    def release_anchor(self):
        self.answer_start = None

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.align_answer()

    def align_answer(self):
        if self.answer_start is not None and self.answer_start < self.document().characterCount():
            anchor = QTextCursor(self.document())
            anchor.setPosition(self.answer_start)
            bar = self.verticalScrollBar()
            bar.setValue(bar.value() + self.cursorRect(anchor).top() - 8)

    def loadResource(self, kind, url):
        return None

    def _line(self, cursor, value, color, *, heading=False, small=False):
        block = QTextBlockFormat()
        block.setTopMargin(12 if heading else 5)
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color))
        fmt.setFontWeight(QFont.DemiBold if heading else QFont.Normal)
        if small:
            fmt.setFontPointSize(9)
        if not self.document().isEmpty():
            cursor.insertBlock(block, fmt)
        else:
            cursor.setBlockFormat(block)
            cursor.setCharFormat(fmt)
        cursor.insertText(value, fmt)

    def appendPlainText(self, text):
        self.release_anchor()
        cursor = QTextCursor(self.document())
        cursor.movePosition(QTextCursor.End)
        warning = text.startswith(('Request failed', 'Lab rejected', 'Repeated invalid', 'Partial response'))
        self._line(cursor, text, '#984812' if warning else '#49647c', small=True)
        self.setTextCursor(cursor)
        self.ensureCursorVisible()

    def message(self, author, body, *, assistant=False):
        cursor = QTextCursor(self.document())
        cursor.movePosition(QTextCursor.End)
        self._line(cursor, author, '#00766a' if assistant else '#34599b', heading=True)
        position = cursor.block().position()
        self._line(cursor, '', '#172f46')
        if assistant:
            # Parse each answer separately so formatting cannot affect earlier turns.
            doc = QTextDocument()
            doc.setDefaultFont(self.font())
            doc.setMarkdown(body, QTextDocument.MarkdownDialectGitHub | QTextDocument.MarkdownNoHTML)
            cursor.insertFragment(QTextDocumentFragment(doc))
        else:
            cursor.insertText(body)
        cursor.setPosition(position)
        self.setTextCursor(cursor)
        self.ensureCursorVisible()
        self.answer_start = position if assistant else None
        self.align_answer()


def read_answer(parent, model, answer):
    reader = QDialog(parent)
    reader.setWindowTitle('Answer · ' + model)
    screen = parent.screen().availableGeometry()
    reader.resize(min(890, int(screen.width()*.9)), min(780, int(screen.height()*.85)))
    layout = QVBoxLayout(reader)
    view = Transcript()
    view.message(model, answer, assistant=True)
    layout.addWidget(view, 1)
    controls = QHBoxLayout()
    for label, callback in [('Zoom out', view.zoomOut), ('Zoom in', view.zoomIn),
                            ('Copy original', lambda: QApplication.clipboard().setText(answer)), ('Close', reader.accept)]:
        button = QPushButton(label)
        button.clicked.connect(lambda checked=False, fn=callback: fn())
        controls.addWidget(button)
    layout.addLayout(controls)
    reader.exec()
    reader.deleteLater()
