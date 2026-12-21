"""Native, read-only table and chart views for Model Lab reports."""
from bisect import bisect_left
import math

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget


LABELS = {'ce': 'Cross-entropy', 'train_loss': 'Training CE', 'val_loss': 'Validation CE',
          'lr': 'Learning rate', 'grad_norm': 'Gradient norm', 'steps_per_sec': 'Steps / sec',
          'tokens_per_second': 'Targets / sec', 'supervised_tokens_total': 'Supervised targets',
          'supervised_tokens_step': 'Targets / step', 'delta_ce': 'Δ CE', 'memory_samples': 'GPU memory',
          'top1_changed': 'Top-1 changed', 'centered_pr': 'Centered PR', 'token_sha256': 'Token SHA-256'}


def label(key):
    return LABELS.get(key, key.replace('_', ' ').capitalize())


def display(value):
    if value is None:
        return '—'
    if isinstance(value, float):
        return f'{value:,.6g}'
    if type(value) is int:
        return f'{value:,}'
    return str(value)


class Records(QAbstractTableModel):
    """Keep the original numeric values for sorting, even on long training logs."""
    def __init__(self, rows, parent=None, *, heatmap=False):
        super().__init__(parent)
        self.rows = rows
        self.scale = max((v for row in rows for k, v in row.items() if k.startswith('token_')), default=0) if heatmap else None
        self.keys = list(dict.fromkeys(k for row in rows for k in row))

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.keys)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            if self.scale is not None and section == 0:
                return f'RMS · 0 to {self.scale:.4g}'
            return label(self.keys[section])

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        value = self.rows[index.row()].get(self.keys[index.column()])
        if self.scale is not None and index.column() and value is not None:
            if role == Qt.BackgroundRole:
                return QColor.fromRgbF(0.96-0.72*value/(self.scale or 1), 0.94, 0.94-0.26*value/(self.scale or 1))
            if role == Qt.ForegroundRole:
                return QColor('#123144')
        if role == Qt.DisplayRole:
            return display(value)
        if role == Qt.ToolTipRole and value is not None:
            return str(value)
        if role == Qt.UserRole:
            return value if isinstance(value, (int, float)) else str(value or '')
        if role == Qt.TextAlignmentRole and isinstance(value, (int, float)):
            return Qt.AlignRight | Qt.AlignVCenter


class Trace(QWidget):
    """Line plot with original-sample hover and min/max envelope decimation."""
    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setMinimumHeight(160)
        self.xs = []
        self.cursor = None
        self.setAccessibleName('Metric history')

    def set_series(self, rows, key, count=0):
        self.xs, self.ys, self.names = [], [], []
        self.cursor = None
        for i, row in enumerate(rows[-count:]):
            value = row.get(key)
            if isinstance(value, (int, float)) and math.isfinite(value):
                self.xs.append(row.get('step', i))
                self.ys.append(value)
                name = row.get('component', row.get('name', row.get('step', i)))
                self.names.append(str(name))
        if self.xs:
            low, high = min(self.ys), max(self.ys)
            pad = (high-low)*.08 or max(abs(high)*.05, .0001)
            self.low, self.high = low-pad, high+pad
        self.update()

    def mouseMoveEvent(self, event):
        self.cursor = event.position().x()
        self.update()

    def leaveEvent(self, event):
        self.cursor = None
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QColor('#63788b'))
        if not self.xs:
            p.drawText(self.rect(), Qt.AlignCenter, 'No numeric samples')
            return
        box = QRectF(90, 12, self.width()-110, self.height()-46)
        start, end = self.xs[0], self.xs[-1]
        span = end-start or 1
        for i in range(5):
            y = box.top()+box.height()*i/4
            p.setPen(QColor('#e4ebf0'))
            p.drawLine(QPointF(box.left(), y), QPointF(box.right(), y))
            p.setPen(QColor('#627589'))
            p.drawText(QRectF(0, y-10, 80, 20), Qt.AlignRight | Qt.AlignVCenter,
                       f'{self.high-(self.high-self.low)*i/4:.4g}')

        def point(i):
            return QPointF(box.left()+box.width()*(self.xs[i]-start)/span,
                           box.bottom()-box.height()*(self.ys[i]-self.low)/(self.high-self.low))

        n = len(self.xs)
        ticks = min(n, max(2, int(box.width()/140)))
        for i in range(ticks):
            idx = round(i*(n-1)/max(1, ticks-1))
            x = min(self.width()-108, max(0, point(idx).x()-54))
            text = p.fontMetrics().elidedText(self.names[idx], Qt.ElideMiddle, 106)
            p.drawText(QRectF(x, box.bottom()+6, 108, 24), Qt.AlignCenter, text)
        path = QPainterPath(point(0))
        chunk = max(1, int(n/box.width()))
        for a in range(0, n, chunk):
            section = range(a, min(n, a+chunk))
            for idx in sorted({min(section, key=self.ys.__getitem__), max(section, key=self.ys.__getitem__)}):
                path.lineTo(point(idx))
        path.lineTo(point(-1))
        area = QPainterPath(path)
        area.lineTo(box.right(), box.bottom())
        area.lineTo(box.left(), box.bottom())
        fill = QLinearGradient(0, box.top(), 0, box.bottom())
        fill.setColorAt(0, QColor('#91ded1'))
        fill.setColorAt(1, QColor('#f8fcfc'))
        if n > 1:
            p.fillPath(area, fill)
        p.setPen(QPen(QColor('#008579'), 2))
        p.drawPath(path)
        idx = n-1
        if self.cursor is not None:
            target = start+span*(self.cursor-box.left())/box.width()
            right = min(n-1, bisect_left(self.xs, target))
            idx = min((max(0, right-1), right), key=lambda k: abs(self.xs[k]-target))
            x = point(idx).x()
            p.setPen(QPen(QColor('#90a5b5'), 1, Qt.DashLine))
            p.drawLine(QPointF(x, box.top()), QPointF(x, box.bottom()))
            text = p.fontMetrics().elidedText(f'{self.names[idx]}   ·   {display(self.ys[idx])}', Qt.ElideMiddle, 300)
            width = p.fontMetrics().horizontalAdvance(text)+24
            tip = QRectF(min(self.width()-width-4, x+10), 3, width, 29)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor('#163146'))
            p.drawRoundedRect(tip, 6, 6)
            p.setPen(Qt.white)
            p.drawText(tip, Qt.AlignCenter, text)
        p.setBrush(QColor('#008579'))
        p.setPen(QPen(Qt.white, 1.5))
        p.drawEllipse(point(idx), 4, 4)
