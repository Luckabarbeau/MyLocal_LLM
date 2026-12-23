"""Native, read-only table and chart views for Model Lab reports."""
from bisect import bisect_left
import math

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget


LABELS = {'ce': 'Cross-entropy', 'train_loss': 'Training CE', 'val_loss': 'Validation CE',
          'lr': 'Learning rate', 'grad_norm': 'Gradient norm', 'steps_per_sec': 'Steps / sec',
          'tokens_per_second': 'Targets / sec', 'supervised_tokens_total': 'Supervised targets',
          'supervised_tokens_step': 'Targets / step', 'delta_ce': 'Δ CE', 'memory_samples': 'GPU memory',
          'top1_changed': 'Top-1 changed', 'centered_pr': 'Centered PR', 'token_sha256': 'Token SHA-256'}


LABELS.update({
    'ce': 'Cross-entropy (nats)', 'train_loss': 'Training loss (nats)', 'val_loss': 'Validation loss (nats)',
    'grad_norm': 'Gradient norm', 'lr': 'Learning rate', 'delta_ce': 'Δ cross-entropy (nats)',
    'exact_delta_ce': 'Exact Δ CE (nats)', 'interaction_ce': 'Interaction (nats)',
    'delta_nll': 'Δ negative log-likelihood (nats)', 'residual_rms': 'Residual RMS',
    'rms_gain': 'RMS gain', 'cka': 'Linear CKA', 'sigma': 'Estimated singular value',
    'ci_low': '95% CI · low', 'ci_high': '95% CI · high', 'mean_margin': 'Mean cosine margin',
    'kl_final_to_lens_nats': 'KL final → lens (nats)', 'logit_l2': 'Logit displacement (L2)',
    'geometry_cka_heatmap': 'Layer similarity · CKA', 'residual_rms_heatmap': 'Residual RMS · token map',
    'convolution_token_lag_heatmap': 'Energy · token × lag', 'convolution_group_lag_heatmap': 'Energy · group × lag',
    'convolution_frequency_response': 'Frozen frequency response', 'convolution_receptive_field': 'Input occlusion',
    'geometry': 'Representation geometry', 'causal': 'Paired patch sweep', 'sensitivity': 'Numerical sensitivity',
    'meaning': 'Semantic contrasts', 'mechanisms': 'Sparse features & circuits', 'convolution': 'Dynamic convolution',
    'meaning_jepa': 'JEPA availability', 'mechanisms_sae': 'Sparse autoencoder', 'angle_deg': 'Angle (°)',
})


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
    def __init__(self, rows, parent=None, *, heatmap=False, compact=False, section=''):
        super().__init__(parent)
        self.section = section
        self.rows = rows
        self.compact = compact
        self.scale = None
        if heatmap:
            self.units = 'CKA' if 'layer_0' in rows[0] else 'Energy' if 'lag_1' in rows[0] else 'RMS'
            self.scale = max((v for row in rows for k, v in row.items()
                              if k != 'component' and v is not None), default=0)
            if self.units == 'CKA':
                self.scale = 1
        self.keys = list(dict.fromkeys(k for row in rows for k in row))

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.keys)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.ToolTipRole and orientation == Qt.Horizontal:
            from .lab_notes import note
            explanation = note(self.section, self.keys[section])
            if self.compact and section:
                return label(self.keys[section]) + (f' · {explanation}' if explanation else '')
            return explanation or None
        if self.compact and role == Qt.DisplayRole:
            if orientation == Qt.Vertical:
                return self.rows[section]['component'].replace('_', ' ')
            if section:
                return label(self.keys[section]).replace(' ', '\n')
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            if self.scale is not None and section == 0:
                return f'{self.units} · 0 to {self.scale:.4g}'
            return label(self.keys[section])

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        value = self.rows[index.row()].get(self.keys[index.column()])
        if self.compact and index.column():
            if role == Qt.ToolTipRole:
                row = self.rows[index.row()]['component']
                axis = label(self.keys[index.column()])
                if self.section == 'convolution_token_lag_heatmap' and value is not None:
                    destination = int(row.rsplit('_', 1)[-1])
                    lag = int(self.keys[index.column()].rsplit('_', 1)[-1])
                    axis += f' · Source token {destination-lag} → token {destination}'
                number = 'Unavailable' if value is None else str(value)
                return f'{row}  ·  {axis}  ·  {self.units}: {number}'
            if role == Qt.DisplayRole:
                return '—' if value is None else ''
            if role == Qt.TextAlignmentRole:
                return Qt.AlignCenter
        if self.scale is not None and index.column() and value is None:
            if role == Qt.BackgroundRole:
                return QColor('#edf1f6')
            if role == Qt.ToolTipRole:
                return 'Unavailable · not a measured zero'
        if self.scale is not None and index.column() and value is not None:
            fraction = min(1, max(0, value/(self.scale or 1)))
            if role == Qt.BackgroundRole:
                return QColor.fromRgbF(.96-.94*fraction, .99-.62*fraction, 1-.58*fraction)
            if role == Qt.ForegroundRole:
                return QColor('#102638' if fraction < .68 else '#ffffff')
        if role == Qt.DisplayRole:
            return '—' if self.scale is not None and value is None else display(value)
        if role == Qt.ToolTipRole and value is not None:
            return str(value)
        if role == Qt.UserRole:
            return value if isinstance(value, (int, float)) else str(value or '')
        if role == Qt.TextAlignmentRole and isinstance(value, (int, float)):
            return Qt.AlignRight | Qt.AlignVCenter


class Trace(QWidget):
    """Line plot with original-sample hover and min/max envelope decimation."""
    rowPicked = Signal(int)

    def __init__(self):
        super().__init__()
        self.setFocusPolicy(Qt.StrongFocus)
        self.setToolTip('Wheel to zoom · double-click to reset · click to inspect a row · ← → to move')
        self.setMouseTracking(True)
        self.setMinimumHeight(154)
        self.xs = []
        self.cursor = None
        self.setAccessibleName('Metric history')

    def set_series(self, rows, key, count=0):
        self.xs, self.ys, self.names, self.indices, self.bounds = [], [], [], [], []
        self.cursor = None
        self.key = key
        self.caption = label(key or '')
        self.axis = 'Observation'
        self.category = False
        self.selected = None
        start = max(0, len(rows)-count) if count else 0
        for i in range(start, len(rows)):
            row = rows[i]
            value = row.get(key)
            if type(value) not in (int, float) or not math.isfinite(value):
                continue
            x = i
            name = row.get('component', row.get('name', row.get('intervention')))
            if 'cycles_per_token' in row:
                x, self.axis = row['cycles_per_token'], 'Frequency (cycles per token)'
                name = f'{x:.4g} cyc/tok'
            elif 'source' in row and 'lag' in row:
                x, self.axis = row['lag'], 'Lag (tokens)'
                name = f'Lag {x}'
            elif 'iteration' in row:
                x, self.axis = row['iteration'], 'Power iteration'
                name = str(x)
            elif 'token' in row and 'stop' in row:
                x, self.axis = row['token'], 'First token in bin (zero-based)'
                name = f"Tokens [{x}, {row['stop']})"
            elif 'token' in row and 'direction' in row:
                x, self.axis = row['token'], 'Output token position'
                name = str(x)
            elif type(row.get('step')) in (int, float):
                x, self.axis = row['step'], 'Training step'
                name = display(x)
            elif name is not None:
                self.category = True
                self.axis = 'Component' if 'component' in row else 'Parameter' if 'name' in row else 'Intervention'
                if row.get('partner'):
                    name += ' + ' + row['partner']
            interval = (row.get('ci_low'), row.get('ci_high')) if key == 'mean' else (None, None)
            if 'contrast' in row and key == 'mean':
                self.caption = 'Mean ' + ('interaction' if row['contrast'] == 'interaction' else 'Δ CE') + ' (nats)'
                self.caption += ' · 95% paired CI' if interval[0] is not None else ' · CI unavailable'
            self.bounds.append(interval)
            self.indices.append(i)
            self.xs.append(x)
            self.ys.append(value)
            self.names.append(str(name if name is not None else i+1))
        if any(a >= b for a, b in zip(self.xs, self.xs[1:])):
            # Repeated steps must not be silently merged or reordered.
            self.xs = list(self.indices)
            self.axis = 'Observation order'
        self.setAccessibleName(self.caption + ' by ' + self.axis)
        self.reset_zoom()

    def reset_zoom(self):
        self._window(0, len(self.xs))

    def _window(self, first, stop):
        self.first, self.stop = first, stop
        self.cursor = None
        if self.xs:
            values = self.ys[first:stop]
            values.extend(v for pair in self.bounds[first:stop] for v in pair if v is not None)
            if self.key in ('mean', 'delta_ce', 'exact_delta_ce', 'delta_nll', 'mean_margin'):
                values.append(0.)
            low, high = min(values), max(values)
            pad = (high-low)*.09 or max(abs(high)*.05, .0001)
            self.low, self.high = low-pad, high+pad
        self.update()

    def _box(self):
        return QRectF(92, 40, max(1, self.width()-114), max(1, self.height()-88))

    def _nearest(self, x):
        box = self._box()
        left = self.xs[self.first]
        target = left+(self.xs[self.stop-1]-left)*(x-box.left())/box.width()
        right = min(self.stop-1, bisect_left(self.xs, target, self.first, self.stop))
        return min((max(self.first, right-1), right), key=lambda k: abs(self.xs[k]-target))

    def wheelEvent(self, event):
        if not self.xs or not event.angleDelta().y():
            event.ignore()
            return
        anchor = self._nearest(event.position().x())
        n = self.stop-self.first
        size = min(len(self.xs), max(2, round(n*.65) if event.angleDelta().y() > 0 else math.ceil(n*1.6)))
        start = round(anchor-(anchor-self.first)*(size-1)/max(1, n-1))
        start = max(0, min(start, len(self.xs)-size))
        self._window(start, start+size)
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.reset_zoom()

    def mousePressEvent(self, event):
        if self.xs and event.button() == Qt.LeftButton:
            self.selected = self._nearest(event.position().x())
            self.rowPicked.emit(self.indices[self.selected])
            self.update()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.selected = None
            self.reset_zoom()
        elif self.xs and event.key() in (Qt.Key_Left, Qt.Key_Right):
            self.cursor = None
            delta = 1 if event.key() == Qt.Key_Right else -1
            idx = self.selected if self.selected is not None else self.stop-1
            self.selected = max(self.first, min(self.stop-1, idx+delta))
            self.rowPicked.emit(self.indices[self.selected])
            self.update()
        else:
            super().keyPressEvent(event)

    def mouseMoveEvent(self, event):
        self.cursor = event.position().x()
        self.update()

    def leaveEvent(self, event):
        self.cursor = None
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QColor('#425a71'))
        if not self.xs:
            p.drawText(self.rect(), Qt.AlignCenter, 'No finite values in this range')
            return
        box = self._box()
        a, b = self.first, self.stop
        n = b-a
        start, end = self.xs[a], self.xs[b-1]
        idx = self.selected if self.selected is not None and a <= self.selected < b else b-1
        if self.cursor is not None:
            idx = self._nearest(self.cursor)

        def px(i):
            return box.center().x() if n == 1 else box.left()+box.width()*(self.xs[i]-start)/(end-start)

        def py(value):
            return box.bottom()-box.height()*(value-self.low)/(self.high-self.low)

        def point(i):
            return QPointF(px(i), py(self.ys[i]))

        def caption(rect, value, align, color, elide=Qt.ElideRight):
            p.setPen(QColor(color))
            p.drawText(rect, align | Qt.AlignVCenter, p.fontMetrics().elidedText(value, elide, int(rect.width())))

        font = p.font()
        font.setBold(True)
        p.setFont(font)
        split = self.width()*.53
        caption(QRectF(2, 0, split-5, 24), self.caption, Qt.AlignLeft, '#172e49')
        value = f'{self.names[idx]}   ·   {display(self.ys[idx])}'
        caption(QRectF(split, 0, self.width()-split-4, 24), value, Qt.AlignRight, '#00685f', Qt.ElideLeft)
        font.setBold(False)
        font.setPixelSize(12)
        p.setFont(font)
        lines = 5 if box.height() >= 120 else 3
        for k in range(lines):
            value = self.high-(self.high-self.low)*k/(lines-1)
            y = py(value)
            p.setPen(QColor('#dbe4ed'))
            p.drawLine(QPointF(box.left(), y), QPointF(box.right(), y))
            digits = max(3, min(8, 2 + math.ceil(math.log10(max(1, abs(value)/(self.high-self.low))))))
            caption(QRectF(0, y-10, 82, 20), f'{value:.{digits}g}', Qt.AlignRight, '#435c74')
        if self.low < 0 < self.high:
            p.setPen(QPen(QColor('#778fa7'), 1, Qt.DashLine))
            p.drawLine(QPointF(box.left(), py(0)), QPointF(box.right(), py(0)))
        ticks = min(n, max(2, int(box.width()/120)))
        last_edge = -1
        for k in range(ticks):
            i = self._nearest(box.left()+box.width()*k/max(1, ticks-1))
            x = min(self.width()-108, max(0, px(i)-54))
            if x < last_edge:
                continue
            caption(QRectF(x, box.bottom()+3, 108, 20), self.names[i], Qt.AlignCenter, '#445c73', Qt.ElideMiddle)
            last_edge = x+108
        axis = self.axis + (f'   ·   {n:,} of {len(self.xs):,}' if n < len(self.xs) else '')
        caption(QRectF(box.left(), box.bottom()+24, box.width(), 20), axis, Qt.AlignCenter, '#3c566e')
        color = QColor('#007b74')
        path = QPainterPath()
        stride = max(1, math.ceil(n/box.width()))
        previous = None
        p.setPen(QPen(color, 1.6))
        p.setBrush(color)
        for begin in range(a, b, stride):
            group = range(begin, min(b, begin+stride))
            for i in sorted({begin, min(group, key=self.ys.__getitem__), max(group, key=self.ys.__getitem__), group[-1]}):
                lo, hi = self.bounds[i]
                if lo is not None and hi is not None:
                    p.drawLine(QPointF(px(i), py(lo)), QPointF(px(i), py(hi)))
                    for bound in (lo, hi):
                        p.drawLine(QPointF(px(i)-4, py(bound)), QPointF(px(i)+4, py(bound)))
                if self.category or n <= 32:
                    p.drawEllipse(point(i), 2.6 if self.category else 1.8, 2.6 if self.category else 1.8)
                elif previous is None or self.indices[i]-self.indices[previous] != i-previous:
                    p.drawEllipse(point(i), 1, 1)
                if not self.category:
                    if previous is None or self.indices[i]-self.indices[previous] != i-previous:
                        path.moveTo(point(i))
                    else:
                        path.lineTo(point(i))
                previous = i
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(color, 2))
        p.drawPath(path)
        if self.cursor is not None or self.selected is not None:
            p.setPen(QPen(QColor('#6b839d'), 1, Qt.DashLine))
            p.drawLine(QPointF(px(idx), box.top()), QPointF(px(idx), box.bottom()))
        p.setBrush(QColor('#2064bd'))
        p.setPen(QPen(Qt.white, 1.6))
        p.drawEllipse(point(idx), 5, 5)
