"""Model D flight recorder. Never submit device work or retain device objects."""

from collections import deque
from contextvars import ContextVar
import time


# Scoped to one train_step, including replay, not validation or other threads.
current_progress = ContextVar("model_d_gpu_progress", default=None)


class GPUProgress:
    def __init__(self, get_stream, budget):
        self.get_stream = get_stream
        self.budget = budget
        # Keep dispatch traffic from displacing evidence of completed D2H reads.
        self.syncs = deque(maxlen=budget // 512)
        self.dispatches = deque(maxlen=max(1, budget // 4096))
        self.errors = 0
        self.begin_update(None)

    def begin_update(self, step):
        self.step = step
        self.begin_batch(None)

    def begin_batch(self, group):
        self.group = group
        self.pair = self.phase = self.rows = self.active_rows = None

    def mark(self, operation, *, ffn=None, tile_rows=None):
        try:
            wall = time.time_ns()
            mono = time.monotonic_ns()
            record = dict(time_ns=wall, monotonic_ns=mono, stream=int(self.get_stream().ptr),
                          trainer_step=self.step, execution_batch=self.group, pair=self.pair,
                          phase=self.phase, physical_rows=self.rows, active_rows=self.active_rows,
                          operation=operation)
            if ffn is None:
                self.syncs.append(record)
            else:
                record.update(ffn=ffn, tile_rows=tile_rows)
                self.dispatches.append(record)
        except Exception:
            # In particular, querying the current stream may fail on a sick device.
            self.errors += 1

    def snapshot(self):
        return dict(exception_time_ns=time.time_ns(), exception_monotonic_ns=time.monotonic_ns(),
                    completed_syncs=list(self.syncs), ffn_attempts=list(self.dispatches),
                    recording_errors=self.errors)
