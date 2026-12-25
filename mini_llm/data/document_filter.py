"""Immutable eligible-span indices: no decoding or rejection in sampling loops."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


CODING_DOCUMENT_LIMITS = {'codenet_accepted': 8192, 'taco_train': 8192}


@dataclass(frozen=True)
class FilteredDocumentIndex:
    spans: np.ndarray
    token_count: int
    eos_token_id: int
    sampling_ends: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        spans = np.asarray(self.spans)
        if spans.dtype != np.int64 or spans.ndim != 2 or spans.shape[1] != 2 or not len(spans):
            raise ValueError('filtered document index requires nonempty int64 [N,2] spans')
        lengths = spans[:, 1]-spans[:, 0]
        if (spans[0, 0] < 0 or spans[-1, 1] > self.token_count
                or np.any(lengths < 2) or np.any(spans[1:, 0] < spans[:-1, 1])):
            raise ValueError('invalid filtered document spans')
        object.__setattr__(self, 'spans', spans)
        object.__setattr__(self, 'sampling_ends', np.cumsum(lengths, dtype=np.int64))

    @property
    def starts(self):
        return self.spans[:, 0]

    @property
    def ends(self):
        return self.spans[:, 1]

    @property
    def sampling_token_count(self):
        return int(self.sampling_ends[-1])

    @property
    def document_count(self):
        return len(self.spans)

    def document_for_position(self, position):
        if not 0 <= position < self.sampling_token_count:
            raise IndexError(position)
        return int(np.searchsorted(self.sampling_ends, position, side='right'))

    def span(self, index):
        if not 0 <= index < self.document_count:
            raise IndexError(index)
        return int(self.spans[index, 0]), int(self.spans[index, 1])

    def contains_span(self, start, end):
        index = int(np.searchsorted(self.ends, end))
        return index < self.document_count and self.span(index) == (start, end)


def capped_document_index(index, max_content_tokens):
    """Build once per cached shard, retaining original offsets across gaps."""
    ends = index.ends
    starts = np.concatenate((np.array([0], dtype=np.int64), ends[:-1]))
    lengths = ends-starts
    eligible = (lengths >= 2) & (lengths-1 <= max_content_tokens)
    # Boundary fragments might be short tails/heads of overlong records.
    # Drop both conservatively instead of letting shard splits bypass the cap.
    eligible[0] = eligible[-1] = False
    return FilteredDocumentIndex(np.column_stack((starts[eligible], ends[eligible])),
                                 index.token_count, index.eos_token_id)
