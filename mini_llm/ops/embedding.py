from functools import lru_cache

from ..backend import xp
from ..init import matrix_parameter


@lru_cache(maxsize=1)
def _ordered_scatter():
    # Each (unique ID, channel) has one writer. Add into the existing tied
    # projection gradient, visiting duplicate IDs in their original row order.
    return xp.ElementwiseKernel(
        'raw int32 ids, raw int32 offsets, raw int32 rows, raw float32 dy, int32 width',
        'raw float32 grad', '''
        const int group = i / width, col = i % width;
        const int index = ids[group] * width + col;
        float value = grad[index];
        for (int j = offsets[group]; j < offsets[group + 1]; ++j)
            value += dy[rows[j] * width + col];
        grad[index] = value;
        ''', 'ordered_embedding_scatter')


class Embedding:
    def __init__(self, vocab_size, d_model, std, rng, name="embedding", dtype="float32"):
        self.W = matrix_parameter(
            (vocab_size, d_model), std, rng, f"{name}.W",
            dtype=dtype, decay=False,
        )

    def parameters(self):
        return [self.W]

    def forward(self, token_ids):
        return self.W.data[token_ids], {"token_ids": token_ids}

    def backward(self, dy, cache):
        ids = cache["token_ids"].reshape(-1)
        dy2 = dy.reshape(-1, dy.shape[-1])
        if 'ordered_groups' in cache:
            unique, offsets, rows = cache['ordered_groups']
            _ordered_scatter()(unique, offsets, rows, dy2.astype(xp.float32, copy=False), dy2.shape[1],
                               self.W.grad, size=unique.size * dy2.shape[1])
        else:
            xp.add.at(self.W.grad, ids, dy2)
        return None
