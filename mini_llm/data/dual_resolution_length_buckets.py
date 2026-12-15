"""0102X: re-pair already sampled EOS-bounded dual-resolution documents.

Only microbatch composition changes. No document is rejected, resampled,
truncated, or concatenated to another document. Source strata are retained so
production per-source CE reporting remains correct without modifying the loss.
"""

from collections import OrderedDict

import numpy as np

from .token_shards import (
    _dual_resolution_geometric_length, _dual_resolution_fine_length,
)


def _execution_width(length, shape_bucket, context_length):
    if shape_bucket == "none":
        return length
    if shape_bucket == "geometric":
        return _dual_resolution_geometric_length(length, context_length)
    return _dual_resolution_fine_length(length, context_length)


def _cost_aware_group_ends(widths, budget):
    """Choose contiguous groups of nonincreasing execution widths."""
    n = len(widths)
    # Keep greedy feasible, including its possibly underfilled final group.
    start = 0
    while True:
        end = start + max(1, budget // widths[start])
        if end >= n:
            greedy_tail = (n - start) * widths[start]
            break
        start = end

    # Row-equivalent heuristics, not device timings. Charge for each launch
    # and disallow tiny GEMMs except for an already-small stratum tail.
    launch = max(1, budget // 8)
    floor = max(1, budget // 4)
    tail_floor = min(floor, greedy_tail)
    ends = [0] * n
    best = [(float("inf"), 0)] * n + [(0, 0)]
    for start in range(n - 1, -1, -1):
        width = widths[start]
        limit = min(n, start + max(1, budget // width))
        # A uniform suffix that fits cannot benefit from another launch.
        if limit == n and width == widths[-1]:
            if (n - start) * width >= tail_floor:
                best[start] = ((n - start) * width + launch, 1)
                ends[start] = n
            continue
        # Minimize total cost, then launches, then prefer a fuller first group.
        for end in range(limit, start, -1):
            work = (end - start) * width
            if work < (tail_floor if end == n else floor):
                break
            cost, count = best[end]
            candidate = (work + launch + cost, count + 1)
            if candidate < best[start]:
                best[start] = candidate
                ends[start] = end
    return ends


def regroup_dual_resolution_document_batches(
    batches, *, batch_size, context_length, eos_token_id, target_batch_tokens=0,
    return_draw_indices=False, cost_aware=False,
):
    """Return regrouped `(source, inputs, targets, sampler_metadata)` batches.

    Caller MUST rebuild dual-resolution attention metadata from the new inputs.
    The input batches were sampled in advance by the normal document-first
    sampler. Every original document window appears exactly once in the result.
    Grouping is deterministic (stable sort by descending valid length) and
    does not consume any random numbers. Different sources are never mixed.
    A positive target_batch_tokens groups as many sorted documents as fit in
    that padded-token budget; oversized documents remain singletons. This mode
    can increase padding and change the number of returned microbatches.
    With a positive budget, cost_aware chooses group boundaries by trading
    padded rows against launch overhead. Fixed-size grouping is unchanged.
    """
    batch_size = int(batch_size)
    context_length = int(context_length)
    target_batch_tokens = int(target_batch_tokens)
    if target_batch_tokens < 0:
        raise ValueError("target_batch_tokens must be nonnegative")
    if batch_size < 1 or context_length < 1 or not batches:
        raise ValueError("batch_size, context_length and batches must be positive")

    strata = OrderedDict()
    original_rows = 0
    genuine_rows = 0
    for draw_index, (source, inputs, targets, metadata) in enumerate(batches):
        inputs = np.asarray(inputs)
        targets = np.asarray(targets)
        if (inputs.ndim != 2 or targets.shape != inputs.shape
                or inputs.shape[0] != batch_size):
            raise ValueError("unexpected dual-resolution minibatch shape")
        if not isinstance(metadata, dict):
            raise ValueError("missing document-first sampling metadata")
        if metadata.get("document_sampling_policy") != "document_first_full_sequence":
            raise ValueError("requires dual-resolution document-first sampling")
        if int(metadata.get("context_capacity", -1)) != context_length:
            raise ValueError("source context capacity mismatch")
        shape_bucket = metadata.get("shape_bucket", "none")
        if shape_bucket not in ("none", "geometric", "fine"):
            raise ValueError("unsupported dual-resolution shape bucket")
        lengths = np.asarray(metadata.get("target_valid_lengths"), dtype=np.int64)
        loss_mask = np.asarray(metadata.get("target_loss_mask"))
        if lengths.shape != (batch_size,) or loss_mask.shape != inputs.shape:
            raise ValueError("invalid target valid lengths or loss mask")
        if np.any(lengths < 1) or np.any(lengths > inputs.shape[1]):
            raise ValueError("invalid document length")
        if np.any((loss_mask != 0) & (loss_mask != 1)):
            raise ValueError("loss mask must be binary")
        for row, length in enumerate(lengths):
            if np.any(loss_mask[row, int(length):] != 0):
                raise ValueError("padding must not be supervised")
        for key in ("document_starts", "document_ends", "target_source_starts"):
            if np.asarray(metadata.get(key)).shape != (batch_size,):
                raise ValueError("missing per-row document provenance: " + key)
        # Stratify by source AND shape policy; never distort per-source metrics.
        key = (str(source), shape_bucket)
        for row, length in enumerate(lengths):
            strata.setdefault(key, []).append(
                (int(length), inputs[row], targets[row], loss_mask[row], metadata, row, draw_index)
            )
            genuine_rows += int(np.count_nonzero(loss_mask[row, :int(length)]))
        original_rows += int(inputs.size)

    result = []
    bucketed_rows = 0
    for (source, shape_bucket), rows in strata.items():
        if not target_batch_tokens and len(rows) % batch_size:
            raise AssertionError("source stratum lacks a complete microbatch")
        # Stable sorting keeps ties in original sampling order.
        rows.sort(key=lambda row: -row[0])
        if cost_aware and target_batch_tokens:
            widths = [_execution_width(row[0], shape_bucket, context_length) for row in rows]
            ends = _cost_aware_group_ends(widths, target_batch_tokens)
        offset = 0
        while offset < len(rows):
            if cost_aware and target_batch_tokens:
                width = widths[offset]
                end = ends[offset]
            else:
                width = _execution_width(rows[offset][0], shape_bucket, context_length)
                group_size = (max(1, target_batch_tokens // width)
                              if target_batch_tokens else batch_size)
                end = offset + group_size
            subset = rows[offset:end]
            offset += len(subset)
            output_batch_size = len(subset)
            inp = np.full((output_batch_size, width), eos_token_id, dtype=subset[0][1].dtype)
            tgt = np.full((output_batch_size, width), eos_token_id, dtype=subset[0][2].dtype)
            mask = np.zeros((output_batch_size, width), dtype=np.float32)
            lengths = np.empty(output_batch_size, dtype=np.int64)
            metadata_out = {
                "document_sampling_policy": "document_first_full_sequence",
                "document_aware": True,
                "target_valid_lengths": lengths,
                "target_loss_mask": mask,
                "executed_sequence_length": width,
                "context_capacity": context_length,
                "shape_bucket": shape_bucket,
            }
            if target_batch_tokens:
                metadata_out["sampled_microbatches"] = output_batch_size
            if return_draw_indices:
                metadata_out["draw_indices"] = [row[-1] for row in subset]
            for key in ("document_starts", "document_ends", "target_source_starts"):
                metadata_out[key] = np.empty(output_batch_size, dtype=np.int64)
            for i, (length, original_x, original_y, original_mask, original_meta, row, _) in enumerate(subset):
                inp[i, :length] = original_x[:length]
                tgt[i, :length] = original_y[:length]
                mask[i, :length] = original_mask[:length]
                lengths[i] = length
                for key in ("document_starts", "document_ends", "target_source_starts"):
                    metadata_out[key][i] = original_meta[key][row]
            bucketed_rows += int(inp.size)
            result.append((source, inp, tgt, metadata_out))

    if not target_batch_tokens and len(result) != len(batches):
        raise AssertionError("repacking changed gradient accumulation length")
    if not target_batch_tokens and bucketed_rows > original_rows:
        raise AssertionError("length grouping unexpectedly increased padding")
    return result, {
        "original_rows": original_rows,
        "bucketed_rows": bucketed_rows,
        "genuine_rows": genuine_rows,
        "padding_saved_rows": original_rows - bucketed_rows,
        "strata": len(strata),
        "microbatches": len(result),
    }
