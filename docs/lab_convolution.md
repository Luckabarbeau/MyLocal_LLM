# Model D convolution probes

Set `MINI_LLM_BACKEND=numpy` before importing the decoder. Use an exclusive, frozen FP32 native Model D instance; probes temporarily wrap instance methods, so do not share it concurrently. No backward pass or optimizer is needed.

```python
from devtools.diagnostics.lab_convolution import analyze
report = analyze(model, ids, layer=0, position=7, lag=2, group=0)
```

Supply one unpacked integer NumPy row `[1,T+1]`. The decoder sees the first T tokens; the target at position p is `ids[0,p+1]`. Pair index (`layer`), position and group are zero-based. Lags run from 1 through `window-1`. Extra keyword arguments are ignored. Default position 0 has no history; choose p ≥ lag for an active intervention.

- `token_lag_heatmap`: squared L2 norm of each scaled gated lag contribution across channels. `group_lag_heatmap`: the same energy within each group averaged across supported destination tokens. Null means unavailable, not zero. These energies exclude cross-lag cancellation.
- `frequency_response`: at p, freeze the selected group's gates and transform each channel's signed scaled temporal taps (zero at lag 0 and unavailable history). Report RMS magnitude across channels from DC to Nyquist, using a zero-padded FFT of length twice the window. An unsupported response is zero with `supported=false`. This is not a global linear transfer function or a gate derivative.
- `interventions`: independently omit the selected lag across groups, selected group across lags, or their intersection at p only. Reaccumulate retained terms in native order. Positive `delta_nll` means worse next-token prediction (nats); `logit_l2` measures raw vocabulary-logit displacement. Unsupported omissions are no-ops.
- `receptive_field`: independently zero one normalized input row at the chosen convolution, including distance zero, recomputing gates and values. Measure the same prediction changes. The residual bypass remains intact. Downstream attention can relay effects via other positions; this finite perturbation is not a Jacobian or a token deletion. Only the local window is scanned, not the decoder's full history.

Cost: baseline, three omissions, one full teacher-forced forward per scanned source and a final unpatched prediction check. Use short sequences. Test with `MINI_LLM_BACKEND=numpy python -m pytest -q tests/test_lab_convolution.py`.
