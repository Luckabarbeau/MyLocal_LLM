"""Plain-text measurement notes for Model Lab reports and chart groups."""
import re


_sections = {}
_fields = {}


def _add(section, description, **fields):
    _sections[section] = description
    _fields[section] = fields


_step = 'Optimizer update number, not a token count.'
_total = 'Cumulative supervised targets, excluding unsupervised positions.'
_ce = 'Mean next-token cross-entropy in nats per target. Lower is better on matched inputs.'
_delta = 'Intervention CE minus baseline CE in nats per target. Positive means worse prediction.'
_interaction = 'Joint CE change minus the sum of individual changes in nats per target. Nonzero means non-additivity, not a direct connection.'
_flip = 'Fraction of positions whose top prediction changed, not the fraction that became incorrect.'
_baseline = 'Unmodified mean cross-entropy in nats per target on the same inputs.'
_muted = 'Mean cross-entropy after muting, in nats per target.'
_restore = 'The unmodified forward pass reproduced baseline logits exactly after intervention.'
_elements = 'Number of stored parameter scalars, not bytes.'
_add('metadata', 'Report identity and measurement conditions. Match inputs and checkpoint lineage before comparing runs.',
     step=_step, baseline_step='Optimizer update of the comparison checkpoint.', supervised_tokens=_total,
     elements=_elements, window='Requested training window length in updates.',
     median_row_rotation_deg='Median angle in degrees between corresponding nonzero embedding rows across checkpoints.',
     reference_verified='Instrumented logits matched the uninstrumented reference.')
_add('architecture', 'Configured decoder dimensions, not measured utilization.',
     layers='Number of configured decoder blocks.', width='Residual channels per token.',
     context='Maximum configured context in tokens, not the measured input length.',
     query_heads='Number of query heads per attention layer.', kv_heads='Number of key/value heads per attention layer.',
     ffn='Hidden channels in the feed-forward network.')
_add('study_options', 'Study settings define the comparison. Keep inputs, sites and random seeds fixed across runs.')
_add('instrumentation', 'Native activation sites and supported interventions. Observation alone does not establish causal influence.')
_movement = dict(
    relative_change='L2 distance from baseline divided by baseline norm. Includes scale and direction changes.',
    norm_ratio='Current L2 norm divided by baseline norm. One means unchanged magnitude, not identical values.',
    cosine='Cosine between current and baseline vectors, from −1 to 1. Insensitive to positive rescaling.',
    radial='Signed projection of the change along the baseline, divided by baseline norm. Positive means expansion along that axis.',
    orthogonal='Norm of the change perpendicular to the baseline divided by baseline norm. This is not an angle.')
_add('centroid_movement', 'Movement of the mean embedding vector relative to baseline, not average token movement.', **_movement)
_vocab = dict(
    centroid_norm='L2 norm of the mean embedding vector in embedding units.',
    centered_rms_norm='Root mean squared distance of embedding rows from their centroid, in embedding units.',
    common_energy='Fraction of embedding energy explained by the centroid. High values indicate a shared offset, not semantic agreement.',
    mean_norm='Mean token embedding length in embedding units.',
    norm_p05='5th percentile of token embedding L2 norms.', norm_p95='95th percentile of token embedding L2 norms.',
    zero_rows='Number of embedding rows with zero length.',
    axis_cosine_ge_09='Number of rows with cosine at least 0.9 to the centroid direction.',
    directional_pr='Effective dimensions from unit-length rows without centering. Low values indicate concentrated directions.',
    centered_pr='Inverse sum of squared centered energy shares, in effective dimensions.',
    effective_rank='Exponential of centered spectral entropy, in effective dimensions. Not algebraic rank.',
    top_share='Fraction of centered embedding energy in the leading principal component.',
    dimensions_90='Fewest principal components covering 90% of centered embedding energy.')
_add('vocabulary', 'Embedding geometry with equal weight per vocabulary row, not weighted by token frequency.', **_vocab)
_add('baseline_vocabulary', 'Embedding geometry of the matched baseline checkpoint, one observation per vocabulary row.', **_vocab)
for _section, _quantity in [('tensors', 'weight'), ('gradients', 'gradient')]:
    _add(_section, 'Stored parameter values and optional uncentered matrix spectra.' if _section == 'tensors' else
         'Sample loss gradients before an optimizer update. Match input and loss scaling.',
         rms=f'Root mean square of {_quantity} entries in {_quantity} units. Large entries contribute disproportionately.',
         maximum=f'Largest absolute {_quantity} entry, not the largest signed value.',
         zero_share=f'Fraction of exactly zero {_quantity} entries.',
         nonfinite=f'Count of NaN or infinite {_quantity} entries. Investigate any nonzero count.')
_fields['tensors'].update(_movement, elements=_elements,
    stable_rank='Total squared singular values divided by the largest squared singular value, in effective dimensions.',
    spectral_pr='Inverse sum of squared singular-energy shares, in effective dimensions.',
    top_share='Fraction of uncentered matrix energy in the largest singular mode.',
    dimensions_90='Fewest singular modes covering 90% of uncentered matrix energy.')
_fields['gradients'].update(
    grad_weight_ratio='Gradient norm divided by weight norm. This is not the relative optimizer update.',
    grad_weight_cosine='Cosine of gradient and weight vectors. Positive alignment means plain gradient descent subtracts a radial component.')
_prediction = dict(ce=_ce, accuracy='Fraction of teacher-forced positions with the correct top next token.',
                   entropy='Mean predictive entropy in nats per position. Low uncertainty does not imply correctness.',
                   logit_rms='Root mean square of pre-softmax scores in logit units. Common shifts also affect it.')
_add('prediction', 'Teacher-forced next-token predictions on the supplied sample, not free generation.', **_prediction,
     tokens='Number of next-token targets scored.', final_norm_rms='RMS activation after final normalization, before vocabulary projection.')
_add('branches', 'Residual stream before and after each branch. Scale and alignment alone do not measure usefulness.',
     input_rms='RMS residual activation entering the branch.', normalized_rms='RMS activation after branch input normalization.',
     delta_rms='RMS of the residual update, output minus input, in activation units.',
     output_rms='RMS residual activation after adding the update.',
     delta_input_ratio='Update norm divided by incoming residual norm. One means equal magnitudes.',
     residual_cosine='Cosine between update and incoming residual. Negative values indicate opposition.',
     preceding_delta_cosine='Cosine between consecutive branch updates. Negative values indicate opposing directions.',
     token_rms_p99='99th percentile across tokens of output residual RMS over channels. Highlights unusually large activations.')
_add('branch_tokens', 'Measured residual changes per branch and input token on teacher-forced inputs, available only with details enabled. Activation magnitude and alignment do not establish causal importance.',
     component='Residual branch identifier, matching the component in the branches table.',
     batch='Zero-based batch row in the supplied token ID array.',
     position='Zero-based input token position, scored against the next position in the same batch row.',
     input_id='Token ID at this input position, from ids[:, :-1].',
     target_id='Teacher-forced next-token ID at position plus one, from ids[:, 1:].',
     input_rms='RMS across channels of the incoming residual at this token, in activation units.',
     output_rms='RMS across channels after the residual update at this token, in activation units.',
     delta_rms='RMS across channels of measured output minus input at this token, in activation units. Squared token RMS averaged over batch and positions equals squared branch RMS.',
     delta_input_ratio='Update norm divided by incoming residual norm at this token. Missing when the incoming residual is zero.',
     residual_cosine='Cosine between the update and incoming residual at this token. Missing when either vector is zero; negative means opposing directions.')
_residual = 'Root mean square across residual channels at this token before final normalization, in activation units.'
_add('lens', 'Applies final normalization and the output projection to intermediate residuals. This readout is not a calibrated intermediate predictor.',
     residual_rms=_residual, target_probability='Lens probability of the actual next token, from zero to one.',
     target_rank='One plus the number of tokens scored above the target. Lower is better.',
     ce_nats='Negative log lens probability of the next token in nats. Lower is better.',
     entropy_nats='Lens distribution entropy in nats. Low entropy can accompany a wrong prediction.',
     kl_final_to_lens_nats='KL divergence from the final distribution to the lens in nats, weighted by final probabilities. Zero means agreement.')
_add('residual_rms_heatmap', 'Residual RMS by component and token in activation units. Compare the same token across depths.', residual_rms=_residual)
_add('features', 'Centered PCA of selected residual positions. Principal axes need not correspond to semantic features.',
     samples='Number of positions used for PCA. Centered rank cannot exceed this count minus one.',
     centered_energy='Sum of squared deviations from the mean residual vector, in squared activation units.',
     pc1_fraction='Fraction of centered energy along the first principal axis.',
     participation_ratio='Inverse sum of squared principal energy fractions, in effective dimensions.')
_add('heads', 'Attention statistics use active queries for probability averages. Compare heads with similar masks and coverage.',
     active_queries='Count of queries with at least one eligible key.', coverage='Fraction of queries with an eligible key.',
     selected_positions='Number of sparse key positions selected by stride and phase before query masking.',
     context_rms='RMS of head context activations including zeros at inactive queries.',
     transport_mean='Mean sum of attention weights times value norms per active query, in activation units before cancellation.',
     cancellation='One minus summed context norms divided by summed attention-weighted value norms. Larger fractions indicate more vector cancellation.',
     transport_distance='Mean distance in tokens weighted by attention times value norm, not attention alone.',
     reconstruction_max_abs='Largest absolute difference between reconstructed and native context entries in activation units. Smaller is better.',
     entropy='Mean attention entropy in nats per active query. Available key count limits the spread.',
     effective_keys='Mean of exponentiated per-query entropy, in effective keys. Higher means more diffuse attention.',
     eligible_keys='Mean number of allowed keys per active query.', mean_distance='Mean attention-weighted backward distance in tokens per active query.',
     first_eligible_mass='Mean probability on the first allowed key, not necessarily token zero.',
     peak_mass='Mean largest key probability per active query. High values indicate concentration.')
_add('sparse_positions', 'Sparse key usage depends on eligibility. Attention mass alone does not measure causal importance.',
     eligible_queries='Number of queries allowed to use this key.', mass='Probability mass at this key averaged over all active queries, including ineligible zeros.',
     transport='Sum of attention weight times value norm for this key in activation units, before cancellation.',
     transport_share='Fraction of total head transport attributable to this key, not its probability share.')
_add('feed_forward', 'SwiGLU activity on this sample. An inactive neuron here may fire on other inputs.',
     neurons='Number of hidden neurons.', activation_rms='RMS hidden activation after SwiGLU over tokens and neurons.',
     sigmoid_below_01='Fraction of gate sigmoid values below 0.01.', sigmoid_above_99='Fraction of gate sigmoid values above 0.99.',
     zero_neurons='Number of neurons with zero RMS on the sample.', below_1pct_layer_rms='Number of neurons with RMS below 1% of layer activation RMS.',
     top_1pct_energy='Fraction of squared activation held by the strongest 1% of neurons, rounded up.',
     neuron_pr='Inverse sum of squared neuron energy fractions, in effective neurons.', strongest_neuron='Zero-based index of the neuron with highest RMS, not a strength score.')
_lag = 'Backward distance from the prediction position in tokens.'
_add('convolution', 'Dynamic convolution by lag. Individual lag energies do not add to output energy when contributions interact.',
     lag=_lag, active_pairs='Number of valid current and past token pairs at this lag.',
     gate_mean='Signed mean gate over valid pairs and groups. Opposite signs can cancel.', gate_rms='Root mean square gate magnitude over valid pairs and groups.',
     saturated='Fraction of valid gates with absolute value above 0.99.', kernel_mean='Mean signed coefficient after multiplying gate, temporal weight and value scale.',
     kernel_rms='RMS of effective scaled kernel coefficients, in gain units.', kernel_negative_fraction='Fraction of effective coefficients below zero.',
     output_energy='Sum of squared scaled contributions from this lag alone, in squared activation units.')
_add('convolution_outputs', 'Combined convolution after summing lags. Reconstruction checks the native operation, not prediction quality.',
     reconstructed='Rebuilt convolution matched the native output exactly.', output_energy='Sum of squared output activations after combining lags and scaling.',
     cancellation='One minus summed output norms divided by summed individual lag norms. A larger fraction means more cancellation.')
_add('ablations', 'Mute components on the same sample. A loss change is conditional on these inputs and other active components.',
     ce=_muted, delta_ce=_delta, interaction_ce=_interaction, top1_changed=_flip, restored=_restore)
_add('circuit', 'Disrupt the selected branches, retain only them or mute all branches. These controls do not identify edges.',
     muted='Count of branches switched off.', reference_ce=_baseline, ce=_muted, delta_ce=_delta, restored=_restore)
_patch = dict(recipient_ce='Clean recipient next-token loss in nats at the patch position.',
              donor_ce='Donor input loss in nats for the recipient target, not the donor target.',
              patched_ce='Loss in nats for the recipient target after patching.',
              delta_ce='Patched minus clean recipient loss in nats at this position. Positive means worse.')
_add('patching', 'Replace one recipient branch output with the aligned donor activation. Compare against both unpatched runs.', **_patch,
     near_zero_gap='Donor and recipient losses are too close for a stable restoration ratio.', restored=_restore,
     restoration='Recipient minus patched loss divided by recipient minus donor loss. One closes the gap, values can exceed one, and near-zero gaps are omitted.')
_contrast = dict(comparisons='Number of paired positive and negative comparisons.',
                 mean_margin='Mean positive minus negative cosine similarity. Positive favors the matching reference.',
                 accuracy='Fraction of positive cosine margins with half credit for ties. This is not generated-answer accuracy.')
_add('arithmetic', 'Expression similarity to normalized addition and subtraction prototypes, not arithmetic generation.', **_contrast,
     equivalent_cosine='Mean cosine to the same-result prototype, from −1 to 1.', hard_negative_cosine='Mean cosine to the paired neighboring-result prototype.',
     ties='Count of exactly equal positive and negative similarities.')

# Study tables use the study prefix even when their producer returns a short key.
_add('convolution_token_lag_heatmap', 'Squared scaled lag contribution summed over groups and channels per token. Missing cells are unsupported, not zero.')
_add('convolution_group_lag_heatmap', 'Squared scaled lag contribution summed over channels per group and averaged over valid token pairs. Missing cells are unsupported.')
_add('convolution_frequency_response', 'Local frequency response with gates frozen at one token and group, not a stationary filter for the sequence.',
     cycles_per_token='Frequency in cycles per token, from constant input to alternating tokens at 0.5.',
     rms_gain='RMS Fourier magnitude across group channels, in output per input unit. Frozen gates do not capture their response to perturbations.',
     supported='Whether the selected position has a valid lag-one pair.')
_conv_effect = dict(lag=_lag, logit_l2='L2 norm of the vocabulary logit change at the selected position, in logit units. Magnitude does not indicate improvement.',
                    delta_nll='Changed minus baseline negative log probability of the next token in nats. Positive means worse.')
_add('convolution_interventions', 'Mute a lag, group or their intersection at the selected output token. Check support before interpreting zero effects.',
     **_conv_effect, supported='Whether the tested lag has a valid pair, using lag one for group removal.')
_add('convolution_receptive_field', 'Zero one source token at the convolution input. This can change gates as well as values, unlike removing a tap.', **_conv_effect)
_samples = 'Number of matched input positions sampled, not independent sequences.'
_cka = 'Centered linear CKA compares sample Gram matrices from zero to one. High similarity does not imply identical channels.'
_rmse = 'Root mean squared difference from matched baseline activations, in activation units. Sensitive to coordinate changes.'
_geometry = dict(samples=_samples, cka=_cka, rank_a='Number of retained principal directions for the first sample space.',
                 rank_b='Number of retained principal directions for the second sample space.',
                 mean_angle_deg='Mean principal angle in degrees between retained sample subspaces. Smaller means closer alignment.',
                 max_angle_deg='Largest principal angle in degrees among paired directions. Extra dimensions are not paired.')
_add('geometry_cross_layer', 'Compare centered residual geometry at aligned positions. Layer zero is the input to the first block.', **_geometry)
_add('geometry_checkpoint', 'Compare the same layer and positions across matched checkpoints. Similar geometry can coexist with large coordinate changes.', **_geometry, rmse=_rmse)
_add('geometry_cka_heatmap', 'Pairwise centered linear CKA from zero to one across layers on matched positions. Higher means more similar geometry.', cka=_cka)
_add('geometry_principal_angles', 'Angles between leading centered sample subspaces. The retained rank is limited by sample size.', samples=_samples,
     angle_deg='Principal angle in degrees, from aligned at zero to orthogonal at 90.')
_add('geometry_channels', 'Channels selected by current uncentered energy, not by change from baseline.', samples=_samples,
     mean='Signed mean channel activation over sampled positions.', std='Population standard deviation of channel activations over sampled positions.',
     rms='Root mean square channel activation across sampled positions, including its offset.', energy_share='Fraction of total uncentered residual energy in this channel.',
     baseline_rms='RMS activation of the same channel and positions at baseline.', rmse=_rmse)
_add('causal_trials', 'Single and paired branch patches scored on recipient targets. Random noise uses clean norm; matched noise uses donor displacement norm.',
     **_patch, displacement='L2 length of the activation change across patched branches in activation units.', interaction=_interaction,
     synthetic_donor='Without aligned donor rows, the donor changes one input token randomly. This is a synthetic control.')
_add('causal_summaries', 'Paired loss contrasts in nats. Bootstrap intervals require independent rows and are missing for one pair.',
     n='Count of paired recipient and donor rows, not bootstrap draws.', mean='Mean paired CE change or interaction in nats. Donor-minus-control contrasts subtract the control within each row.',
     ci_low='Lower endpoint of the 95% paired bootstrap interval for the mean in nats. Requires independent rows.',
     ci_high='Upper endpoint of the 95% paired bootstrap interval for the mean in nats. Requires independent rows.')
_arms = {'donor': 'Replace with the donor activation', 'random': 'Add random noise scaled to the clean activation norm',
         'matched': 'Add random noise matched to the donor displacement norm',
         'donor_minus_random': 'Subtract the clean-norm random control from the donor effect within each row',
         'donor_minus_matched': 'Subtract the displacement-matched random control from the donor effect within each row'}
for _arm, _control in _arms.items():
    for _kind, _effect in [('delta_ce', 'patched minus recipient loss'), ('interaction', 'joint loss change minus both single changes')]:
        _name = f'{_arm}_{_kind}'
        _text = f'{_control}. Mean paired contrast in nats for {_effect}.'
        _add(_name, _text, **dict(_fields['causal_summaries'], mean=_text))

_h = 'Finite-difference step along a unit direction in embedding units. Small steps can amplify roundoff.'
_analytical = 'Backpropagated mean CE gradient dotted with a unit embedding direction, in nats per embedding unit.'
_add('sensitivity_step_sweep', 'Check one continuous embedding occurrence across step sizes. Large steps introduce truncation and tiny steps amplify roundoff.',
     step=_h, analytical=_analytical, numerical='Central difference of mean next-token CE in nats per embedding unit.',
     absolute_error='Absolute gap between analytical and numerical derivatives in nats per embedding unit.',
     relative_error='Absolute error divided by the larger derivative magnitude with a floor of 1e−30. Near-zero slopes can inflate this ratio.')
_add('sensitivity_directional_derivatives', 'Compare backward slopes against projected central logit differences. Perturb one occurrence, not the shared embedding table.',
     step=_h, loss=_ce, analytical=_analytical, gradient_norm='L2 norm of the mean CE gradient at this occurrence in nats per embedding unit.',
     projected_jvp='Logit loss gradient dotted with the numerical logit derivative, in nats per embedding unit. Compare with the analytical slope.',
     jvp_norm='L2 norm of the directional logit derivative across all positions and vocabulary entries, in logits per embedding unit.')
_add('sensitivity_jacobian', 'Power iteration estimates local amplification from one embedding to all logits. Check convergence before comparing estimates.',
     step=_h, sigma='Estimated leading singular value in logits per embedding unit, not a certified upper bound.',
     residual='Norm of the transposed Jacobian applied to the normalized output direction minus sigma times the input direction, in logits per embedding unit. Smaller suggests convergence.')
_add('sensitivity_propagation', 'Per-token response to a positive embedding perturbation. Earlier causal positions should not change.',
     step=_h, logit_delta_norm='L2 change in this token’s logits relative to baseline, in logit units.',
     gain='Logit change norm divided by perturbation size, in logits per embedding unit. Direction-specific, not worst case.',
     linearization_error='L2 difference between actual logit change and step times the central derivative, in logit units.')
_add('meaning_cases', 'Synthetic queries with matching and contrasting references. Surface patterns can influence the comparison.')
_add('meaning_scores', 'Cosine contrasts on fixed synthetic pairs across blocks, final normalization and optional JEPA output. Not evidence of general reasoning.', **_contrast)
_add('meaning_jepa', 'Availability and pooling of the saved JEPA head. Match pooling and EOS handling; unsupported does not mean a zero score.')
for _task, _label in [('quantity', 'Equal versus neighboring arithmetic results'), ('binding', 'Variable values under reordered assignments'),
                      ('logic', 'Equivalent versus different truth tables')]:
    _add('contrast_' + _task, _label + ' compared by cosine similarity, not generated answers.', **_contrast)
_add('mechanisms_sae', 'Sparse autoencoder fitted to discovery FFN outputs. Evaluate reconstruction on independent held-out templates, not the fitting rows.',
     initial_objective='Initial mean per-token objective in normalized units: half squared reconstruction error plus 0.02 times summed codes.',
     objective='Final mean per-token half squared error plus 0.02 times summed codes on normalized discovery data. Lower need not generalize.',
     steps='Number of sparse autoencoder fitting updates.', width='Number of learned sparse features.',
     feature='Index of the feature with highest mean discovery activation, not a semantic label.', dead_features='Number of features never positive on discovery inputs.',
     train_tokens='Number of discovery token activations used for fitting.', held_tokens='Number of held-out token activations evaluated.',
     mse='Mean squared reconstruction error per held-out scalar in squared activation units.',
     explained_variance='One minus held-out squared error divided by centered held-out energy. Negative means worse than predicting the held-out mean.',
     mean_l0='Mean number of positive codes per held-out token. Fewer means sparser.', firing_rate='Fraction of held-out tokens activating the discovery-selected feature.')
_add('mechanisms_interventions', 'Compare full reconstruction with subtracting one feature from native held-out activations. Reconstruction error can itself alter predictions.',
     baseline_ce=_baseline, ce='Held-out mean CE after replacement in nats per target.', delta_ce=_delta, top1_changed=_flip)
_attribution = dict(rank='One-based rank by absolute discovery estimate, fixed for validation.',
                    selected='Whether discovery ranking included this branch in the tested subset.',
                    discovery_estimate='Negative local CE slope from branch scales 0.98 and 1.02 on discovery inputs, in nats per target. Not an exact ablation.',
                    exact_delta_ce='Fully muted minus baseline CE on the indicated family in nats per target. Positive means muting hurt.',
                    absolute_error='Absolute gap between exact ablation and discovery estimate in nats per target. Validation also changes the input family.')
_add('mechanisms_attribution', 'Compare local discovery slopes with full branch ablations. Keep validation templates independent.', **_attribution)
_add('discovery_branches', 'Branch effects on the inputs used for ranking. Check the independent validation family before generalizing.', **_attribution)
_add('validation_branches', 'Held-out branch effects in discovery order. Estimates still come from discovery inputs.', **_attribution)
_add('mechanisms_circuit', 'Mute the discovery-selected subset or its complement within the tested layer. Compare both families; this does not establish a unique circuit.',
     baseline_ce=_baseline, joint_delta_ce='CE change when all selected branches are muted together, in nats per target.',
     complement_delta_ce='CE change when the other branches in this layer are muted, in nats per target.', interaction_ce=_interaction)

_history = dict(step=_step, train_loss='Logged training loss per update. Compare next-token CE in nats only under the same objective and source mix.',
                val_loss='Logged validation loss in nats per target when evaluated. Missing does not mean zero.',
                grad_norm='Logged gradient norm per update. Check loss scaling and clipping policy before comparing.',
                lr='Optimizer learning rate at this update, not the actual parameter displacement.',
                supervised_tokens_step='Supervised target count for this update.', supervised_tokens_total=_total,
                steps_per_sec='Logged optimizer updates per second. Batch sizes can differ.')
_add('history', 'Contiguous training updates after filtering invalid rows and duplicate steps. Check source mix before interpreting trends.', **_history)
_add('latest', 'Most recent valid training update, not a smoothed window.', **_history)
_add('windows', 'Training windows aggregate by supervised tokens for loss and estimated elapsed time for speed.',
     first='First optimizer update in this window.', last='Last optimizer update in this window.', tokens='Total supervised targets in the window.',
     ce='Supervised-token-weighted mean training CE in nats per target. Source mix can shift the average.',
     grad_median='Median logged gradient norm across updates, not token weighted.', grad_max='Largest logged gradient norm in the window. Compare with the median for spikes.',
     tokens_per_second='Supervised targets divided by summed reciprocal update rates, in tokens per second. Estimated, not measured wall time.')
_add('validation', 'Only updates with recorded validation loss. Compare the same evaluation set and settings.', step=_step, ce=_ce)
_add('sources', 'Source intervals grouped by their ending update. Missing intervals can bias source shares.',
     end='Last optimizer update of the reporting window.', weight='Sum of logged supervised token weights for this source.',
     share='Fraction of reported supervised token weight belonging to this source.', ce='Source negative log likelihood sum divided by supervised weight, in nats per weighted target.')
_add('memory_samples', 'Phase samples from the current window in MiB, not continuous peaks. Device free memory and allocator counters have different scopes.',
     min_free_mib='Lowest sampled device free memory in MiB. Other processes can affect it.',
     max_live_mib='Largest sampled live CuPy allocation total in MiB, not a guaranteed peak.',
     max_reserved_mib='Largest sampled CuPy pool reservation in MiB, including cached memory. Growth alone does not prove a leak.')
_add('snapshots', 'Matched snapshots ordered by update. Compare prediction metrics only on identical inputs.', step=_step, tokens=_total, **_vocab, **_prediction)
_add('changes', 'Shared measurements across consecutive snapshots. Compare changes only within the same metric and interval.',
     start='Earlier optimizer update.', end='Later optimizer update.', before='Earlier value in the named metric’s units.',
     after='Later value in the named metric’s units.', delta='Later minus earlier value in the original metric’s units, not a percentage.')
_add('capture', 'Final-normalized hidden activations recorded during sequential decoding. Storage chunks are not independent examples.',
     step=_step, chunk_size='Maximum token rows per stored chunk.', chunks='Number of stored activation chunks.')
_add('statistics', 'Statistics over all final-normalized hidden scalars, pooling tokens and channels, not logits.',
     count='Number of hidden scalar values across all tokens and channels.', mean='Signed mean hidden activation across the full capture.',
     std='Population standard deviation of all hidden activations around the global mean, in activation units.',
     rms='Root mean square of all hidden activations, including the mean offset.', min='Smallest signed hidden activation.', max='Largest signed hidden activation.')
_add('trajectory', 'Final-normalized hidden activations grouped into token bins. Binning can hide individual token spikes; these are not probabilities.',
     rms='Root mean square hidden activation across tokens and channels in this bin. Includes the mean offset.',
     std='Population standard deviation of hidden activations around the bin mean, in activation units.',
     mean='Signed mean hidden activation across tokens and channels in this bin. Opposite signs can cancel.')

_add('benchmark', 'Compare the same task, scoring rules and sampling settings. Timing and exact token repetition are not correctness scores.',
     step=_step, supervised_tokens_total=_total, cross_entropy=_ce, perplexity='Exponential of cross-entropy in nats. Lower is better with matched tokenization.',
     bits_per_byte='Negative log probability in bits per scored byte. Lower is better on the same text.',
     scored_tokens='Number of target tokens scored.', examples='Number of examples evaluated.', exact_accuracy='Fraction of examples with an exact target match.',
     mean_target_tokens='Mean number of target tokens per example.', count='Number of evaluated items in this benchmark group.', task_count='Number of tasks scored.',
     choice_accuracy='Fraction of tasks with the correct choice. Recognition is not free generation.',
     mean_repeated_8gram_rate='Mean per-generation fraction of eight-token windows seen earlier.', mean_distinct_4='Mean per-generation ratio of unique four-token windows to all such windows.',
     repeat_8gram_onset_fraction='Fraction of generations with at least one repeated eight-token sequence.',
     generated_tokens='Number of generated token IDs analyzed, excluding prompt and EOS.',
     first_repeated_8gram_end='Number of generated tokens through the first repeated eight-token window. Missing if none repeats.',
     longest_repeated_span_tokens='Longest exact repeated span in generated tokens. Overlaps count.',
     end_to_end_wall_s='Elapsed request time in seconds, including overhead.',
     end_to_end_tokens_per_s='Completion tokens per wall-clock second, not GPU decode throughput. Counts may be provider reported.',
     prefill_s='Seconds spent processing the prompt before decoding.', decode_s='Seconds spent decoding the completion, excluding prefill.',
     decode_tokens_per_s='Completion tokens per second of decoding, not end-to-end speed.',
     decode_tokens_per_second='Generated tokens per decode second, excluding prefill.', request_tokens_per_second='Generated tokens per second of request time including prefill.',
     generation_prefill_seconds='Prompt processing time in seconds.', native_cuda_graph_generations='Count of generations using native CUDA graphs.',
     reference_count='Number of reference continuations.', reference_scored_tokens='Number of reference target tokens scored.',
     content_token_count='Number of reference tokens classified as content.',
     syntax_or_compile_rate='Fraction passing syntax or compilation among evaluated cases. This does not establish correctness.',
     syntax_or_compile_evaluated='Number of cases checked for syntax or compilation.', unit_test_pass_rate='Fraction passing the test suite among evaluated cases.',
     unit_tests_evaluated='Number of cases evaluated with unit tests.', function_found_rate='Fraction with the requested function detected.',
     nontrivial_body_rate='Fraction with a nontrivial function body. This is a structural check only.',
     original_function_completion_rate='Fraction completing the original function rather than substituting another definition.',
     duplicate_function_definition_rate='Fraction with duplicate function definitions.', functional_known_count='Number of cases with a known functional result.',
     functional_unknown_count='Number of cases without a functional verdict. Unknown is not a pass.',
     generated_static_match_rate='Fraction of generated commands matching static checks, not successful executions.',
     fact_recall_accuracy='Fraction choosing the correct narrative fact.', mean_correct_rank='Mean rank of the correct choice, with one best.',
     mean_correct_choice_score_margin='Mean correct choice score minus best alternative score. Positive favors the answer; units depend on scoring.',
     mean_correct_choice_relative_probability='Mean probability assigned to the correct choice after normalizing over choices only.',
     ladder_complete_rate='Fraction of ladders passing every stage.', mean_passed_prefix='Mean number of consecutive stages passed before the first failure.',
     long_retrieval_ce='Mean negative log probability of the correct retrieval token in nats.', long_retrieval_accuracy='Fraction selecting the correct retrieval candidate, not full-vocabulary accuracy.',
     choice_mean_accuracy='Fraction correct using mean token scores per choice.', choice_sum_accuracy='Fraction correct using summed token scores per choice. Length can affect ranking.',
     mcq_accuracy='Fraction correct in multiple-choice evaluation.', completion_free_accuracy='Fraction correct on free completions.', open_free_accuracy='Fraction correct on open free responses.',
     family_count='Number of evaluated task families.', recognition_generation_gap='Mean-score choice accuracy minus free completion accuracy in fraction units. Positive favors recognition.')
_bench = _fields['benchmark']
for _n in (3, 4, 5, 8):
    _bench[f'distinct_{_n}'] = f'Unique {_n}-token windows divided by all such generated windows. Short samples can inflate diversity.'
    _bench[f'repeated_{_n}gram_rate'] = f'Fraction of generated {_n}-token windows already seen earlier. Exact repeats need not be errors.'
for _prefix, _unit in [('mean_', 'averaged equally across cases'), ('reference_micro_', 'pooled over reference tokens'),
                       ('content_', 'pooled over content tokens')]:
    for _k in (1, 5):
        _bench[f'{_prefix}top{_k}_accuracy'] = f'Fraction of reference targets in the top {_k} predictions, {_unit}.'
    _key = {'mean_': 'mean_reference_nll', 'reference_micro_': 'reference_micro_nll', 'content_': 'content_mean_nll'}[_prefix]
    _bench[_key] = f'Negative log probability in nats per reference token, {_unit}. Lower is better.'
for _status in ('verified_holdout', 'probable_holdout', 'unknown'):
    for _length in (4096, 8192, 65536):
        _bench[f'natural_{_status}_ce_{_length}'] = f'Domain-balanced mean loss in nats per target at {_length} tokens of context. Match contamination status.'
    _bench[f'natural_{_status}_gain_8192_65536'] = 'Domain-balanced loss gain from 8192 to 65536 tokens of context in nats per target. Compare within contamination status.'
_retrieval = dict(accuracy='Fraction choosing the correct candidate at this token distance.',
                  ce='Mean correct-token negative log probability in nats at this distance.',
                  vocab_top1='Fraction ranking the correct token first across the full vocabulary at this distance.',
                  margin='Mean correct score minus best competing candidate score in log units at this distance.',
                  rank='Mean full-vocabulary rank of the correct token at this distance. One is best.',
                  logprob='Mean correct-token log probability in nats at this distance. Higher is better.')


def note(section: str, metric: str | None = None) -> str:
    """Return a tooltip for a known report key, never infer meaning from a suffix alone."""
    if not isinstance(section, str) or (metric is not None and not isinstance(metric, str)):
        return ''
    if re.fullmatch(r'lens_position_\d+', section):
        section = 'lens'
    elif section == 'sensitivity_jacobian_estimate':
        if metric == 'step':
            return 'Power iteration number, not the finite-difference step.'
        section = 'sensitivity_jacobian'
    elif re.fullmatch(r'sensitivity_propagation_direction_\d+', section):
        if metric == 'step':
            return 'Token position for this perturbation direction, not the finite-difference step.'
        section = 'sensitivity_propagation'
    elif section.startswith(('causal_donor_', 'causal_random_', 'causal_matched_', 'meaning_contrast_',
                             'mechanisms_discovery_', 'mechanisms_validation_')):
        section = section.split('_', 1)[1]
    if metric is None:
        return _sections.get(section, '')
    if section == 'benchmark':
        match = re.fullmatch(r'retrieval_([a-z0-9_]+)_\d+', metric)
        if match:
            return _retrieval.get(match[1], '')
    if section == 'geometry_cka_heatmap' and re.fullmatch(r'layer_\d+', metric):
        return _cka
    if section == 'residual_rms_heatmap' and re.fullmatch(r'token_\d+', metric):
        return _residual
    if section in ('convolution_token_lag_heatmap', 'convolution_group_lag_heatmap') and re.fullmatch(r'lag_[1-9]\d*', metric):
        return _sections[section]
    return _fields.get(section, {}).get(metric, '')
