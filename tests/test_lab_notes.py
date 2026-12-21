"""Measurement help must work without a GUI, backend, or checkpoint."""
from devtools.diagnostics.lab_notes import note


def test_report_sections_and_measurements():
    fields = {
        'metadata': 'median_row_rotation_deg elements', 'architecture': 'context width',
        'study_options': '', 'instrumentation': '', 'prediction': 'ce accuracy entropy logit_rms final_norm_rms tokens',
        'vocabulary': 'common_energy centroid_norm directional_pr centered_pr effective_rank dimensions_90',
        'baseline_vocabulary': 'top_share zero_rows', 'centroid_movement': 'relative_change radial orthogonal cosine norm_ratio',
        'tensors': 'rms maximum zero_share nonfinite stable_rank spectral_pr dimensions_90 top_share',
        'gradients': 'grad_weight_ratio grad_weight_cosine rms',
        'branches': 'input_rms normalized_rms output_rms delta_rms delta_input_ratio residual_cosine preceding_delta_cosine token_rms_p99',
        'features': 'samples centered_energy pc1_fraction participation_ratio',
        'heads': 'active_queries coverage selected_positions context_rms transport_mean cancellation transport_distance reconstruction_max_abs entropy effective_keys eligible_keys mean_distance first_eligible_mass peak_mass',
        'sparse_positions': 'eligible_queries mass transport transport_share',
        'feed_forward': 'neurons activation_rms sigmoid_below_01 sigmoid_above_99 zero_neurons below_1pct_layer_rms top_1pct_energy neuron_pr strongest_neuron',
        'convolution': 'lag active_pairs gate_mean gate_rms saturated kernel_mean kernel_rms kernel_negative_fraction output_energy',
        'convolution_outputs': 'output_energy cancellation', 'circuit': 'reference_ce ce delta_ce muted',
        'ablations': 'ce delta_ce interaction_ce top1_changed', 'patching': 'recipient_ce donor_ce patched_ce delta_ce restoration',
        'arithmetic': 'equivalent_cosine hard_negative_cosine ties accuracy mean_margin',
        'lens': 'residual_rms target_probability target_rank ce_nats entropy_nats kl_final_to_lens_nats',
        'residual_rms_heatmap': 'token_27', 'convolution_token_lag_heatmap': 'lag_1', 'convolution_group_lag_heatmap': 'lag_12',
        'convolution_frequency_response': 'rms_gain cycles_per_token', 'convolution_interventions': 'delta_nll logit_l2',
        'convolution_receptive_field': 'delta_nll logit_l2', 'geometry_cross_layer': 'cka rank_a rank_b mean_angle_deg max_angle_deg',
        'geometry_checkpoint': 'cka rmse', 'geometry_principal_angles': 'angle_deg', 'geometry_cka_heatmap': 'layer_0',
        'geometry_channels': 'mean std rms energy_share baseline_rms rmse', 'causal_trials': 'delta_ce displacement interaction',
        'causal_summaries': 'mean ci_low ci_high n', 'meaning_cases': '', 'meaning_jepa': '', 'meaning_scores': 'accuracy mean_margin',
        'sensitivity_step_sweep': 'analytical numerical absolute_error relative_error',
        'sensitivity_directional_derivatives': 'loss gradient_norm analytical projected_jvp jvp_norm',
        'sensitivity_jacobian': 'sigma residual', 'sensitivity_propagation': 'gain linearization_error logit_delta_norm',
        'mechanisms_sae': 'initial_objective objective dead_features mse explained_variance mean_l0 firing_rate',
        'mechanisms_interventions': 'baseline_ce ce delta_ce top1_changed', 'mechanisms_attribution': 'rank discovery_estimate exact_delta_ce absolute_error',
        'mechanisms_circuit': 'joint_delta_ce complement_delta_ce interaction_ce',
        'history': 'train_loss val_loss lr grad_norm supervised_tokens_step supervised_tokens_total steps_per_sec',
        'latest': 'grad_norm', 'windows': 'ce tokens grad_median grad_max tokens_per_second', 'validation': 'ce',
        'sources': 'weight share ce', 'memory_samples': 'min_free_mib max_live_mib max_reserved_mib',
        'snapshots': 'tokens ce common_energy', 'changes': 'before after delta', 'capture': 'chunks chunk_size',
        'statistics': 'count mean std rms min max', 'trajectory': 'rms std mean',
        'benchmark': 'perplexity cross_entropy bits_per_byte exact_accuracy reference_micro_top5_accuracy retrieval_vocab_top1_16000 natural_unknown_ce_8192 recognition_generation_gap decode_tokens_per_s end_to_end_wall_s distinct_3 repeated_8gram_rate',
    }
    for section, names in fields.items():
        for metric in [None, *names.split()]:
            text = note(section, metric)
            assert text and text.endswith('.') and len(text.split('. ')) <= 3, (section, metric)
            assert not any(c in text for c in '\n<>`')


def test_generated_groups():
    assert note('lens_position_42', 'ce_nats') == note('lens', 'ce_nats')
    assert note('sensitivity_jacobian_estimate', 'sigma') == note('sensitivity_jacobian', 'sigma')
    assert 'Token position' in note('sensitivity_propagation_direction_1', 'step')
    for task in ('quantity', 'logic', 'binding'):
        assert 'half' in note('contrast_' + task, 'accuracy')
        assert note('meaning_contrast_' + task, 'mean_margin')
    for family in ('discovery', 'validation'):
        assert note(family + '_branches', 'exact_delta_ce')
        assert note('mechanisms_' + family + '_branches', 'discovery_estimate')
    for arm in ('donor', 'matched', 'random', 'donor_minus_random', 'donor_minus_matched'):
        for contrast in ('delta_ce', 'interaction'):
            group = f'{arm}_{contrast}'
            assert 'nats' in note(group, 'mean')
            assert note('causal_' + group) == note(group)


def test_context_and_controls():
    assert 'bin' in note('trajectory', 'mean') and 'paired' in note('causal_summaries', 'mean')
    assert 'gradient' in note('gradients', 'rms') and 'weight' in note('tensors', 'rms')
    assert 'embedding' in note('sensitivity_step_sweep', 'absolute_error')
    assert 'ablation' in note('mechanisms_attribution', 'absolute_error')
    assert 'recipient target' in note('causal_trials', 'donor_ce')
    assert 'displacement' in note('donor_minus_matched_delta_ce', 'mean')
    assert 'bootstrap' in note('causal_summaries', 'ci_low')
    assert 'MiB' in note('memory_samples', 'max_reserved_mib')
    assert 'wall' in note('benchmark', 'end_to_end_tokens_per_s')


def test_unknown_keys_do_not_inherit_unrelated_notes():
    for section, metric in [('unknown', 'mean'), ('metadata', 'checkpoint'), ('metadata', 'schema'),
                            ('trajectory', 'seed'), ('lens_position_bad', 'ce_nats'), ('heads', 'accuracy'),
                            ('meaning_donor_delta_ce', 'mean'), ('benchmark', 'retrieval_unknown_128'),
                            ('geometry_channels', 'layer_1'), ('causal_trials', 'component')]:
        assert note(section, metric) == '', (section, metric)
    assert note('unknown') == ''
