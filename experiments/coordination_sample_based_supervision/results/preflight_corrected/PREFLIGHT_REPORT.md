# Compact preflight

{
  "device": "NVIDIA RTX A6000",
  "initializer_sha256": "7e8ea535cfe99a590c067ef38d442152690488ccd620bf1063040967a3aedfa5",
  "base_sha256": "20b37a9a4d83f5bc252bcf6a2bab37b85baf2490254d3ec100afbf6027949b57",
  "source_motion_ids": [
    "13309",
    "14864"
  ],
  "heldout_motion_ids": [
    "M014280",
    "M000133",
    "000531",
    "M002891"
  ],
  "heldout_indices": [
    0,
    68,
    145,
    254
  ],
  "trainable_parameters": [
    "MARTransformer.0.contact_cross_attn.norm.weight",
    "MARTransformer.0.contact_cross_attn.norm.bias",
    "MARTransformer.0.contact_cross_attn.attention.in_proj_weight",
    "MARTransformer.0.contact_cross_attn.attention.in_proj_bias",
    "MARTransformer.0.contact_cross_attn.attention.out_proj.weight",
    "MARTransformer.0.contact_cross_attn.attention.out_proj.bias",
    "MARTransformer.0.contact_cross_attn.output.weight",
    "MARTransformer.0.contact_cross_attn.output.bias",
    "contact_adapter.state_embedding.weight",
    "contact_adapter.state_position_side.weight",
    "contact_adapter.state_projection.weight",
    "contact_adapter.state_projection.bias",
    "contact_adapter.ordered_state_projection.weight",
    "contact_adapter.ordered_state_projection.bias",
    "DiffMLPs.net.cond_embed.weight",
    "DiffMLPs.net.cond_embed.bias",
    "DiffMLPs.net.final_layer.adaLN_modulation.1.weight",
    "DiffMLPs.net.final_layer.adaLN_modulation.1.bias"
  ],
  "selected_normalized_objective": "mean over examples with valid persistent transitions of mean(||U+W||\u00b2)/(mean(||U||\u00b2+||W||\u00b2)+0.01*reference_component_energy+1e-5)",
  "empirical_sampler": "native direct-xstart p_sample_loop; two MAR passes for differentiable estimator; first pass and reverse prefix detached; final K reverse steps checkpointed; fixed second-pass reveal selection",
  "actual_sampler_K_parity_max_abs": 0.0,
  "restoration_parameters_optimizer_ema_rng": {
    "state": true,
    "rng": true
  },
  "peak_memory_bytes": 4726138880,
  "elapsed_seconds": 27.35432720184326,
  "selected_K": 3,
  "coefficients": {
    "B_one_step": 0.003935132604914503,
    "C_K3": 0.04726601794502127,
    "C_K5": 0.0422534272300982
  },
  "notes": [
    "P0 raw deltas and matching inherited AdamW moments were used. EMA shadow initialized from matching P0 EMA deltas.",
    "All updates were reversible and the final state was checked exactly.",
    "The 2-pass sample is a truncated training surrogate, not a full MAR=18 gradient."
  ]
}
