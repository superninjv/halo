// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "compat.cuh"

// Host descriptors. Only the addresses they contain are passed to kernels;
// the owning model, workspace, cache and drafter keep device storage alive.
// Keep in sync with sglang_trellis/native_plan.py.
struct Box12Projection {
  const uint32_t *words;
  const __half *scales;
  int rows, cols;
};

struct Box12LayerPlan {
  const uint16_t *attn_norm, *q_input_norm, *k_input_norm, *v_input_norm, *mlp_norm;
  Box12Projection wq_du, wk_dv, wv_dv, wr_du, gate_attn, wo_ud;
  const uint16_t *q_l2_clip_scale, *rel_l2_clip_scale;
  const float *k_sconv_weight, *v_sconv_weight;
  const uint16_t *k_sconv_weight_proj, *v_sconv_weight_proj, *k_sconv_static_w, *v_sconv_static_w;
  const uint16_t *rel_logits_proj, *attn_sink_proj;
  const float *attn_sconv, *mlp_sconv;
  const uint16_t *controllers[4][3];  // attn, k, v, mlp; each has down, forget, gate
  const uint16_t *router_weight;
  const float *router_bias;
  const TrellisExpertMeta *gu_metas, *dn_metas;
  const float *tq_signs;
  int is_sliding, is_block_boundary;
};

struct Box12ModelPlan {
  Box12LayerPlan layers[24];
  const uint16_t *embed_norm, *final_norm;
  const float *output_query, *attn_queries[23], *mlp_queries[24], *cross_pass_queries_4[12];
  Box12Projection unembed;
  const __half *tbl_ptrs[4];
  int hidden_size, query_heads, sliding_window, loop_start, loop_end, loop_passes, num_layers;
  float rms_norm_epsilon, query_key_clip, relative_clip, log_scaling_floor, log_scaling_alpha;
  float route_scale, final_logit_cap;
  int sk_b5c_b1, sk_gu_b1, sk_dn_b1;
};

struct Box12VisitCachePlan {
  uint16_t *k_bf16, *v_bf16;
  int8_t *k_i8, *v_i8;
  uint32_t *kv_scales;
  uint32_t *k_pages, *v_pages;
  uint16_t *pk_k_rot, *pk_v_rot;
  float *conv_keys, *conv_values, *conv_attn_out, *conv_exp_out;
  float *cap_keys, *cap_values, *cap_attn_out, *cap_exp_out;
  int is_tq;
  int is_int8_sliding;
};

struct Box12CachePlan {
  Box12VisitCachePlan visits[48];
  const int32_t *page_table;
  const int32_t *slot_indices;  // optional GPU logical row -> physical stream
  int ring_cap, max_seq_len, page_size;
  int num_streams, max_pages_per_stream;
};

struct Box12WorkspacePlan {
  uint16_t *embed_in, *hidden, *pre_hidden, *prev_hidden, *blocks[12], *prev_blocks[6];
  float *res_f32, *dm_f32, *msgs_f32;
  uint16_t *mg_cat, *mg_lr;
  float *mg_out;
  uint16_t *normed_bf16, *q_buf, *k_buf, *v_buf, *rel_buf, *gate_buf;
  uint16_t *k_dyn, *v_dyn, *k_conv, *v_conv, *bias_tbl, *sinks;
  float *part_m, *part_l, *part_o;
  uint16_t *gated_buf, *att_out;
  float *router_scores, *router_keys;
  int32_t *exp_ids;
  float *route_w;
  TrellisDedupPlan *dedup_plan;
  float *part_gu;
  uint16_t *act_bf16;
  float *part_dn;
  uint16_t *exp_out, *final_normed;
  float *part_b5c, *logits;
  int32_t *pos_i32, *seq_len_i32;
  int max_batch, part_bs_cap;
};

struct Box12DraftLayer {
  const uint16_t *input_norm, *post_attn_norm, *qkv_proj, *o_proj, *q_norm, *k_norm, *gu_proj, *down_proj;
  const uint16_t *kv_k, *kv_v;
  int kv_cap, is_local;
};

struct Box12DraftPlan {
  Box12DraftLayer layers[3];
  const uint16_t *anchor_emb, *embed_norm, *mask_embed, *final_norm;
  const uint16_t *markov_dflare_norm, *markov_w_hf, *markov_rnn_bias, *markov_hidden_out_b;
  const uint16_t *markov_w_sp, *markov_w1;
  const uint32_t *fold_words;
  const __half *fold_scales;
  float *x_buf, *res_buf, *h_buf, *qkv_buf, *attn_buf, *gu_buf, *act_buf;
  float *last_taps_dev, *f_rnn_buf, *ctx_proj_buf, *rnn_state, *rnn_latent;
  uint16_t *h_base_bf16;
  float *base_logits, *arg_vals, *part_b5c;
  int32_t *arg_ids, *pos_dev, *prev_tok_dev, *draft_out_dev;
  Box12Projection unembed;
  float alpha[4];
};
