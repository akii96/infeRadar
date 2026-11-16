# AITER: PR digest (2026-11-12 to 2026-11-16)

_90 merged, 118 newly opened - source ROCm/AITER, generated 2026-11-16T00:53:21Z_

## TL;DR
- **DeepSeek (V4.1 Flash/Pro) got the most model attention**, followed by Qwen, Kimi, and MiniMax. Merged work covers gfx1250 MegaMoE/grouped-MoE tuning and the DSv4.1 sparse-MLA prefill kernels. Newly opened work adds MegaMoEV2 EP4/EP8 and an NVFP4 MLA decode path.
- **Biggest perf work is attention and MLA**: gfx950 MLA v4 prefill moved from 16mx8 to 32mx4 tiles, and the sparse-prefill tile stream was restructured. Sol-Attn landed Triton/Gluon and ASM/HIP kernels, and FlyDSL `pa_decode` gained MTP4 verify and K/V streaming on gfx942/gfx950/gfx1250.
- **MoE and quantization**: the flagship MegaMoE EP internode kernel merged, plus MXFP4 deterministic mode, row-strided MXFP4 activations, A4W4 stage-2 LDS epilogue and many FP8/MXFP4 config rows. Open PRs add several opus GEMMs and a fused TP MXFP4/MXFP8 MoE.
- **Direction**: gfx1250 (MI455-class) bring-up is the main thread, with 62 PRs touching it, alongside gfx950 tuning and a plugin-routing RFC (#7240). A cluster of open PRs hardens GEMMs against operands of 4 GiB or more.

## Most important PRs
**[#7297](https://github.com/ROCm/aiter/pull/7297) — MegaMoE EP internode implementation (FlyDSL, gfx950)**
Merged. Adds expert-parallel MoE with internode communication as a single persistent FlyDSL kernel, with FP4/FP8 quant paths and CI. It is the base for the MegaMoEV2 work now open ([#7867](https://github.com/ROCm/aiter/pull/7867), [#7968](https://github.com/ROCm/aiter/pull/7968)).

**[#7784](https://github.com/ROCm/aiter/pull/7784) — gfx950 MLA v4 prefill: 16mx8 → 32mx4 kernels**
Merged. Replaces the ASM prefill kernels with larger 32mx4 tiles, a net reduction of about 1,450 lines. This targets prefill throughput for DeepSeek-style MLA.

**[#6821](https://github.com/ROCm/aiter/pull/6821) — fused_norm_rope_att_rope_cast HIP kernel**
Merged. Fuses norm, RoPE and cast ahead of attention/MLA into one JIT kernel, cutting launches and memory round-trips.

**[#7794](https://github.com/ROCm/aiter/pull/7794) / [#7729](https://github.com/ROCm/aiter/pull/7729) — Sol-Attn gfx950 kernels and Triton/Gluon block pooling**
Merged. Adds the ASM/HIP kernels plus the Triton/Gluon block-pooling, routing and low-rank tilt factors for the new Sol-Attn attention variant.

**[#7919](https://github.com/ROCm/aiter/pull/7919) — gfx1250 grouped MoE GEMM1 prefill opts absorbed into mega stage-1 (DeepSeek)**
Merged. Folds the grouped-GEMM prefill optimizations into the fused MegaMoE stage-1 for DSV4.1 EP, with matching tuning rows.

## More changes by area

<details>
<summary>Performance (14)</summary>

- [#7700](https://github.com/ROCm/aiter/pull/7700) FlyDSL pa_decode: gfx950 fused BF16 MTP4 verify tile, load scheduling, lean FP8 MTP4; extended to gfx942
- [#7709](https://github.com/ROCm/aiter/pull/7709) pa_decode gfx942 schedule tuning (K/V streaming, latency hiding, grid policies)
- [#7858](https://github.com/ROCm/aiter/pull/7858) pa_decode K/V streaming, MTP query split, sparse split-major on gfx950
- [#7619](https://github.com/ROCm/aiter/pull/7619) gfx1250 PA decode: wider softmax steps, shared clusters, wave-pair MTP4 for MiniMax-M3
- [#7432](https://github.com/ROCm/aiter/pull/7432) gfx1250 LL two-shot all-reduce for 1 MiB+ messages
- [#7724](https://github.com/ROCm/aiter/pull/7724) gfx1250 gather_kv_b_proj writes FP8 K/V with caller descales
- [#7573](https://github.com/ROCm/aiter/pull/7573) gfx1250 Mega-MHC: XCD-local and clustered split tiles
- [#7239](https://github.com/ROCm/aiter/pull/7239) pipelined fused GDN decode kernel with ba partials reduction
- [#7664](https://github.com/ROCm/aiter/pull/7664) MegaMoE bf16-wire combine reduce reads inputs directly
- [#7878](https://github.com/ROCm/aiter/pull/7878) enable small-k row top-k on gfx1250
- [#7022](https://github.com/ROCm/aiter/pull/7022) fp8_mqa_logits no longer recompiles per batch size on gfx950
- [#7683](https://github.com/ROCm/aiter/pull/7683) unified attention: improved sliding-window masking on gfx950
- [#7591](https://github.com/ROCm/aiter/pull/7591) GEMM GRID_MN computed at runtime instead of constexpr
- [#7889](https://github.com/ROCm/aiter/pull/7889) benchmarking for padding mode

</details>

<details>
<summary>Kernels & attention (15)</summary>

- [#7584](https://github.com/ROCm/aiter/pull/7584) group/varlen and sliding-window support in the hd128 opus forward
- [#6958](https://github.com/ROCm/aiter/pull/6958) nvfp4 index key cache for the MSA indexer (decode and prefill scores)
- [#7702](https://github.com/ROCm/aiter/pull/7702) build gfx1250 MLA v4 sparse prefill from in-tree sources
- [#7407](https://github.com/ROCm/aiter/pull/7407) gfx1250 MLA v4.1 a8w4 fused sparse prefill kernel
- [#7897](https://github.com/ROCm/aiter/pull/7897) gfx950 MLA sparse prefill walks prefix and extend as one tile stream
- [#6972](https://github.com/ROCm/aiter/pull/6972) DCP mailbox query gather and LSE combine (FlyDSL)
- [#6784](https://github.com/ROCm/aiter/pull/6784) gfx1250 pa decode update and tuning (Gluon)
- [#7506](https://github.com/ROCm/aiter/pull/7506) gfx950 fp8 varlen MHA forward for MLA prefill
- [#7228](https://github.com/ROCm/aiter/pull/7228) fused a16w16 GEMM with separate tile and split-K per output
- [#6960](https://github.com/ROCm/aiter/pull/6960) all_gather_lastdim_add added to custom all-reduce
- [#6779](https://github.com/ROCm/aiter/pull/6779) fused_qkv_split_qk_norm_rope_cache: MRoPE, shuffled KV layout, optional outputs
- [#7517](https://github.com/ROCm/aiter/pull/7517) fp8_mqa_logits with caller-owned and packed output
- [#6842](https://github.com/ROCm/aiter/pull/6842) sigmoid output gate in pa_decode_gluon
- [#7133](https://github.com/ROCm/aiter/pull/7133) gfx1250 asm MLA decode KV layout written from fused_qk_rope_cat_and_cache_mla
- [#7758](https://github.com/ROCm/aiter/pull/7758) shorter gfx950 hd128/hd256 prologue for Mha v4

</details>

<details>
<summary>MoE & quantization (17)</summary>

- [#7726](https://github.com/ROCm/aiter/pull/7726) optimize gfx1250 grouped MoE prefill and DSR1 EP tuning
- [#5899](https://github.com/ROCm/aiter/pull/5899) gfx1250 MegaMoE stage-1 fused kernel for DSV4.1 Flash EP2/EP4
- [#7960](https://github.com/ROCm/aiter/pull/7960) tune DSV4.1 Flash EP4 configs, large-token CSV fallback
- [#6583](https://github.com/ROCm/aiter/pull/6583) deterministic mode for MXFP4 fused_moe
- [#7769](https://github.com/ROCm/aiter/pull/7769) A4W4 MoE stage 2 LDS-staged scatter epilogue, tuned for M3.1
- [#7599](https://github.com/ROCm/aiter/pull/7599) gfx950 FP8 block-scale CK 2-stage rows for 11 MoE shapes
- [#7218](https://github.com/ROCm/aiter/pull/7218) tuned GEMM and fused-MoE configs for MI350P
- [#7993](https://github.com/ROCm/aiter/pull/7993) MXFP4 inline-sort MoE reads row-strided hidden_states
- [#7500](https://github.com/ROCm/aiter/pull/7500) FlyDSL MoE row-strided MXFP4 activations
- [#7653](https://github.com/ROCm/aiter/pull/7653) mxfp4_moe_sort keeps last row's tail scales when model_dim/32 is not a multiple of 4
- [#7136](https://github.com/ROCm/aiter/pull/7136) fix CK-Tile MXFP4 MoE stage1 split-k for unaligned or padded K
- [#7875](https://github.com/ROCm/aiter/pull/7875) route fused_dual_rmsnorm_mxfp8_quant
- [#7908](https://github.com/ROCm/aiter/pull/7908) fused_clamp_act_mul: guard Triton quant tile width
- [#6981](https://github.com/ROCm/aiter/pull/6981) MXFP4 MoE coverage for Qwen3.5-397B TP4
- [#7463](https://github.com/ROCm/aiter/pull/7463) split MXFP6 GEMM launches whose output exceeds 2 GiB
- [#7462](https://github.com/ROCm/aiter/pull/7462) optimize gfx950 MXFP6 GEMMs for Ideogram DiT shapes
- [#7765](https://github.com/ROCm/aiter/pull/7765) fix aot/flydsl/mxfp4_moe.py test

</details>

<details>
<summary>Model support & tuning configs (16)</summary>

- [#5500](https://github.com/ROCm/aiter/pull/5500) GLM-5.3-Flash a8w8 blockscale fused-MoE configs for gfx942
- [#7169](https://github.com/ROCm/aiter/pull/7169) Kimi-K3 gfx950 BF16 GEMM rows
- [#7842](https://github.com/ROCm/aiter/pull/7842) Qwen3.5 GDN input-projection a8w8 blockscale tunings for gfx942
- [#7851](https://github.com/ROCm/aiter/pull/7851) port BF16/FP16 TDM GEMM into the AITER tuner (gfx1250, Qwen)
- [#7915](https://github.com/ROCm/aiter/pull/7915) gfx942 FMoE rows for Muse Spark PTPC FP8 under EP
- [#7414](https://github.com/ROCm/aiter/pull/7414) retune MiniMax-M3.1 TP4 A16W4 decode rows
- [#7335](https://github.com/ROCm/aiter/pull/7335) Qwen3.5-397B FlyDSL rows for the 528-row router GEMM
- [#7829](https://github.com/ROCm/aiter/pull/7829) M=8320 MiniMax-M3 MXFP8 GEMM rows
- [#7656](https://github.com/ROCm/aiter/pull/7656) DSv4.1 gfx950 FP8 fused_moe TP4 prefill retune
- [#7951](https://github.com/ROCm/aiter/pull/7951) gfx1250 HIP kernel for KDA ReplaySSM decode/verify (open)
- [#7975](https://github.com/ROCm/aiter/pull/7975) gfx1250 ReplaySSM KDA verify (open)
- [#7916](https://github.com/ROCm/aiter/pull/7916) gfx1250 KDA decode with cached launch and packed write-back (open)
- [#7990](https://github.com/ROCm/aiter/pull/7990) gfx1250 Gluon KDA gating kernel (open)
- [#7992](https://github.com/ROCm/aiter/pull/7992) gfx1250 ReplaySSM KDA verification (open)
- [#7847](https://github.com/ROCm/aiter/pull/7847) MI455 Qwen3.8 perf (open)
- [#7893](https://github.com/ROCm/aiter/pull/7893) Qwen3.8-Flash-Next BF16 TP4 GEMM rows for 304 CUs (open)

</details>

<details>
<summary>Parallelism & scheduling (8)</summary>

- [#7861](https://github.com/ROCm/aiter/pull/7861) gfx1250 lamport allgather (open)
- [#7927](https://github.com/ROCm/aiter/pull/7927) gfx1250 lamport allreduce (open)
- [#7937](https://github.com/ROCm/aiter/pull/7937) gfx1250 two-shot all-reduce with 16-byte Lamport lines (open)
- [#7943](https://github.com/ROCm/aiter/pull/7943) DCP mailbox combine with untagged sentinel mailbox and runtime token count (open)
- [#7945](https://github.com/ROCm/aiter/pull/7945) per-token quant on Gluon all-reduce (open)
- [#7859](https://github.com/ROCm/aiter/pull/7859) MegaMoE EP as one persistent kernel (open)
- [#7989](https://github.com/ROCm/aiter/pull/7989) Kimi EP32 M4096 tuning (open)
- [#7723](https://github.com/ROCm/aiter/pull/7723) test_custom_allreduce_lamport prints one PASS/FAIL line per case

</details>

<details>
<summary>Open: MegaMoEV2, MoE and GEMM kernels (28)</summary>

- [#7867](https://github.com/ROCm/aiter/pull/7867) MegaMoEV2 EP4 V4.1-Flash: fix large-input scale-load fault, faster decode
- [#7968](https://github.com/ROCm/aiter/pull/7968) MegaMoEV2 small and large routes for DSV4.1-Flash EP8
- [#7921](https://github.com/ROCm/aiter/pull/7921) grouped MoE GEMM1 opts into mega (gfx1250)
- [#7918](https://github.com/ROCm/aiter/pull/7918) MoE stage 1 XCD remap over valid rows only
- [#7917](https://github.com/ROCm/aiter/pull/7917) MoE v2 stage 2 skips inter_dim padding
- [#7940](https://github.com/ROCm/aiter/pull/7940) streaming loads for large FP8 stage-2 reductions
- [#7941](https://github.com/ROCm/aiter/pull/7941) single-launch fused TP MXFP4/MXFP8 MoE plus device-SDMA op
- [#7950](https://github.com/ROCm/aiter/pull/7950) MoE reduce drops padded slots
- [#7949](https://github.com/ROCm/aiter/pull/7949) fix fp8 route-out scale group for tile_n=128
- [#7980](https://github.com/ROCm/aiter/pull/7980) keep CK split-K under swiglu_limit
- [#7888](https://github.com/ROCm/aiter/pull/7888) fused_moe_2stages respects metadata.run_1stage
- [#7938](https://github.com/ROCm/aiter/pull/7938) generate MXFP4 MoE aux kernels for (64, 4096, 4096, 2)
- [#7973](https://github.com/ROCm/aiter/pull/7973) fix S1F M256 wave layout
- [#7979](https://github.com/ROCm/aiter/pull/7979) opus mxfp4 bpreshuffle NT GEMM
- [#7983](https://github.com/ROCm/aiter/pull/7983) opus gfx950 a4w4 no-shuffle NT GEMM
- [#7933](https://github.com/ROCm/aiter/pull/7933) opus gfx950 a16w16 NT/NN/TT/TN GEMM
- [#7931](https://github.com/ROCm/aiter/pull/7931) gfx950 ring GEMM for the DSv4.1 router
- [#7855](https://github.com/ROCm/aiter/pull/7855) batched mxfp8 GEMM with fused quant epilogue
- [#7929](https://github.com/ROCm/aiter/pull/7929) reduce TDM split-K sync overhead (gfx1250)
- [#7904](https://github.com/ROCm/aiter/pull/7904) prune gfx1250 TDM GEMM tuning search space
- [#7868](https://github.com/ROCm/aiter/pull/7868) 32x32 compute GEMM padding and DSv4.1 prefill tuning
- [#7956](https://github.com/ROCm/aiter/pull/7956) close MXFP8 bpreshuffle GEMM gap vs ASM on gfx1250
- [#7988](https://github.com/ROCm/aiter/pull/7988) tune MXFP8 bpreshuffle GEMM on gfx1250
- [#7966](https://github.com/ROCm/aiter/pull/7966) gfx942 a16w4 optional STRIP16 weight layout
- [#7964](https://github.com/ROCm/aiter/pull/7964) gfx942 a16w4 fp16 B operand with e8m0 scale folded in
- [#7965](https://github.com/ROCm/aiter/pull/7965) gfx942 a16w4 tuned prefill launch configs
- [#7846](https://github.com/ROCm/aiter/pull/7846) light Triton topk_gating for 384-expert sqrtsoftplus routing
- [#7922](https://github.com/ROCm/aiter/pull/7922) single-wave topk_gating for wave32 (gfx1250)

</details>

<details>
<summary>Open: attention, MLA and decode (26)</summary>

- [#7870](https://github.com/ROCm/aiter/pull/7870) Muse Spark one-launch mega attention kernel (TP4, gfx950)
- [#7864](https://github.com/ROCm/aiter/pull/7864) pa_decode K/V streaming, MTP query split, sparse split-major (gfx950)
- [#7923](https://github.com/ROCm/aiter/pull/7923) pa_decode MXFP4 K/V on gfx1250
- [#7869](https://github.com/ROCm/aiter/pull/7869) skip re-checking repeated gfx1250 pa_decode calls
- [#7987](https://github.com/ROCm/aiter/pull/7987) gfx1250 R1 NVFP4 MLA decode and cache producers
- [#7957](https://github.com/ROCm/aiter/pull/7957) DSv4.1 indexer radix top-k prefilter
- [#7891](https://github.com/ROCm/aiter/pull/7891) sparse_mla_fwd wiring for 640-B aligned format (GFX12)
- [#7997](https://github.com/ROCm/aiter/pull/7997) optional fused Q RoPE and fp8 cast in sparse_mla_fwd
- [#7899](https://github.com/ROCm/aiter/pull/7899) sparse_mla_dsv4_train chunked backward with fp32 dQ
- [#7898](https://github.com/ROCm/aiter/pull/7898) retune sparse_mla_dsv4_train forward for gfx942
- [#7876](https://github.com/ROCm/aiter/pull/7876) wave-per-head MLA reduce for wave32
- [#7913](https://github.com/ROCm/aiter/pull/7913) MLA PS1 multi-token decode as several qo tiles
- [#7914](https://github.com/ROCm/aiter/pull/7914) run kn_mla_reduce_v1_wide on wave32 GPUs
- [#7946](https://github.com/ROCm/aiter/pull/7946) FP8 varlen ASM prefill key splitting for under-filled GPUs
- [#7934](https://github.com/ROCm/aiter/pull/7934) update gfx1250 MLA V4.1 kernel
- [#7939](https://github.com/ROCm/aiter/pull/7939) gfx950 hd256 BF16 Mha v4 kernel
- [#7942](https://github.com/ROCm/aiter/pull/7942) Mha v4 kv_splits="auto" from a wave-rounding cost model
- [#7985](https://github.com/ROCm/aiter/pull/7985) gfx950 unified attention block-table preload and explicit FMA
- [#7958](https://github.com/ROCm/aiter/pull/7958) public gfx950 Gluon gate predicate for unified_attention
- [#7953](https://github.com/ROCm/aiter/pull/7953) IOD-local KV cache and LM head placement (gfx1250)
- [#7890](https://github.com/ROCm/aiter/pull/7890) remove padding copies from gfx1201 attention
- [#7895](https://github.com/ROCm/aiter/pull/7895) transposed V loads in gfx1201 Flash Attention
- [#7896](https://github.com/ROCm/aiter/pull/7896) remove unused fused_atomic/split modes from MHA dao_ai backward
- [#7900](https://github.com/ROCm/aiter/pull/7900) rot_bufs and do_bench_aiter_triton support for PA_DECODE
- [#7906](https://github.com/ROCm/aiter/pull/7906) Flashkda k2 pipelined pass doc
- [#7925](https://github.com/ROCm/aiter/pull/7925) mqa_logits_mxfp4 op test times and checks the public API

</details>

<details>
<summary>Hardware & arch configs (16)</summary>

- [#7978](https://github.com/ROCm/aiter/pull/7978) gfx1150 gemm_a16w16_persistent configs
- [#7998](https://github.com/ROCm/aiter/pull/7998) tune gfx1150 unified_attention
- [#7994](https://github.com/ROCm/aiter/pull/7994) tune gfx1150 MHA forward
- [#7986](https://github.com/ROCm/aiter/pull/7986) gfx1150 grouped GEMM config
- [#7977](https://github.com/ROCm/aiter/pull/7977) gfx1150 mla_decode_rope config
- [#7976](https://github.com/ROCm/aiter/pull/7976) gfx1150 extend_attention config
- [#7843](https://github.com/ROCm/aiter/pull/7843) gfx1201 ff_a16w16_fused configs
- [#7845](https://github.com/ROCm/aiter/pull/7845) gfx1201 grouped GEMM config
- [#7852](https://github.com/ROCm/aiter/pull/7852) gfx1201 mla_decode_rope config
- [#7873](https://github.com/ROCm/aiter/pull/7873) gfx1201 extend_attention config
- [#7887](https://github.com/ROCm/aiter/pull/7887) retune gfx1250 96-CU bf16 GEMMs for Kimi-K2 TP8 prefill
- [#7962](https://github.com/ROCm/aiter/pull/7962) gfx1250 gemm_a16w16 N=32768 K=512 config (DeepSeek kv_b_proj)
- [#7907](https://github.com/ROCm/aiter/pull/7907) drop ambiguous no-B batched_gemm_bf16 decode configs
- [#7905](https://github.com/ROCm/aiter/pull/7905) recover three gfx950 regressions from the LLVM bump
- [#7866](https://github.com/ROCm/aiter/pull/7866) retune dsv4 BF16 GEMM configs
- [#7944](https://github.com/ROCm/aiter/pull/7944) remove unaligned MI350P GEMM tuning rows

</details>

<details>
<summary>API & serving / plugin routing (13)</summary>

- [#7807](https://github.com/ROCm/aiter/pull/7807) RFC #7240: route the three attention entry points frameworks call
- [#7850](https://github.com/ROCm/aiter/pull/7850) RFC #7240: routed op as opaque node
- [#7848](https://github.com/ROCm/aiter/pull/7848) RFC #7240: build plugin config snapshot at import
- [#7791](https://github.com/ROCm/aiter/pull/7791) RFC #7240: route MLA sparse prefill where public spellings converge
- [#7854](https://github.com/ROCm/aiter/pull/7854) RFC #7240: route three remaining DSV4.1 ops
- [#7881](https://github.com/ROCm/aiter/pull/7881) register routable ops and gate the rest
- [#7874](https://github.com/ROCm/aiter/pull/7874) route topk_gating and top_k_per_row_decode as custom ops
- [#7926](https://github.com/ROCm/aiter/pull/7926) fix auto_functionalized_v2 assert with explicit mutates_args
- [#6689](https://github.com/ROCm/aiter/pull/6689) route sp_qkv_fused v1
- [#7954](https://github.com/ROCm/aiter/pull/7954) route a2a_gemm_fused v1 with a pure-torch reference (open)
- [#7959](https://github.com/ROCm/aiter/pull/7959) size persistent split buffers by planned q tile in mla_decode_fwd (open)
- [#7924](https://github.com/ROCm/aiter/pull/7924) compile mxfp8_128 GEMMs whose scale-B tile is one element
- [#7920](https://github.com/ROCm/aiter/pull/7920) pass arg_scale_out on every cached launch_gemm_a8w8 launch

</details>

<details>
<summary>Bugfixes (29)</summary>

- [#6091](https://github.com/ROCm/aiter/pull/6091) fix non-uniform query offsets after MLA head folding
- [#7872](https://github.com/ROCm/aiter/pull/7872) fix MLA PS-mode NaN when KV page 0 holds NaN data
- [#7812](https://github.com/ROCm/aiter/pull/7812) gfx1250 paged FP8 MQA logits read padded index rows
- [#6951](https://github.com/ROCm/aiter/pull/6951) fix Triton A8W8 per-token preshuffled GEMM
- [#7892](https://github.com/ROCm/aiter/pull/7892) fix Nightly FlyDSL AOT replay on torch 2.9.1
- [#7903](https://github.com/ROCm/aiter/pull/7903) fix nvfp4 prefill multi-arch wheel build
- [#5793](https://github.com/ROCm/aiter/pull/5793) bound K/V loads in non-paged split-K tail of Triton FA decode
- [#7518](https://github.com/ROCm/aiter/pull/7518) int64 strides in MHA prefill attn_fwd
- [#7871](https://github.com/ROCm/aiter/pull/7871) guard gfx1250 scheduling hints on older Triton
- [#7884](https://github.com/ROCm/aiter/pull/7884) apply scale_a/scale_b in BF16 tgemm.mm (open)
- [#7885](https://github.com/ROCm/aiter/pull/7885) tgemm.mm falls back instead of reusing tuned row past 4 GiB (open)
- [#7883](https://github.com/ROCm/aiter/pull/7883) make gfx950 bf16 and a4w4 ASM GEMMs exact past 4 GiB (open)
- [#7879](https://github.com/ROCm/aiter/pull/7879) reject gfx950 FlyDSL GEMM operands of 4 GiB or more (open)
- [#7894](https://github.com/ROCm/aiter/pull/7894) refuse A16W16 operands of 4 GiB or more on kernels without 64-bit addressing (open)
- [#7880](https://github.com/ROCm/aiter/pull/7880) fix unwritten output tiles in gfx950 A16W16 GEMM (open)
- [#7882](https://github.com/ROCm/aiter/pull/7882) reject K not a multiple of CKTile flatmm warp-tile K (open)
- [#7910](https://github.com/ROCm/aiter/pull/7910) keep gemm_afp4wfp4 BLOCK_SIZE_K a divisor of K (open)
- [#7909](https://github.com/ROCm/aiter/pull/7909) use native MI350 Q32 kernel for BF16 QH128 (open)
- [#7912](https://github.com/ROCm/aiter/pull/7912) fix LDS race in kn_mla_reduce_v1 massive path (open)
- [#7995](https://github.com/ROCm/aiter/pull/7995) empty MLA decode work item gets no weight in mla_reduce_v1 (open)
- [#7865](https://github.com/ROCm/aiter/pull/7865) rebuild gfx950 FP8 GQA16 split kernel (open)
- [#7844](https://github.com/ROCm/aiter/pull/7844) fix paged-KV kernel filters in cmdGenFunc_mha_varlen_fwd (open)
- [#7984](https://github.com/ROCm/aiter/pull/7984) MHAv4 rejects a missing sparse row before quantizing (open)
- [#7952](https://github.com/ROCm/aiter/pull/7952) 64-bit offsets in fused_qk_rope_cat_and_cache_mla (open)
- [#7970](https://github.com/ROCm/aiter/pull/7970) stabilize and parallelize gfx1250 BF16 RoPE (open)
- [#7971](https://github.com/ROCm/aiter/pull/7971) stabilize gfx1250 BF16 RoPE rounding (open)
- [#7936](https://github.com/ROCm/aiter/pull/7936) return per-row quant vectors by value instead of dangling pointers (open)
- [#7996](https://github.com/ROCm/aiter/pull/7996) causal conv1d prefill accepts strided index views (open)
- [#7963](https://github.com/ROCm/aiter/pull/7963) Kimi-K3 TP8 grouped MoE stage-2 k-tile fit (open)

</details>

<details>
<summary>More tuning configs (open) (9)</summary>

- [#7981](https://github.com/ROCm/aiter/pull/7981) GLM-5.3 gfx950 FP8 fused_moe swiglu_limit=10 rows
- [#7961](https://github.com/ROCm/aiter/pull/7961) Kimi-K2 a4w4 MoE rows for gfx1250
- [#7955](https://github.com/ROCm/aiter/pull/7955) DSV4-Pro EP4 grouped GEMM2 tune at token 8192/16384
- [#7932](https://github.com/ROCm/aiter/pull/7932) MiMo V2.6 A8W8 prefill configs for gfx950
- [#7901](https://github.com/ROCm/aiter/pull/7901) tune conc 256/128 for qwen3.8-flash
- [#7902](https://github.com/ROCm/aiter/pull/7902) tune gfx1250 Gluon A4W4 MoE prefill GEMM1 BLOCK_N
- [#7893](https://github.com/ROCm/aiter/pull/7893) see Model support
- [#7935](https://github.com/ROCm/aiter/pull/7935) cover V4.1 sliding windows in ASM test with host-selected splits
- [#7802](https://github.com/ROCm/aiter/pull/7802) time mha_v4 Sol-Attn rows in op_benchmarks

</details>

<details>
<summary>Tests, CI & build (12)</summary>

- [#7636](https://github.com/ROCm/aiter/pull/7636) auto-update split test times
- [#7930](https://github.com/ROCm/aiter/pull/7930) FFM Triton falls back to main when suite ref is gone
- [#7568](https://github.com/ROCm/aiter/pull/7568) install amd-mori 1.2.5 for multi-GPU tests
- [#6839](https://github.com/ROCm/aiter/pull/6839) RotatingBufferBench support for unified attention
- [#6684](https://github.com/ROCm/aiter/pull/6684) RotatingBufferBench support for DeepSeek kernels
- [#7849](https://github.com/ROCm/aiter/pull/7849) re-enable single-node multi-GPU MoE tests (open)
- [#7947](https://github.com/ROCm/aiter/pull/7947) run Flash Attention CI when its benchmark changes (open)
- [#7911](https://github.com/ROCm/aiter/pull/7911) use amd-triton from public PyPI (open, do not merge)
- [#7862](https://github.com/ROCm/aiter/pull/7862) 8-GPU CI jobs on DPX runners (open, do not merge)
- [#7974](https://github.com/ROCm/aiter/pull/7974) CI OIDC audience probe (open)
- [#7942](https://github.com/ROCm/aiter/pull/7942) see attention
- plus other minor CI updates

</details>

---
_Generated by inferadar-summarize from the committed changelog JSON (AITER.json), the deterministic source of truth. This file mentions no users and notifies no PRs._
<!-- inferadar-source-sha256: af41a2d261815ca1d5bb3f53c176372b052c1795bb6b129304dbb1348a8aeee7 -->
