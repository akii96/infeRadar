# vllm: PR digest (2026-11-12 to 2026-11-16)

_273 merged, 470 newly opened - source vllm-project/vllm, generated 2026-11-16T01:11:08Z_

## TL;DR
- **DeepSeek V4/V4.1 got the most model-labelled attention (43 labels), mostly ROCm MI355X work.** Merged work fused the mHC seams into AITER's single-launch Mega-MHC kernel, added FP8 tensor-scale KV for sparse MLA, sharded the sparse-indexer decode rows across TP, and moved dense MXFP8 GEMMs onto FlyDSL kernels. NVIDIA got DeepGEMM warmup and arbitrary pipeline-stage partitions.
- **MoE and quantization perf were the main kernel wins.** Merged: SM90 block-FP8 MegaMoE via FlashInfer MoE-EP, DeepGEMM Mega MoE with MXFP4 experts on SM90, SM107 NVFP4 CuTe-DSL MoE, and BF16 MegaMoE for GLM-5.3. Newly opened: DeepGEMM MegaMoE on SM120 and native NVFP4 MoE on gfx942.
- **GLM-5.3-Flash, Kimi K3.1 and MiniMax-M3 are the busiest unlabelled-model families.** Merged GLM-5.3-Flash work includes HiSparse support, FlashInfer mega-mHC, and `latency_specialized` on by default (reported +27% E2E throughput).
- **Direction:** large new model landings (Mistral Large 4; Inkling 2 Small is still open), a KV-cache rework toward allocation policy and extensible caches, KV offload and connector hardening, spec-decode and pipeline-parallel integration, and a Rust frontend that keeps growing.

## Most important PRs
**[#64534](https://github.com/vllm-project/vllm/pull/64534) Add Mistral Large 4**
Lands a full model with MoE, quantization, attention and spec-decode support (+20.7k lines) plus tests and docs. It was cherry-picked to the v0.34.0 release branch as [#67568](https://github.com/vllm-project/vllm/pull/67568).

**[#61452](https://github.com/vllm-project/vllm/pull/61452) Move KV cache allocation policy out of KVCacheSpecs**
RFC part 2 touches 290 files. It separates allocation policy from KV cache specs, which underpins the extensible and hybrid KV cache work.

**[#62603](https://github.com/vllm-project/vllm/pull/62603) Enable SM90 block-FP8 MegaMoE via FlashInfer MoE-EP**
Brings fused MegaMoE kernels with block-FP8 weights to Hopper through FlashInfer's expert-parallel path.

**[#65461](https://github.com/vllm-project/vllm/pull/65461) Mono: merge K2(l) and K1(l+1) into one launch at TP8**
For DSv4.1 on ROCm, it cuts kernel launches in the specialized decode path by fusing adjacent layer seams. It extends a series of single-launch fusions ([#65992](https://github.com/vllm-project/vllm/pull/65992), [#64883](https://github.com/vllm-project/vllm/pull/64883)).

**[#66318](https://github.com/vllm-project/vllm/pull/66318) Mamba2 ReplaySSM speculative decoding on Triton**
Enables speculative decoding for Mamba2 hybrid models by replaying SSM state, which removes a key limitation for SSM-style models.

## More changes by area

<details>
<summary>Performance (22)</summary>

- [#67297](https://github.com/vllm-project/vllm/pull/67297) `slots=True` on all internal dataclasses
- [#65521](https://github.com/vllm-project/vllm/pull/65521) FlashInfer mega mHC for MHCFusedPostPreOp (GLM-5.3-Flash)
- [#65607](https://github.com/vllm-project/vllm/pull/65607) batch HiSparse coordinator per-page residency bookkeeping
- [#65132](https://github.com/vllm-project/vllm/pull/65132) build AITER MLA full-graph decode metadata in one kernel
- [#64560](https://github.com/vllm-project/vllm/pull/64560) fuse decode W_UK absorb, q concat, fp8 quant and head pad via AITER
- [#64822](https://github.com/vllm-project/vllm/pull/64822) Muse vision encoders: remove GPU/CPU syncs
- [#66375](https://github.com/vllm-project/vllm/pull/66375) fix sparse NCCL update OOM and speed it up (RL)
- [#66391](https://github.com/vllm-project/vllm/pull/66391) split shared Tiering region, skip scheduler pre-fault
- [#66799](https://github.com/vllm-project/vllm/pull/66799) mask DP padding rows in grouped top-k routing
- [#67040](https://github.com/vllm-project/vllm/pull/67040) DeepGEMM BF16 MegaMoE for unquantized GLM-5.3
- [#67194](https://github.com/vllm-project/vllm/pull/67194) build eager ViT attention metadata on the host
- [#64531](https://github.com/vllm-project/vllm/pull/64531) zero-bubble draft token handoff for structured outputs
- [#64542](https://github.com/vllm-project/vllm/pull/64542) optimize garbage collection at init
- [#67099](https://github.com/vllm-project/vllm/pull/67099) enable `latency_specialized` by default for GLM-5.3-Flash
- [#66598](https://github.com/vllm-project/vllm/pull/66598) MXFP8 256x256x128 tile for large prefill GEMMs on gfx950
- [#66219](https://github.com/vllm-project/vllm/pull/66219) keep fused gated RMSNorm for KDA o_norm
- [#66047](https://github.com/vllm-project/vllm/pull/66047) shard DSv4.1 sparse-indexer decode rows across TP
- [#67377](https://github.com/vllm-project/vllm/pull/67377) DSv4.1-Flash dense MXFP8 GEMMs and wo_a on tuned FlyDSL kernels
- [#64055](https://github.com/vllm-project/vllm/pull/64055) w2 scatter + topk sum for OAI MoE combine on RDNA
- [#67379](https://github.com/vllm-project/vllm/pull/67379) reduce XPU test memory footprint
- [#67041](https://github.com/vllm-project/vllm/pull/67041) revert FlashInfer all-reduce backend override
- [#63727](https://github.com/vllm-project/vllm/pull/63727) gfx942 FP8 W8A8 fused-MoE configs for Muse Spark

</details>

<details>
<summary>Kernels & attention (11)</summary>

- [#66018](https://github.com/vllm-project/vllm/pull/66018) FlashInfer MSA backend for MiniMax-M3 on SM90/SM120/SM121
- [#60321](https://github.com/vllm-project/vllm/pull/60321) mxfp4_mla KV cache for rope-free sparse MLA on ROCm
- [#66036](https://github.com/vllm-project/vllm/pull/66036) tensor-scale FP8 KV cache for sparse MLA on ROCm
- [#66934](https://github.com/vllm-project/vllm/pull/66934) MiniMax M3.1 attention-indexer XCD balancing on ROCm
- [#54899](https://github.com/vllm-project/vllm/pull/54899) pad AITER MLA decode head count to a native tile under DCP
- [#67235](https://github.com/vllm-project/vllm/pull/67235) fused in-place q/k RMSNorm + RoPE for GLM-5.3-Flash
- [#47547](https://github.com/vllm-project/vllm/pull/47547) FlashInfer for Gemma 4 with NVFP4 KV cache
- [#64827](https://github.com/vllm-project/vllm/pull/64827) warm DeepGEMM kernels for DeepSeek-V4/V4.1
- [#66051](https://github.com/vllm-project/vllm/pull/66051) DSpark Markov sampling in one launch on ROCm
- [#66933](https://github.com/vllm-project/vllm/pull/66933) M3.1 GEMM improvements on ROCm
- #66659 and others: plus minor kernel-level fixes in the unshown tail

</details>

<details>
<summary>MoE & quantization (12)</summary>

- [#64061](https://github.com/vllm-project/vllm/pull/64061) DeepGEMM Mega MoE on SM90 with MXFP4 experts
- [#65974](https://github.com/vllm-project/vllm/pull/65974) SM107 support in flashinfer_moe_ep_cutedsl for NVFP4
- [#52652](https://github.com/vllm-project/vllm/pull/52652) tensor-descriptor path for int4 fused MoE GPTQ/AWQ kernel
- [#59460](https://github.com/vllm-project/vllm/pull/59460) explicit activation-quant fallbacks, `VLLM_STRICT_QUANT_SCHEME`
- [#59384](https://github.com/vllm-project/vllm/pull/59384) fuse BF16 ReLU2 with NVFP4 quantization
- [#65149](https://github.com/vllm-project/vllm/pull/65149) manual activation fusion for more NVFP4 linear backends
- [#64753](https://github.com/vllm-project/vllm/pull/64753) keep NVFP4 expert scales CSF-compressed on GPU with B12X
- [#66803](https://github.com/vllm-project/vllm/pull/66803) skip kernel dispatch for online requantization sources
- [#61815](https://github.com/vllm-project/vllm/pull/61815) online per-channel FP8 for an unquantized lm_head
- [#66859](https://github.com/vllm-project/vllm/pull/66859) RoutedScaleMode enum replaces routed-scale bool flags
- [#62807](https://github.com/vllm-project/vllm/pull/62807) unquantized MoE LoRA on XPU
- [#63976](https://github.com/vllm-project/vllm/pull/63976) CUTLASS block-FP8 cache restarts for compressed-tensors

</details>

<details>
<summary>Model support (10)</summary>

- [#65685](https://github.com/vllm-project/vllm/pull/65685) Kimi K3.1 Pro (ROCm DCP, P/D, indexer top-k)
- [#61243](https://github.com/vllm-project/vllm/pull/61243) GLM-5.3-Flash HiSparse support
- [#63106](https://github.com/vllm-project/vllm/pull/63106) arbitrary pipeline stage partitions for DSv4.1
- [#61395](https://github.com/vllm-project/vllm/pull/61395) heterogeneous DeepSeek V4/V4.1 DSpark draft experts in EPLB
- [#66821](https://github.com/vllm-project/vllm/pull/66821) serve Qwen2 via the Transformers backend
- [#67312](https://github.com/vllm-project/vllm/pull/67312) DeepStack vision features in the Transformers backend
- [#66842](https://github.com/vllm-project/vllm/pull/66842) eager prefill context parallel for DSv4.1-Flash on ROCm
- [#67632](https://github.com/vllm-project/vllm/pull/67632) remove OpenPangu-VL
- [#67035](https://github.com/vllm-project/vllm/pull/67035) remove TeleChat2 and TeleChat3
- [#67085](https://github.com/vllm-project/vllm/pull/67085) remove dead-code models

</details>

<details>
<summary>Parallelism & scheduling (12)</summary>

- [#66063](https://github.com/vllm-project/vllm/pull/66063) run draft models as a single pipeline stage
- [#63483](https://github.com/vllm-project/vllm/pull/63483) dual batch overlap under pure TP
- [#65658](https://github.com/vllm-project/vllm/pull/65658) ROCm PP stage hand-off on SDMA copy engines
- [#64156](https://github.com/vllm-project/vllm/pull/64156) consistent drafted/verified/accepted token counts
- [#67291](https://github.com/vllm-project/vllm/pull/67291) skip draft attention metadata on context-K/V-only prefill
- [#67005](https://github.com/vllm-project/vllm/pull/67005) keep dynamic spec decode for dense models with DP
- [#67093](https://github.com/vllm-project/vllm/pull/67093) require exact intermediate-tensor match on every PP transport
- [#65448](https://github.com/vllm-project/vllm/pull/65448) lookahead block hashes in remaining KV connectors
- [#65336](https://github.com/vllm-project/vllm/pull/65336) NIXL pull of KV from PP prefill stages with hybrid KV manager
- [#64286](https://github.com/vllm-project/vllm/pull/64286) KV offload store trigger and handlers
- [#66593](https://github.com/vllm-project/vllm/pull/66593) FLy entropy-gate normalization
- [#66384](https://github.com/vllm-project/vllm/pull/66384) Mooncake Store re-admission after preemption

</details>

<details>
<summary>Hardware & arch (3)</summary>

- [#65373](https://github.com/vllm-project/vllm/pull/65373) share DSv4.1 CPU KV across TP ranks
- [#64515](https://github.com/vllm-project/vllm/pull/64515) int64 token index in DSv4 qnorm/RoPE kernel (XPU)
- [#62309](https://github.com/vllm-project/vllm/pull/62309) adaptive verification for DeepSeek-V4 on XPU

</details>

<details>
<summary>API & serving (17)</summary>

- [#66222](https://github.com/vllm-project/vllm/pull/66222) PCRE2 matching for response_template in Rust HF parser
- [#65994](https://github.com/vllm-project/vllm/pull/65994) gRPC Render service with RenderChat
- [#65993](https://github.com/vllm-project/vllm/pull/65993) multimodal and LoRA in engine-free renderer
- [#66540](https://github.com/vllm-project/vllm/pull/66540) stop strings on the Rust generate route
- [#66878](https://github.com/vllm-project/vllm/pull/66878) n > 1 on /inference/v1/generate
- [#67359](https://github.com/vllm-project/vllm/pull/67359) output_mode="text" on generate route
- [#66530](https://github.com/vllm-project/vllm/pull/66530) stream Kimi K3 tool-call arguments
- [#66531](https://github.com/vllm-project/vllm/pull/66531) stream MiniMax M3 tool-call arguments
- [#66767](https://github.com/vllm-project/vllm/pull/66767) match MiniMax M3 markers by token identity
- [#67398](https://github.com/vllm-project/vllm/pull/67398) render tool-result media in Inkling renderer
- [#67257](https://github.com/vllm-project/vllm/pull/67257) mock engine returns requested logprobs
- [#66691](https://github.com/vllm-project/vllm/pull/66691) bump xgrammar to 0.2.9
- [#66692](https://github.com/vllm-project/vllm/pull/66692) bump xgrammar-structural-tag to 0.5
- [#57796](https://github.com/vllm-project/vllm/pull/57796) features with content_parts in /generate
- [#50265](https://github.com/vllm-project/vllm/pull/50265) continue serving unfinished requests after recovery
- [#65534](https://github.com/vllm-project/vllm/pull/65534) configurable multimodal encoder cache size
- #67925 and others: further minor frontend plumbing

</details>

<details>
<summary>Bugfixes (40)</summary>

- [#61669](https://github.com/vllm-project/vllm/pull/61669) DiffusionGemma sampler recompiles
- [#62800](https://github.com/vllm-project/vllm/pull/62800) KV pages for hybrid models with draft layers
- [#58619](https://github.com/vllm-project/vllm/pull/58619) partial-tail KV offload for hybrid models under DCP
- [#67296](https://github.com/vllm-project/vllm/pull/67296) extensible KV cache headroom for allocator fragmentation
- [#66523](https://github.com/vllm-project/vllm/pull/66523) release warmup blocks before CUDA graph capture
- [#67485](https://github.com/vllm-project/vllm/pull/67485) startup OOM in KV sizing warmup
- [#66197](https://github.com/vllm-project/vllm/pull/66197) exclude FlashInfer autotune peak from KV sizing
- [#67717](https://github.com/vllm-project/vllm/pull/67717) Mamba block cache after mid-block prefill resume
- [#67098](https://github.com/vllm-project/vllm/pull/67098) ARC chunk eviction tail first
- [#63524](https://github.com/vllm-project/vllm/pull/63524) report only written blocks from fs tier store jobs
- [#64485](https://github.com/vllm-project/vllm/pull/64485) EPLB async rearrangement interval
- [#67295](https://github.com/vllm-project/vllm/pull/67295) override and context manager type annotations
- [#66784](https://github.com/vllm-project/vllm/pull/66784) merged-linear padding for Qwen4Exp and Kimi KDA
- [#65965](https://github.com/vllm-project/vllm/pull/65965) WeightsMapper stacked rules and mm-encoder-only check
- [#65453](https://github.com/vllm-project/vllm/pull/65453) cu_seqlens padding in multimodal CUDA graphs
- [#66608](https://github.com/vllm-project/vllm/pull/66608) video count passed to get_num_frames_with_most_features
- [#67479](https://github.com/vllm-project/vllm/pull/67479) non-native-endian NumPy embeddings
- [#65535](https://github.com/vllm-project/vllm/pull/65535) skip encoder CUDA graph for precomputed embeddings
- [#66638](https://github.com/vllm-project/vllm/pull/66638) Unlimited-OCR-2 processor cache
- [#66473](https://github.com/vllm-project/vllm/pull/66473) domain-separated mm hashes
- [#67611](https://github.com/vllm-project/vllm/pull/67611) zero audio decode limits
- [#67105](https://github.com/vllm-project/vllm/pull/67105) soundfile fallback when torchcodec fails
- [#65932](https://github.com/vllm-project/vllm/pull/65932) pooled HF fast tokenizers in BaseRenderer
- [#66891](https://github.com/vllm-project/vllm/pull/66891) render tool-result media in Inkling renderer
- [#67282](https://github.com/vllm-project/vllm/pull/67282) SIGTERM only managed engine launcher
- [#66773](https://github.com/vllm-project/vllm/pull/66773) exit on permanent engine failure
- [#67187](https://github.com/vllm-project/vllm/pull/67187) fail in-flight requests on engine disconnect
- [#67008](https://github.com/vllm-project/vllm/pull/67008) honor X-Vllm-Priority in scale-out generate
- [#66777](https://github.com/vllm-project/vllm/pull/66777) SageMaker /invocations error type
- [#67256](https://github.com/vllm-project/vllm/pull/67256) mock engine auxiliary frames
- [#63580](https://github.com/vllm-project/vllm/pull/63580) 400 instead of 500 when tool parsing disabled
- [#67002](https://github.com/vllm-project/vllm/pull/67002) M-RoPE position preparation with PCP
- [#67061](https://github.com/vllm-project/vllm/pull/67061) min_p and logit_bias with spec decode
- [#67519](https://github.com/vllm-project/vllm/pull/67519) EAGLE-3 on Transformers-backend VLMs
- [#64777](https://github.com/vllm-project/vllm/pull/64777) EAGLE draft attention kernel block sizes
- [#62964](https://github.com/vllm-project/vllm/pull/62964) FlashInfer CUDA graphs for drafters with own head count
- [#67599](https://github.com/vllm-project/vllm/pull/67599) routed-experts row cache sizing
- [#67080](https://github.com/vllm-project/vllm/pull/67080) skip Mooncake saves after failed existence checks
- [#64086](https://github.com/vllm-project/vllm/pull/64086) invalid expert IDs in NIXL round-robin mapping
- [#61872](https://github.com/vllm-project/vllm/pull/61872) restore ROCm MoE weight padding
- plus about 15 more minor bugfixes (e.g. [#66401](https://github.com/vllm-project/vllm/pull/66401), [#65926](https://github.com/vllm-project/vllm/pull/65926), [#67107](https://github.com/vllm-project/vllm/pull/67107), [#67081](https://github.com/vllm-project/vllm/pull/67081), [#67201](https://github.com/vllm-project/vllm/pull/67201), [#67331](https://github.com/vllm-project/vllm/pull/67331), [#67469](https://github.com/vllm-project/vllm/pull/67469), [#67545](https://github.com/vllm-project/vllm/pull/67545))

</details>

<details>
<summary>Tests (3)</summary>

- [#61798](https://github.com/vllm-project/vllm/pull/61798) UMBP lazy offload and token restore coverage
- [#67071](https://github.com/vllm-project/vllm/pull/67071) stop setting gpu_memory_utilization in extensible KV cache tests
- [#66267](https://github.com/vllm-project/vllm/pull/66267) restore PaddleOCR-VL coverage on Transformers v5

</details>

<details>
<summary>CI & build (14)</summary>

- [#66910](https://github.com/vllm-project/vllm/pull/66910) NIXL PD tests as pytest, enroll Disaggregated steps
- [#67073](https://github.com/vllm-project/vllm/pull/67073) AMD monokernel steps into Monokernels area
- [#67502](https://github.com/vllm-project/vllm/pull/67502) bump Transformers to 5.23.0
- [#67042](https://github.com/vllm-project/vllm/pull/67042) upgrade FlashInfer to 0.7.4
- [#67553](https://github.com/vllm-project/vllm/pull/67553) split ReplaySSM E2E into 1-GPU, TP2, nightly H100
- [#66672](https://github.com/vllm-project/vllm/pull/66672) torchao in ROCm test image
- [#67308](https://github.com/vllm-project/vllm/pull/67308) retarget 36 MI300 jobs to mi300_dpx
- [#67466](https://github.com/vllm-project/vllm/pull/67466) MiniMax-M3.1-Flash in AMD CI
- [#67056](https://github.com/vllm-project/vllm/pull/67056) Kimi K3 in AMD DI CI
- [#65098](https://github.com/vllm-project/vllm/pull/65098) Wide-EP headless nodes KV config
- [#64765](https://github.com/vllm-project/vllm/pull/64765) use b12x shipped with flashinfer-python
- [#67304](https://github.com/vllm-project/vllm/pull/67304) delete flashinfer-build.sh
- [#67437](https://github.com/vllm-project/vllm/pull/67437) retry CUDA image bake on rate limit
- plus about 8 more minor CI and XPU updates

</details>

<details>
<summary>Refactors & chores (2)</summary>

- [#67533](https://github.com/vllm-project/vllm/pull/67533) remove deprecated `rope_scaling` usage
- [#50449](https://github.com/vllm-project/vllm/pull/50449) unify ROCm ViT FlashAttention backend selection

</details>

<details>
<summary>Docs & recipes (8)</summary>

- [#67600](https://github.com/vllm-project/vllm/pull/67600) Kimi-K3.1-Pro MI355X AgentX preset
- [#67817](https://github.com/vllm-project/vllm/pull/67817) Kimi-K3.1-Pro MI355X image and SP prefill
- [#67487](https://github.com/vllm-project/vllm/pull/67487) Kimi-K3.1-Pro concurrency-48 with 3 draft tokens
- [#67184](https://github.com/vllm-project/vllm/pull/67184) MiniMax-M3.1-Flash GB300 Dynamo presets
- [#67272](https://github.com/vllm-project/vllm/pull/67272) MiniMax-M3.1-Flash MI355X Agent
- [#67319](https://github.com/vllm-project/vllm/pull/67319) Inkling 2 Small recipe
- [#67378](https://github.com/vllm-project/vllm/pull/67378) DSv4.1-Flash MI355X DP2 AgentX with UMBP KV offload
- [#67269](https://github.com/vllm-project/vllm/pull/67269) Muse Spark MegaMoE and B300 specialized decode

</details>

<details>
<summary>Newly opened (in progress, notable)</summary>

- [#67325](https://github.com/vllm-project/vllm/pull/67325) Inkling 2 Small model and [#67685](https://github.com/vllm-project/vllm/pull/67685) ROCm support
- [#67583](https://github.com/vllm-project/vllm/pull/67583), [#67375](https://github.com/vllm-project/vllm/pull/67375), [#67374](https://github.com/vllm-project/vllm/pull/67374) persistent-state core stack
- [#67570](https://github.com/vllm-project/vllm/pull/67570), [#67706](https://github.com/vllm-project/vllm/pull/67706) Qwen4Exp monokernel decode on ROCm
- [#67421](https://github.com/vllm-project/vllm/pull/67421), [#67678](https://github.com/vllm-project/vllm/pull/67678) Qwen3.8-2.4T specialized decode on ROCm
- [#67536](https://github.com/vllm-project/vllm/pull/67536) GLM-5.3-Flash specialized decode on Hopper
- [#67149](https://github.com/vllm-project/vllm/pull/67149) FlashTopK fused MQA+top-k prefill (SM90, SM100)
- [#67448](https://github.com/vllm-project/vllm/pull/67448) DeepGEMM MegaMoE on SM120
- [#67723](https://github.com/vllm-project/vllm/pull/67723) native NVFP4 MoE on gfx942
- [#67710](https://github.com/vllm-project/vllm/pull/67710) and [#67711](https://github.com/vllm-project/vllm/pull/67711) request-level bidirectional attention spans
- [#67559](https://github.com/vllm-project/vllm/pull/67559) spec-driven TP slicing for NIXL
- [#67590](https://github.com/vllm-project/vllm/pull/67590) RecoverSSM for Qwen GDN alongside KDA
- [#67750](https://github.com/vllm-project/vllm/pull/67750) fused top-k/top-p sampler for seeded requests

</details>

---
_Generated by inferadar-summarize from the committed changelog JSON (vllm.json), the deterministic source of truth. This file mentions no users and notifies no PRs._
<!-- inferadar-source-sha256: 32528e0f8054ec240273083560d4a5f3ae4cc9a1cc969d448caf2ee366077f55 -->
