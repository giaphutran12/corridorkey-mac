# CorridorKey Mac — plan and acceptance gates

## Scope
Free, independent local workflow for CorridorKey 2.0. Fetch public runtime/model assets separately; do not redistribute the official paid plugin or weights. Follow Corridor Key Licence 2.0 and foundation-model terms. No paid inference or commercial software integration without separate written permission. Public source and the app-shell download do not include upstream weights or implementation.

## Backends
- MLX on Apple Silicon: pinned community runtime 74065491ebd2eddea494ab34c15a6d84d7415353 and FP16 graph release 3c75d4756579e2bdd21307c64a1af381bde1cdc1. Match exact native padded profiles; no silent resize. FP32, FP16 and Q8 different precision choices.
- PyTorch MPS: community PR #10 at 2ff9d29f907ae5da39f66b40eb20924e63f857db; model cf44a8db3f024bb49fd59daa408848ccf05f7477. General dimensions, HDR and staged low-memory execution. Explicit blue/green despill and backend errors. No silent CPU fallback.
- CPU: experimental until validated. Intel may need compatible native PyTorch build or Linux x86_64 CPU VM because recent wheel support differs. Separately verify native Intel hardware. No promise of PowerPC, 32-bit, obsolete macOS, or insufficient memory.

## Scheduling
Per-clip recurrent state and overlapping temporal windows must remain intact. Parallel input probes, decoder/encoder threads, memory-budgeted independent subprocesses; reserve system headroom and cap CPU threads, default one GPU worker until measurement justifies more. Test one versus two workers only if free memory supports both. Unique output/scratch directories, no overwrite or shell injection. Shared CLI/UI runner; logs and manifests.

## Acceptance
Verify graph and weight hashes, compare same frames/settings against native resolution and reference: alpha MAE, soft-edge MAE, IoU, temporal residual, wall time, peak memory, frame count, dimensions and alpha codec. Synthetic green/blue and separately licensed real hair/motion/transparent edges; arbitrary resolution, short and long clips, HDR/EXR and 24/30/60 fps. No benchmark extrapolation or blanket parity. UI: drag/drop queue, screen/despill, preview, progress/cancel, ProRes 4444 and alpha output. Compile universal shell; test actual Mac and Intel separately, no signing/notarization claim unless verified.

## First proof, Dec 30
Apple M5, ten cores, 16 GiB, macOS 27.2.1: MLX 0.32.4 and torch 2.9.1 GPU probes. 8-frame synthetic 720p green on FP16 T4 stride2 compiled: 20.162 s workflow excluding 1.170 s load; 4.238 GiB peak physical; eight 16-bit alpha/checker/RGBA PNGs; alpha MAE 0.001936; binary IoU 0.998911; soft-edge MAE 0.039466; temporal residual MAE 0.001057. Required graph/weight hashes matched; publisher README checksum differs. Synthetic result only, not production parity.
