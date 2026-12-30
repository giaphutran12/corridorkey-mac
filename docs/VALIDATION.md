# Verified and pending

Tested December 30, 2026 on an actual Apple M5 MacBook Pro (10 CPU cores, 16 GiB, macOS 27.2.1) using locally fetched pinned graphs/weights, not a mock or a traditional chroma key. No original model weights are redistributed.

| Backend | Fixture | Observed outcome |
|---|---|---|
| MLX FP16 T4/2 | 8 green frames, 1280×720 | 16-bit RGBA PNG, 20.162 s workflow +1.170 s load; 4.238 GiB measured peak. Mean alpha MAE .001936; IoU .99891; soft-edge MAE .03946. |
| MLX FP16 T4/2 | 8 blue frames, 1280×720 | ProRes 4444 alpha (decoded yuva444p12le), 7.611 s workflow +.598 s load; 4.285 GiB peak. MAE .001788; IoU .99769; soft-edge MAE .03625. |
| MPS staged BF16 | 4 green frames, arbitrary 320×240 | Native dimensions, ProRes 4444, 18.4 s inference /39.8 s including load. |
| MPS staged BF16 (fixed) | Same eight 720p blue frames | 18.2 s inference /24.9 s including load; MAE .001899, IoU .99765, soft-edge MAE .03763. Average alpha difference vs MLX ~.000138. |
| arm64 CPU | One 320×240 frame | ProRes 4444; 9.7 s inference /14.2 s with load. |
| x86_64 conda-forge PyTorch CPU **under Rosetta on M5** | Same one 320×240 frame | Verified Mach-O x86_64 interpreter, torch 2.9.1 and architecture; ProRes 4444. 22.4 s inference /49.8 s model-inclusive, .000105 mean alpha difference from ARM CPU. No physical Intel performance claim. |

These are short deterministic synthetic fixtures, not a representative accuracy suite. MLX's two runs used different input/output modes and warming conditions; don't turn their times into a speedup claim. MPS vs MLX on blue used matched source and temporal window but different kernel precision and preview encoders. No wide-device claim.

## Real defect found
Our unmodified MPS port output had six fully transparent frames of eight and invalid-value warnings. Disabling asynchronous host copies on MPS/CPU (CUDA path remains nonblocking) and rejecting non-finite predictions fixed that exact test: all eight frames contained nonzero alpha and no invalid-value warning. The prior report on [upstream PR #10](https://github.com/nikopueringer/CorridorKey2.0/pull/10#issuecomment-6431336834) independently corroborates the blocking-copy fix on different hardware. The contributor deserves credit; this is a reproduction and verification, not a first discovery or a timing comparison to their Mac.

Rosetta also exposed a fourfold free-memory reporting error: the x86 psutil path multiplied host pages by 4 KiB even though vm_stat reports 16 KiB. We use kernel-reported page size and conservative free+inactive pages, and added a regression test.

## Other evidence
- Required MLX executable graph and tensor files passed publisher SHA256 checks (README checksum drift only). Original model and foundation weight files verified against pinned publisher hashes. No protected plugin binaries retrieved.
- Universal x86_64 and arm64 SwiftUI shell compiled and ad-hoc signed. Local app version launched via LaunchServices; full interactive GUI smoke test not completed. The extracted v0.1.0 beta ZIP was tested from a fresh temporary runtime on the M5. Its bundled installer downloaded bootstrap Python/git/FFmpeg, pinned engine/model assets and verified hashes; its own bundled runner and bootstrapped FFmpeg then delivered all eight 720p green frames as verified ProRes 4444 alpha (18.311 s, 4.250 GiB peak, MAE .001927). Pure bootstrap Python venv and pip-only dependency installation (no uv) separately completed. The v0.1.1 first-run wrapper uses the bootstrap PATH exclusively and retains a repair control after partial installation. No pristine physical Intel Mac or interactive GUI acceptance claim.
- 13 runner tests cover native profile routing, explicit precision, short temporal windows, Intel gate, safe memory-based job limits, Rosetta pages and non-shell command generation.
- Real alpha decode and frame checks performed after each qualifying video job. No source overwrite.

## Next acceptance gates
- Physical Intel Mac plus additional M-series memory tiers; old OS support is unverified. 1-vs-2 independent jobs on a machine with enough measured free memory (the 16 GiB test machine did not have sufficient headroom for two 5.4 GiB workers plus reserve). No unsafe concurrency claim.
- Independently licensed natural plates, footage with hair/on-screen clutter, long clips, arbitrary 1080p/4K, HDR/EXR, frame-rate variants, cancellation/recovery, actual NLE import and visual checks.
- Official paid plugin integration parity is **not** a target: this is an independent local CLI/desktop keying workflow.

Additional Intel/ARM CPU synthetic truth comparison: 320×240 alpha MAE .002585 ARM and .002597 x86 Rosetta, both IoU .996664. Native Intel VM workflow is manual (standard public GitHub-hosted macos-15-intel and macos-26-intel); only the model inputs are fetched directly from publishers, and metrics are generated from synthetic fixtures, not real footage. Result remains pending until actual runs pass.
