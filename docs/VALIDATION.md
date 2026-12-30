# Verified and pending

The [local optimization experiment](OPTIMIZATION.md) records paired M5 component measurements, memory admission thresholds and outstanding whole-job checks. The downloaded beta and its validation below are unchanged.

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
- Physical Intel Mac plus additional M-series memory tiers; older OS/device combinations beyond the verified Intel VM versions remain unverified. 1-vs-2 independent jobs on a machine with enough measured free memory (the 16 GiB test machine did not have sufficient headroom for two 5.4 GiB workers plus reserve). No unsafe concurrency claim.
- Independently licensed natural plates, footage with hair/on-screen clutter, long clips, arbitrary 1080p/4K, HDR/EXR, frame-rate variants, cancellation/recovery, actual NLE import and visual checks.
- Official paid plugin integration parity is **not** a target: this is an independent local CLI/desktop keying workflow.

Additional Intel/ARM CPU synthetic truth comparison: 320×240 alpha MAE .002585 ARM and .002597 x86 Rosetta, both IoU .996664. Native Intel VM workflow is manual (standard public GitHub-hosted macos-15-intel and macos-26-intel); only the model inputs are fetched directly from publishers, and metrics are generated from synthetic fixtures, not real footage. See native Intel VM results below.

## Installer acceptance, v0.1.2

- Exact public v0.1.1 universal ZIP downloaded, SHA256 verified (`1958a7103d537fa6b73d08a894dae687be37ee92acacc0a58059f906421e4dc3`), extracted and ad-hoc signature verified. The bundled v0.1.1 installer (not the source checkout) initialized a *new*, empty M5 runtime with bootstrap Python 3.12, git, FFmpeg, pip-only dependency installation, pinned MLX and MPS sources and publisher weight checks. Exit 0. The prior v0.1.0 extracted-bundle multiframe inference remains the actual fresh-runtime output receipt; this v0.1.1 rerun verifies installation, not additional inference.
- Reproduced a v0.1.1 interruption defect in a disposable checkout: a matching remote existed but HEAD did not, and repair failed. The v0.1.2 bundled installer recovered a deliberately interrupted MLX checkout in the freshly installed test runtime, restored the exact publisher commit, verified all expected model assets, and exited 0. Its bundled runner dry-run resolved the exact eight-frame 720p FP16 profile using bundled FFmpeg. No nonempty or unrelated checkout is overwritten. Full inference was deferred at 3.79 GiB available (5.4 GiB conservative 720p estimate), rather than force GPU memory on the user's working machine.
- 21 unit tests now pass, including five interrupted-checkout cases and OS routing. Universal v0.1.2 binary compiled and passed ad-hoc signature verification. The pinned MLX wheel requires macOS 26+; macOS 14–25 Apple Silicon attempts MPS-only instead, and macOS 12–13 gets an explicit runtime incompatibility message. The OS policy and package split are tested; actual MPS on older macOS hardware remains unverified; Intel first-run bootstrap later passed on hosted Intel VMs (below). The shell still targets macOS 12.

The first native Intel VM run on macOS 26.7.3 (Intel i7-8700B) reached the architecture check, but Homebrew spent the full 45-minute job deadline compiling FFmpeg dependencies (OpenSSL ~11 min, CMake ~24 min). Model installation and inference never ran. [Runner log](https://github.com/giaphutran12/corridorkey-mac/actions/runs/52731781381/job/163202860704). The follow-up workflow removes Homebrew and tests the actual pinned, checksum-verified v0.1.2 beta app ZIP's own installer and bundled runner instead, including true ProRes alpha and synthetic ground-truth checks. Both initial jobs timed out during Homebrew dependency compilation; no inference ran.

## Native Intel VM acceptance — exact downloadable v0.1.2 beta

**Both standard GitHub-hosted native x86_64 macOS VMs passed** in [run 52740297194](https://github.com/giaphutran12/corridorkey-mac/actions/runs/52740297194) on Dec 30, 2026. CI checkout `6f3843240efad0d9fa659a193773ff2b20454b94`; app release tag `153abf090e935f8966689ec254adfd26b054bad1`. The ZIP checksum matched `9a2983dbf70ae55c2b1190422c7b9f5932067f390acb0a0322db202e42b4b3be`. Both used an Intel Core i7-8700B, native Python x86_64, PyTorch 2.9.1 CPU from conda-forge, not Rosetta. Each downloaded and verified the public ZIP and its signature, ran its actual bundled installer into an empty runtime, then used its exact bundled runner and bootstrap FFmpeg to key the one-frame 320×240 synthetic plate, producing matte, checker preview and true ProRes 4444 alpha. The explicit ffprobe `yuva444p12le` check and decode against synthetic ground truth passed.

| VM | Runtime setup | Inference | Total backend including model load | Alpha MAE | IoU |
|---|---:|---:|---:|---:|---:|
| [macOS 15.8.3](https://github.com/giaphutran12/corridorkey-mac/actions/runs/52740297194/job/163231551766) | ~4m43s | 43.7s | 98.3s | .0026007 | .996754 |
| [macOS 26.7.3](https://github.com/giaphutran12/corridorkey-mac/actions/runs/52740297194/job/163231552339) | ~6m44s | 76.4s | 178.6s | .0026007 | .996754 |

Soft-edge MAE .0401364 in both runs; no temporal measurement (single frame). These timings are hosted VM receipts, not physical Intel speed claims. CPU is slow and experimental, and physical Intel GPUs, additional Macs/OS versions, long clips, 1080p/4K throughput, and interactive app/NLE acceptance remain unverified. The M5 still lacked measured headroom for the prepared 32-frame 1080p fixture, so no heavy test or concurrent GPU jobs were forced.
