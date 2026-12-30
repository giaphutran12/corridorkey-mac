# M5 optimization experiment, 30 December 2026

**Hold the release.** The isolated FP16 refinement stage took about 35% less time on both synthetic plates and produced identical output bytes. The complete model did not have enough memory headroom. There is no measured whole-job speedup or new final-matte accuracy claim.

The public v0.1.2 beta commit is `153abf090e935f8966689ec254adfd26b054bad1`. The runner, patcher, installer and app source are identical at main `3d9ff7b69c604e81718bf4622e76c221c34d61ca`. The measured implementation is `ef254f5e6fc51c43effd1cafedf0d27dfe794dca`. [Raw samples, input hashes, output hashes and memory readings](optimization-m5-20261230.json) accompany these results.

## What changed

- Default runs check the largest job against RAM before starting the queue and recheck each worker at dispatch. A dry run still shows the route when blocked, with `workers: 0` and an admission reason. Missing memory data blocks execution. The old minimum of one worker could spend the reserve.
- Short video checks and PNG endpoint checks share up to three independent ffprobe processes within the worker's thread budget. Movies above 64 frames, frames larger than 1080p and EXR checks stay serial. Video verification requires decoded frame counts and rejects decoder errors. A container frame count alone can no longer pass. PNG cutout endpoints must be 16-bit RGBA. Cancellation terminates each active probe and backend process group. Job manifests separate backend and verification times.
- The CLI's **opt-in** `--fast-path` runs an adapter inside each worker. It checks pinned source digests before installing process-local hooks. It does not edit installed source or model files. No setup, dependency, model, precision, export codec, Hann, carry, blocking-copy or licensing change. The Swift app keeps the default inference path.
- For native 8-bit SDR the adapter evaluates the installed transforms on all 256 values once and looks up the exact results after channel conversion and reflection padding. MLX retains its original encoder for grayscale, four-channel and higher-depth frames. Torch keeps its existing directory decode policy, including IMREAD_COLOR for non-EXR files. Linear, EXR, scaled or adjusted inputs retain the original transformations. Staged readers skip stacking unused display and review tensors. A worker can reuse up to 24 MiB of decoded directory images when the whole sequence fits. Admission budgets this extra space. Video and long sequences stay streaming.
- For the pinned 768×1280 FP16 T4 graphs the adapter uses the publisher's stride-aware reflection layout and a new final projection. In a 32×32 transposed convolution with stride 16, each output phase uses only four kernel positions. Packing the 16×16 phases into channels allows a stride-one 2×2 transposed convolution, followed by interleaving, cropping eight pixels on each edge and adding the original bias at FP16. The adapter leaves the other ops, precisions and profiles alone. No model files are converted or distributed.

## Matched measurements

Apple M5, 10 CPU cores, 16 GiB, macOS 27.2.1, arm64 Python 3.12.13, MLX 0.32.4, Torch 2.9.1, OpenCV 4.11.0.86, NumPy 1.26.4, ffprobe 9.0.1. Local pinned [publisher sources](SOURCES.md) at MLX `74065491ebd2eddea494ab34c15a6d84d7415353`, FP16 assets `3c75d4756579e2bdd21307c64a1af381bde1cdc1`, MPS fork `2ff9d29f907ae5da39f66b40eb20924e63f857db` with the v2 patch and model revision `cf44a8db3f024bb49fd59daa408848ccf05f7477`. Inputs are deterministic synthetic fixtures. Sequence input hashes cover concatenated PNG files in filename order.

### MLX refinement and color

The earlier saved blue report attributed 3.714 s of 7.611 s to stage two and 2.265 s to stage one. That directed the investigation. The following measurements are new, paired component tests.

| Eight 1280×720 frames | Original ms/frame | Candidate ms/frame | Time saved |
|---|---:|---:|---:|
| Blue, stage two | 471.688 | 305.188 | 35.3% |
| Green, stage two | 469.671 | 304.214 | 35.2% |
| Blue, decode + input transform + stage two + render | 513.563 | 328.432 | 36.1% |
| Green, same scope | 507.377 | 325.636 | 35.8% |

[Stage-two harness](../benchmarks/profile_stage2.py) used the actual checksum-verified 385 MiB graph weights, compiled batch one, two CPU threads and 32 MiB MLX cache on both sides. The input was the original plate plus a deterministic **synthetic stage-one baton** (seed 20261230, rounded through FP16). No earlier neural stages, output compression, file writes or job verification are in these timings. Warm medians cover frames 2–8 in separate processes with reversed order across colors. First-frame timing is compilation-sensitive. All eight frames count for equality. SHA256 over ordered raw predictions and each rendered 16-bit alpha, checker, foreground and cutout stream matched separately for each color. Peak sampled process footprint was 1707.7 vs 1595.4 MiB on blue and 1698.6 vs 1607.1 MiB on green. The lowest before/after frame sample was 2.734 GiB available. Job-board samples stayed at yellow or better.

The isolated final projection took 132.48 vs 11.91 ms with actual weights and synthetic activations. The publisher's experimental half reconstruction and a forward-convolution alternative changed 799 and 602 values respectively on a smaller synthetic case. Both were discarded. Reflection plus 7×7 convolution matched exactly at five tested shapes. The raw table lists batch, height, width, channels, output multiplier, original and candidate median milliseconds. This does not establish full stage-one agreement.

### Inputs and recurrent network

| Timed scope | Original ms | Candidate ms | Time saved |
|---|---:|---:|---:|
| MLX input, 8 blue 720p PNGs | 138.43 | 34.92 | 74.8% |
| MLX input, 8-frame 720p checker MP4 | 144.41 | 40.50 | 72.0% |
| Torch staged reads, 8 blue 720p PNGs | 545.58 | 51.84 | 90.5% |
| Torch staged reads, same MP4 | 408.80 | 150.92 | 63.1% |
| Torch staged reads, 32 green 1080p PNGs | 4919.13 | 1168.20 | 76.3% |
| Input through MLX RVM, 8 blue 720p PNGs | 205.16 | 82.64 | 59.7% |
| Input through arm64 CPU RVM, same 8 frames | 1228.59 | 1122.73 | 8.6% |
| Input through MPS RVM, 4 green 320×240 PNGs | 34.29 | 29.14 | 15.0% |

[Input harness](../benchmarks/profile_io.py) used eight Torch threads, five paired warm trials alternating order (three for 1080p), fresh adapter and reader caches per trial. The Torch reader test exercises both prepasses and the T4/2 and T1 windows without model compute. It checks tensors consumed downstream. RVM tests load only the actual recurrent network and include input preparation, resize and neural work, excluding load. The CPU and MPS component loop omits upstream prefetch overlap. The equality pass hashes tensor shape, strides, dtype and bytes, including recurrent outputs and state at each call. Timing excludes equality checks. The 720p MPS RVM run stopped at the 2.5 GiB component guard. The smaller MPS run completed. Same-process footprint samples include allocator retention across trials.

### Runner, batching and scratch

- Seven alternating warm pairs against the baseline runner, with the same installed Python, eight worker threads for candidate verification and the same saved artifacts, returned equal ordered output records. Parallel verification of matte, checker and ProRes alpha took 134.17 → 45.70 ms (blue), and PNG verification 177.19 → 72.18 ms (green). One-frame CPU video verification took 58.97 → 22.46 ms. CLI dry-run medians, including Python startup, are in the raw file.
- Independent re-decode of the **saved baseline** matched the full [blue](blue-720p-mlx-alpha.json) and [green](green-720p-m5-alpha.json) alpha, IoU, soft-edge and temporal receipts. These are historical final outputs. The isolated stage-two test cannot measure final key accuracy against ground truth.
- Four small frames through the CPU RVM alone took 86.81 / 69.35 / 76.31 ms at chunks 1 / 2 / 4 with eight threads. At chunk four, four threads took 59.16 ms and two took 100.67 ms. Three warm samples each, equal features and final state. This sample is too small to select whole-model thread or batch defaults. No concurrent GPU jobs or timeline splitting.
- The synthetic 720p NPZ replay used 13,824,000 bytes of arrays per frame. Eight writes took a median 64.14 ms. Reading three overlapping T4 windows, rereading each finished RGB and unlinking took 29.52 ms. Disk-backed scratch remains bounded in RAM. These component times overlap in production and must not be added into a speedup estimate.

## Reproduction and remaining gates

Use the runtime interpreter, a separate synthetic fixture directory generated from [generate.py](../fixtures/generate.py), and a quiet machine. The scripts check Mac pressure and available memory. Run each stage-two condition separately through the render scheduler when applicable.

```sh
CK_RUNTIME="$RT" "$RT/.venv/bin/python" -m unittest discover -s tests -v
"$RT/.venv/bin/python" benchmarks/profile_io.py "$FIX/blue/input" --runtime "$RT" --backend mlx --threads 8 --rvm
"$RT/.venv/bin/python" benchmarks/profile_stage2.py "$FIX/blue/input" --runtime "$RT" --screen blue --frames 8
"$RT/.venv/bin/python" benchmarks/profile_stage2.py "$FIX/blue/input" --runtime "$RT" --screen blue --frames 8 --fast-path
```

Set `CK_RUNTIME` to the same runtime to include the optional live-reader unit tests. All 36 tests passed locally. Checks include a real subprocess terminated on cancellation, rejection of invalid casts and absent decoded counts, pinned transforms, phase ordering, overlapping windows, OS and Intel routing, Rosetta pages, and interrupted installer recovery. Shell syntax and ShellCheck on the changed build script passed.

1. Full dry runs on this 16 GiB machine saw roughly 3–4 GiB free plus inactive. With the 1.5 GiB free reserve and 4 GiB total reserve, one 720p T4 FP16 MLX job requires 6.90 GiB available and 9.40 GiB total. Two require 12.30 and 14.80 GiB. Staged CPU/MPS needs 9.50 available and 12 total, plus 24 MiB for opt-in sequence/still input. Estimates outside the calibrated profile remain uncertain. Do not force a run.
2. On admitted hardware compare baseline and candidate from identical immutable inputs, fresh destinations and the same screen, hints, precision, T4/2, thread count, despill and format. Record cold and alternating warm whole-job timings, total pressure and peak footprint. Require full ordered frame, dimensions, FPS, alpha-codec and decoded color agreement, plus unchanged alpha MAE, IoU, soft-edge MAE and temporal residual with [validate_alpha.py](../validate_alpha.py). Test long, odd-tail and short clips, real licensed hair/motion footage and actual 1080p/4K and HDR/EXR before widening coverage.
3. Repeat native Intel and older OS installation and cancellation during real inference and verification. The historical VM results apply to the beta only. Rebuild and check the universal app, installer, GUI and NLE import before a release. No release, CI run, signed app or deployment resulted from this experiment.

## Candidate qualification follow-up (December 30, 2026)

The signed universal candidate bundle built and installed on both standard native Intel VM versions, and the checksum of the exact stable ZIP was verified. Neither full CPU comparison was admitted. This is a **memory eligibility failure, not an inference or pixel-parity failure**. Both contenders were held before backend launch.

| Native Intel VM | Initial available GiB | Bounded retry, min–max available GiB (12 reads) | Required available GiB |
|---|---:|---:|---:|
| macOS 15 | 9.227 | 8.945–9.321 | 9.523 |
| macOS 26 | 9.067 | 8.647–8.895 | 9.523 |

Initial [run 52760693944](https://github.com/giaphutran12/corridorkey-mac/actions/runs/52760693944), exact head `05724c875ee40e26bf38f30db28e8dc64c4a8673`; second [run 52763902794](https://github.com/giaphutran12/corridorkey-mac/actions/runs/52763902794), exact head `04533e814e9746090397f3c2b3752d92b59aba5a`; that retry let the VM settle for 5.5 minutes without lowering the reserve. Both unit CI runs ([initial](https://github.com/giaphutran12/corridorkey-mac/actions/runs/52760693813), [retry](https://github.com/giaphutran12/corridorkey-mac/actions/runs/52763902648)) passed with optional model-dependent tests skipped. The M5 host still had approximately 3.46 GiB of conservative available memory; the full MLX comparison requires 6.9 GiB. No further heavy run was forced.

### Default versus opt-in compatibility

| Path | Established behavior | Not established |
|---|---|---|
| Stable v0.1.2 default | Previously verified M5 and Intel VM exports; scheduler allows one worker above 2 GiB available | Safe full inference on 8 GiB Macs |
| Candidate default | Admission requires 9.4 GiB total / 6.9 GiB free for calibrated 720p MLX; general CPU/MPS requires 12 / 9.5 GiB | End-to-end parity, broad hardware coverage; a new hardware eligibility floor is not a measured performance win |
| Candidate CLI `--fast-path` | Exact tested component output hashes and paired timings above; CPU/MPS sequence estimate adds 24 MiB | Full model, application export speed, actual GUI use, low-memory device parity |

The default admission policy rejects 8 GiB devices even before inference; do not portray this as proof of hardware failure or replace the stable download without reviewing the compatibility impact. An eligible MLX clip now executes independently of a nonfitting CPU/MPS clip in the same queue; the other clip reports the measured per-clip deferral reason, the queue returns nonzero for partial completion, and the desktop distinguishes zero-worker rejection and partial completion from success. The guard at worker dispatch is unchanged. The updated local test suite passed all 38 tests with pinned runtime packages (including the explicit 8 GiB and mixed-queue cases); Swift frontend parsing passed. Actual GUI interaction is unverified. This follow-up does not rerun the memory-refused full Intel comparison; a `[unit-only]` commit explicitly skips that comparison while retaining ordinary unit CI. A future qualifying run must use the exact candidate and adequate memory headroom. The public downloadable v0.1.2 remains unchanged.
