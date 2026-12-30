# CorridorKey Mac

Free, independent Mac desktop keying and AI-agent CLI for the public **CorridorKey 2.0** model. Native SwiftUI universal app; local MLX, PyTorch Metal (MPS), and experimental CPU backends.

**Download the beta app** from [GitHub Releases](https://github.com/giaphutran12/corridorkey-mac/releases). Unzip it, open the app and click **Install free runtime**. It fetches pinned public runtime/model assets into Application Support or a directory you choose; allow at least 15 GiB of free disk and an internet connection at setup. No account, paid inference, or system-wide installation is required. Runtime processing is local/offline. Add a clip or sequence, choose Green/Blue and output folder, then Start keying. Outputs are a matte, checker preview, and transparent ProRes 4444 MOV (or matching-profile 16-bit PNG / MPS EXR). Original media is untouched; output has no audio.

The beta app is **ad-hoc signed, not Apple-notarized**. Mac security policies may prevent launching a download; build the reviewed source locally with Xcode if you cannot run the beta. Do not disable macOS security. Extracted beta ZIP installation and real inference passed on M5 and on native Intel GitHub-hosted macOS 15.8.3 and 26.7.3 VMs. Physical Intel machines and additional older macOS versions remain unverified.

## What this actually is

- The [existing MLX port](https://github.com/peterteravskis/corridorkey-v2-mlx) runs the model's neural stages natively on Apple Silicon for installed shape profiles, not a new network.
- The [community MPS port PR #10](https://github.com/nikopueringer/CorridorKey2.0/pull/10) provides native resolution coverage. Our local patch reproduces and fixes blocking-copy corruption, rejects non-finite model output, adds screen-specific blue despill and explicit CPU mode. We retain upstream source and model attribution.
- Our app and Python runner select known compatible profiles, keep each clip's recurrent state intact, manage an independent-job queue within available memory and emit machine-readable status, manifests and actual alpha-codec/frame checks.
- Intel uses conda-forge x86_64 PyTorch, not obsolete PyPI wheels. The downloaded v0.1.2 beta passed native x86_64 CPU inference in two hosted Intel VMs, as well as an earlier Rosetta test on M5. CPU inference is experimental and slow: the one-frame 320×240 VM test took 44–76 seconds excluding model load. This is not a physical Intel performance claim. Older Macs with incompatible OS, dependencies or RAM are not guaranteed.

## Command line / AI agents

From a source checkout with runtime installed (or choose your actual runtime folder):
```sh
./setup_mac.sh "$PWD/.runtime"
.runtime/.venv/bin/python ckmac.py doctor
.runtime/.venv/bin/python ckmac.py run path/to/shot.mp4 --output-dir "$HOME/Movies/CorridorKey Outputs"
```
Add more paths to one job, --screen blue, --despill 0.8, --jobs 0 (automatic), --format video/png/exr. --dry-run shows backend/profile and worker count first. Use --backend cpu --experimental on Intel. Full output record is job.json plus run.log. No silent resize or fallback to CPU. --precision fp16/fp32/q8 requires an installed matching MLX graph; for an additional profile use setup_runtime.py --backend mlx --precision fp16 --profile 1024x1536. The default runtime has 720p MLX profiles; general dimensions go through MPS. Each job owns a separate output/scratch directory. Worker count reserves system memory: the tested 16 GiB M5 runs one GPU job at a time unless measured safe headroom exists.

In this source branch, `--dry-run` reports zero workers and the required memory when the queue cannot safely start. The CLI also accepts `--fast-path` for the [opt-in performance experiment](docs/OPTIMIZATION.md). It keeps the selected precision and temporal window. Whole-job validation is pending. The downloadable v0.1.2 beta does not include this flag.

## Build / tests

```sh
python3 -m unittest discover -s tests -v
./build_mac.sh
```
Xcode is needed to build; the app is an arm64/x86_64 universal shell targeting macOS 12+, the pinned runtime requires macOS 14+ and MLX requires macOS 26+. Apple Silicon on macOS 14–25 attempts MPS-only setup (not yet verified on a device running those versions). The script won't overwrite a previous build. See [Validation](docs/VALIDATION.md) and [Plan](docs/PLAN.md). The app does not require a system-wide Python install when first-run bootstrap succeeds.

## License and credits

The wrapper and patch are source-available under [Corridor Key Licence 2.0](LICENSE), with attribution to Zachary Harris, Niko Pueringer, Corridor Digital, and community backend contributors. No affiliation or endorsement is implied. **This is not an OSI-approved permissive license.** It allows compliant personal/commercial footage processing; no rebundling of the original tool, paid inference, or commercial software integration without separate permission; larger organizations have seat requirements. This app release contains only our wrapper source and app shell, installer and notices, **not** their model weights, proprietary plugin or upstream inference implementation. See [credits](docs/SOURCES.md).
