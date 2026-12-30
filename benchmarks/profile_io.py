"""Matched component benchmark. Run with the installed runtime Python on macOS.

No model stages beyond optional RVM. No output media. Fresh adapters and
reader caches per trial. Measure wall time separately from byte comparisons.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ckmac
import fast_path


def headroom():
    free = ckmac.vm_stat_available(subprocess.check_output(["vm_stat"], text=True))
    level = int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]))
    if free is None or free < 2.5 * ckmac.GIB or level not in (1, 2):
        raise RuntimeError(f"Component test stopped at {free} available bytes, pressure {level}")
    return round(free / ckmac.GIB, 3), level


def load_rvm(root, backend):
    if backend == "mlx":
        import mlx.core as mx
        from corridorkey_mlx.mlx_backend import RVM
        folder = root / "models-fp16/fp16"
        checks = (folder.parent / "SHA256SUMS").read_text().splitlines()
        for name in ("graph.json", "weights.safetensors"):
            file = folder / "768x1280-t1/rvm" / name
            with file.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if f"{digest}  {file.relative_to(folder.parent)}" not in checks:
                raise RuntimeError(f"RVM checksum mismatch for {name}")
        mx.set_cache_limit(64 * 1024**2)
        return RVM(folder, 768, 1280, True).eval()
    from corridorkey.rvm import build_rvm
    file = root / "mps/vfms/rvm/pretrain_rvm_small16_256_204031069.npz"
    return build_rvm(ckpt_path=str(file), device=backend)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--backend", choices=["mlx", "mps", "cpu"], required=True)
    parser.add_argument("--rvm", action="store_true")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    root = args.runtime.resolve()
    samples = [headroom()]
    media = ckmac.probe(args.input)
    if media.profile[0] * media.profile[1] > 1152 * 1920 or media.kind == "still":
        parser.error("Use a sequence or movie up to 1080p")
    if args.rvm and args.backend == "mlx" and media.profile != (768, 1280):
        parser.error("MLX RVM benchmark requires the 720p profile")
    sys.path[:0] = [str(root / "mlx"), str(root / "mps")]
    import torch
    import torch.nn.functional as F
    from corridorkey_mlx.benchmarking import Footprint
    torch.set_num_threads(args.threads)
    mlx = args.backend == "mlx"
    if mlx:
        fast_path.check_sources(root / "mlx", fast_path.MLX_FILES)
        from corridorkey_mlx import pipeline
        encode = pipeline.encode_frame
        source = pipeline.Source(media.path)
    else:
        fast_path.check_sources(root / "mps", fast_path.TORCH_FILES)
        from corridorkey import runtime, video_io as io
        video, image = io.preprocess_video_frame_views, io.preprocess_frame_dir_path
        if media.kind == "sequence":
            meta = io.probe_frame_dir_meta(str(media.path), num_frames=0, shape_quantum=128,
                                           fps=24, exr_linear=False, model_scale=1.)
            chunks = io.iter_frame_dir_chunks
        else:
            meta = io.probe_video_meta(str(media.path), num_frames=0, shape_quantum=128,
                                       native_resolution=True, start_mode="begin", seed=0,
                                       model_scale=1., linear_brightness=1., linear_contrast=1.,
                                       linear_contrast_pivot=.18)
            chunks = io.iter_video_frame_chunks
    samples.append(headroom())
    rvm = load_rvm(root, args.backend) if args.rvm else None

    @torch.no_grad()
    def trial(fast, compare):
        digest = hashlib.sha256()
        count = 0

        def observe(*tensors):
            nonlocal count
            count += 1
            if compare:
                for x in tensors:
                    digest.update(str((x.shape, x.stride(), x.dtype)).encode())
                    digest.update(x.cpu().contiguous().view(torch.uint8).numpy())

        state = None
        h, w = media.profile
        window = min(4, media.frames)
        if mlx:
            pipeline.encode_frame = encode
            if fast:
                fast_path.install_mlx(pipeline)
            for raw in source.frames():
                rgb, display = pipeline.encode_frame(raw, (h, w))
                observe(rgb, display)
                if rvm:
                    small = F.interpolate(display[None], size=(h//4, w//4),
                                          mode="bilinear", align_corners=False)
                    features, state = rvm(small[None].clamp(0, 1), state)
                    observe(features, state)
        else:
            io.preprocess_video_frame_views, io.preprocess_frame_dir_path = video, image
            runtime.SequentialFrameDirWindowReader = io.SequentialFrameDirWindowReader
            runtime.SequentialVideoWindowReader = io.SequentialVideoWindowReader
            if fast:
                fast_path.install_torch(io, runtime)
            for size in ([window] if rvm else [window, 1]):
                for _, _, display in chunks(str(media.path), meta, chunk_size=size, need_model=False):
                    observe(display)
                    if rvm:
                        small = F.interpolate(display.to(args.backend).float(), size=(h//4, w//4),
                                              mode="bilinear", align_corners=False)
                        with torch.autocast(device_type=args.backend, dtype=torch.bfloat16):
                            features, state = rvm(small[None].clamp(0, 1).bfloat16(), state=state)
                        observe(features, state)
            if not rvm:
                reader_cls = (runtime.SequentialFrameDirWindowReader if media.kind == "sequence"
                              else runtime.SequentialVideoWindowReader)
                for width in (window, 1):
                    reader = reader_cls(str(media.path), meta)
                    try:
                        for start in io.window_starts(media.frames, width, max(1, width//2)):
                            observe(reader.window(start, start+width)[0])
                    finally:
                        reader.close()
        if rvm and args.backend == "mps":
            torch.mps.synchronize()
        return digest.hexdigest(), count

    expected = trial(False, True)
    if trial(True, True) != expected:
        raise RuntimeError("Tensor bytes, layout or call count changed")
    times = {"original": [], "fast": []}
    peaks = {"original": [], "fast": []}
    for i in range(args.rounds):
        for name in (list(times) if i % 2 == 0 else list(reversed(times))):
            samples.append(headroom())
            with Footprint() as monitor:
                start = time.perf_counter()
                trial(name == "fast", False)
                times[name].append(round((time.perf_counter()-start)*1000, 2))
            peaks[name].append(round(monitor.peak / 1024**2, 1))
    samples.append(headroom())
    print(json.dumps(dict(backend=args.backend, frames=media.frames, size=[media.width, media.height],
                          rvm=args.rvm, threads=args.threads, sha256=expected[0], observations=expected[1],
                          ms=times, median_ms={k: statistics.median(v) for k, v in times.items()},
                          peak_mib=peaks, min_available_gib=min(x for x,y in samples),
                          max_pressure=max(y for x,y in samples))))


if __name__ == "__main__":
    main()
