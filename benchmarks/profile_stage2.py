"""M5 component check. One FP16 stage-two graph, synthetic incoming baton.

Run original and --fast-path separately. No RVM, foundations or stage one.
Reports raw predictions and every rendered channel before compression.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

from profile_io import headroom
import fast_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--fast-path", action="store_true")
    parser.add_argument("--frames", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--screen", choices=("blue", "green"), required=True)
    args = parser.parse_args()
    samples = [headroom()]
    if samples[0][0] < 3.5:
        parser.error("Need at least 3.5 GiB available for the isolated 385 MiB graph")
    root = args.runtime.resolve()
    models = root / "models-fp16/fp16"
    fast_path.check_sources(root / "mlx", fast_path.MLX_FILES)
    fast_path.check_sources(models, fast_path.FP16_GRAPHS)
    with (models / "768x1280-t1/stage2/weights.safetensors").open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != "25388844dee2b6a80d30e6a4cc8062bf467527a3ea0a0c1085b7ab2979042e1d":
            raise RuntimeError("Unexpected stage two weights")
    sys.path.insert(0, str(root / "mlx"))
    import numpy as np
    import torch
    import mlx.core as mx
    from corridorkey_mlx import mlx_graph, mlx_kernels, pipeline
    from corridorkey_mlx.benchmarking import Footprint
    from corridorkey_mlx.mlx_backend import StageTwo
    from corridorkey_mlx.mlx_render import MLXRenderer
    torch.set_num_threads(2)
    mx.set_cache_limit(32 * 1024**2)
    source = pipeline.Source(args.input)
    if (source.height, source.width) != (720, 1280) or source.count < args.frames:
        parser.error("Need a 720p sequence with enough frames")
    if args.fast_path:
        fast_path.install_mlx(pipeline)
        fast_path.install_fp16(mlx_graph, mlx_kernels)
    samples.append(headroom())
    times, component = [], []
    digest = {k: hashlib.sha256() for k in ["prediction", "alpha", "checker", "cutout", "fg"]}
    rng = np.random.default_rng(20261230)
    with Footprint() as footprint, torch.no_grad():
        model = StageTwo(models, *source.padded, True).eval()
        renderer = MLXRenderer()
        checker = pipeline.checkerboard(720, 1280)
        meta = dict(output_hw=(720, 1280), model_native_hw=(720, 1280),
                    pad=(0, 0, 24, 0), screen=args.screen, despill_strength=1.)
        frames = source.frames()
        for i in range(args.frames):
            samples.append(headroom())
            baton = rng.standard_normal((1, 1, 512, 48, 80), dtype=np.float32).astype(np.float16)
            baton = torch.from_numpy(baton).float()
            begin = time.perf_counter()
            rgb, _ = pipeline.encode_frame(next(frames), source.padded)
            start = time.perf_counter()
            prediction = model(rgb[None, None], baton)
            mx.eval(prediction)
            times.append(round(1000 * (time.perf_counter() - start), 3))
            rendered = renderer(meta, set(digest)-{"prediction"}, checker, prediction[0])
            component.append(round(1000 * (time.perf_counter() - begin), 3))
            digest["prediction"].update(np.ascontiguousarray(prediction))
            for name, pixels in rendered.items():
                digest[name].update(np.ascontiguousarray(pixels))
            del rgb, baton, prediction, pixels, rendered
            samples.append(headroom())
    print(json.dumps(dict(fast_path=args.fast_path, screen=args.screen, stage2_ms=times,
                          decode_stage2_render_ms=component,
                          sha256={k: v.hexdigest() for k, v in digest.items()},
                          peak_mib=round(footprint.peak / 1024**2, 1),
                          min_available_gib=min(x for x,y in samples), max_pressure=max(y for x,y in samples))))


if __name__ == "__main__":
    main()
