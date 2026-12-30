"""Opt-in per-worker adaptations for the pinned publisher CLIs.

Run in the backend directory. No installation changes, model copies or imports
of Torch/OpenCV in the scheduler. The original CLI still owns inference.
"""
import hashlib
from pathlib import Path
import sys

MLX_FILES = {
    "corridorkey_mlx/pipeline.py": "65418ac4128e11ba95fdadaac8c442f8a5728f86c5d1518c918d7c077310d5d8",
    "corridorkey_mlx/mlx_graph.py": "ccbb2ef5a00658ddc9b3973c36d3eb8e18787007e56fc93f722cb9ea1e87b821",
    "corridorkey_mlx/mlx_kernels.py": "788f080ff0524c8ea8dc532eb28c17acaa688c9d076d68c3e41bfe55720e675d",
}
FP16_GRAPHS = {
    "768x1280-t1/stage2/graph.json": "dcd3eda40d6cc0f76d4a03a3e0ae6353a7c91269cb15beaa6909448165fb7b33",
    "768x1280-t4/stage1/graph.json": "ba6e48136977c45eab669959e1eaa6f47a67bc7e01cf13876e281da6f9563f3f",
}
TORCH_FILES = {
    "corridorkey/video_io.py": "d397a7f1e1177a0592a8cc9484833c808bf99b96967c32ad1cc5f513ae25805d",
    "corridorkey/color_utils.py": "0fa9ac26666d093bb5462ba611d6b565226abc12542da69bc5db473d628cd2cf",
    # Fresh v2 patch, or a v1 upgrade (two additional blank lines).
    "corridorkey/runtime.py": (
        "57e0b8ba576f7dfc377162525f861e7f0fe3dd8176b888c9a1962eeebd945777",
        "85582534885fe48c7aa3ea20629a73bcca9842ae6e23a03b6626fd6c49eabad7",
    ),
}
CACHE_BYTES = 24 * 1024**2


def check_sources(root, files):
    for name, expected in files.items():
        allowed = (expected,) if isinstance(expected, str) else expected
        if hashlib.sha256((root / name).read_bytes()).hexdigest() not in allowed:
            raise RuntimeError(f"Unsupported optimized runtime source {name}. Retry without --fast-path.")


def ramp(np):
    # The pinned native SDR transforms are pointwise and channel-independent.
    return np.tile(np.arange(256, dtype=np.uint8)[None, :, None], (16, 1, 3))


def install_mlx(pipeline):
    np, cv2, torch = pipeline.np, pipeline.cv2, pipeline.torch
    original = pipeline.encode_frame
    levels = ramp(np)
    model, display = original(levels, levels.shape[:2])
    model_table = model[0, 0].contiguous().numpy()
    display_table = display[0, 0].contiguous().numpy()

    def encode(raw, shape):
        if raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] != 3:
            return original(raw, shape)
        rgb = pipeline.pad_image(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), shape)
        # Preserve both layouts. The display view feeds bilinear and area resizes.
        model = torch.from_numpy(cv2.LUT(rgb, model_table)).permute(2, 0, 1).contiguous()
        display = torch.from_numpy(cv2.LUT(rgb, display_table)).permute(2, 0, 1)
        return model, display

    pipeline.encode_frame = encode


def reconstruct(mx, x, weight, bias):
    """32x32, stride 16, pad 8 transposed convolution by output phase.

    Each output residue (y % 16, x % 16) only sees a 2x2 subset of the
    kernel. Keep the native transposed convolution and FP16 bias boundary.
    Pack those 256 phases as channels, interleave, then crop the halo.
    """
    batch, channels, h, w = x.shape
    filters = weight.reshape(channels, 4, 2, 16, 2, 16).transpose(3, 5, 1, 2, 4, 0)
    tiles = mx.conv_transpose2d(x.transpose(0, 2, 3, 1), filters.reshape(1024, 2, 2, channels))
    pixels = tiles.reshape(batch, h+1, w+1, 16, 16, 4).transpose(0, 1, 3, 2, 4, 5)
    image = pixels.reshape(batch, (h+1)*16, (w+1)*16, 4)
    return (image[:, 8:-8, 8:-8, :] + bias).transpose(0, 3, 1, 2)


def install_fp16(graph, kernels):
    original = graph.execute_fp16
    mx = graph.mx

    def execute(op, args, kwargs, optimizations=()):
        if op == "aten.pad.default" and not kwargs and args[1:] == [[3]*4, "reflect"]:
            x = args[0]
            if x.dtype == mx.float16 and x.ndim == 4 and min(x.shape[2:]) > 3:
                return kernels.reflect_pad_layout(x, args[1])
        if (op == "aten.conv_transpose2d.input" and not kwargs
                and args[3:] == [[16, 16], [8, 8]]):
            x, weight, bias = args[:3]
            if (x.shape == (1, 1280, 48, 80) and weight.shape == (1280, 4, 32, 32)
                    and bias is not None and bias.shape == (4,)
                    and x.dtype == weight.dtype == bias.dtype == mx.float16):
                return reconstruct(mx, x, weight, bias)
        return original(op, args, kwargs, optimizations)

    graph.execute_fp16 = execute


def model_reader(reader, torch):
    # Only the staged path reads both neural stages from these readers.
    # Foundations are already on disk, neither stage consumes display/review.
    class StagedReader(reader):
        def window(self, t0, t1):
            for old in list(self.cache):
                if old < t0:
                    del self.cache[old]
            self._read_until(t1)
            model = torch.stack([self.cache[t][0] for t in range(t0, t1)])
            return model, None, None

    return StagedReader


def install_torch(io, runtime):
    np, cv2, torch = io.np, io.cv2, io.torch
    video, image = io.preprocess_video_frame_views, io.preprocess_frame_dir_path
    levels = ramp(np)
    shape = levels.shape[:2]
    model, display, _ = video(levels, dict(model_native_hw=shape, shape_hw=shape), need_model=True)
    # OpenCV can look up opaque 16-bit words. Reinterpret the exact BF16 bits.
    model_table = model[0, 0].contiguous().view(torch.int16).numpy()
    display_table = display[0, 0].contiguous().view(torch.int16).numpy()
    cache = {}
    cached_bytes = 0

    def convert(raw, meta, *, need_model):
        if (raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[2] != 3
                or raw.shape[:2] != meta["model_native_hw"] or io.has_linear_adjust(meta)):
            return video(raw, meta, need_model=need_model)
        rgb, _ = io.center_pad_to_shape(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), *meta["shape_hw"])

        def lookup(table):
            return torch.from_numpy(cv2.LUT(rgb, table)).view(torch.bfloat16).permute(2, 0, 1)

        display = lookup(display_table)
        return lookup(model_table) if need_model else None, display, display

    def read(path, meta, *, need_model):
        nonlocal cached_bytes
        if (meta.get("exr_linear") or path.lower().endswith(".exr")
                or meta["native_hw"] != meta["model_native_hw"] or io.has_linear_adjust(meta)):
            return image(path, meta, need_model=need_model)
        raw = cache.get(path)
        if raw is None:
            # Match the pinned directory reader, including its IMREAD_COLOR policy.
            raw = cv2.imread(path, cv2.IMREAD_COLOR)
            if raw is None:
                raise FileNotFoundError(path)
            if raw.shape[:2] != meta["native_hw"]:
                return image(path, meta, need_model=need_model)
            if (raw.nbytes * meta["num_frames"] <= CACHE_BYTES
                    and cached_bytes + raw.nbytes <= CACHE_BYTES):
                cache[path] = raw
                cached_bytes += raw.nbytes
        return convert(raw, meta, need_model=need_model)

    io.preprocess_frame_dir_path = read
    io.preprocess_video_frame_views = convert
    runtime.SequentialFrameDirWindowReader = model_reader(io.SequentialFrameDirWindowReader, torch)
    runtime.SequentialVideoWindowReader = model_reader(io.SequentialVideoWindowReader, torch)


def main():
    backend = sys.argv.pop(1)
    root = Path.cwd()
    sys.path.insert(0, str(root))
    if backend == "mlx":
        check_sources(root, MLX_FILES)
        from corridorkey_mlx import cli, pipeline
        install_mlx(pipeline)
        args = cli.parser().parse_args()
        if (args.precision == "fp16" and args.kernel_mode == "enabled"
                and (args.height, args.width, args.hann_chunk) == (768, 1280, 4)):
            check_sources(args.model_root / "fp16", FP16_GRAPHS)
            from corridorkey_mlx import mlx_graph, mlx_kernels
            install_fp16(mlx_graph, mlx_kernels)
            print("Fast path: FP16 reflection layout and phase reconstruction")
        print("Fast path: MLX SDR input")
        return cli.main()
    if backend not in ("cpu", "mps") or "--low_vram" not in sys.argv:
        raise ValueError("Fast Torch I/O requires a staged CPU or MPS worker")
    check_sources(root, TORCH_FILES)
    import infer
    from corridorkey import runtime, video_io
    install_torch(video_io, runtime)
    print("Fast path: staged SDR input and model-only windows")
    return infer.main()


if __name__ == "__main__":
    raise SystemExit(main())
