"""Small tests for opt-in adapters. The pinned runtime tests use CPU only."""
import os
from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

import fast_path

RUNTIME = Path(os.environ.get("CK_RUNTIME", ".runtime")).resolve()


class DispatchTests(unittest.TestCase):
    def test_unrelated_ops_retain_original_dispatch(self):
        graph = Mock()
        original = graph.execute_fp16
        kernels = Mock()
        fast_path.install_fp16(graph, kernels)
        for op, args in [("aten.pad.default", [None, [3]*4, "constant"]),
                         ("aten.conv_transpose2d.input", [None]*3 + [[8, 8], [4, 4]]),
                         ("aten.conv2d.default", [])]:
            graph.execute_fp16(op, args, {}, ("padding",))
            original.assert_called_with(op, args, {}, ("padding",))
        kernels.reflect_pad_layout.assert_not_called()

    def test_windows_keep_only_needed_overlap(self):
        class Reader:
            cache = {}
            next_t = 0

            def _read_until(self, end):
                for i in range(self.next_t, end):
                    self.cache[i] = (i, "display", "review")
                self.next_t = end

        torch = Mock()
        torch.stack.side_effect = list
        reader = fast_path.model_reader(Reader, torch)()
        for t in (0, 2, 3):
            expected = list(range(t, t+4))
            self.assertEqual(reader.window(t, t+4), (expected, None, None))
            self.assertEqual(list(reader.cache), expected)


@unittest.skipUnless((RUNTIME / "mlx/corridorkey_mlx/pipeline.py").is_file()
                     and (RUNTIME / "mps/corridorkey/video_io.py").is_file()
                     and all(find_spec(name) for name in ("torch", "numpy", "cv2")),
                     "Requires both pinned runtime packages and their Python environment")
class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sys, "path", [str(RUNTIME / p) for p in ("mlx", "mps")] + sys.path):
            from corridorkey_mlx import pipeline
            from corridorkey import runtime, video_io
        cls.pipeline, cls.io, cls.runtime = pipeline, video_io, runtime
        cls.np = pipeline.np
        cls.raw = cls.np.random.default_rng(42).integers(256, size=(33, 65, 3), dtype="uint8")
        cls.meta = dict(native_hw=(33, 65), model_native_hw=(33, 65), shape_hw=(128, 128), num_frames=1)
        fast_path.check_sources(RUNTIME / "mlx", fast_path.MLX_FILES)
        fast_path.check_sources(RUNTIME / "mps", fast_path.TORCH_FILES)

    def assert_views_equal(self, a, b):
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            if x is None:
                self.assertIsNone(y)
            else:
                self.assertEqual(x.dtype, y.dtype)
                self.assertEqual(x.stride(), y.stride())
                self.assertTrue(x.equal(y))

    def test_reconstruction_phase_order_and_crop(self):
        # Compare against direct scatter-add using exact small integers.
        np = self.np
        rng = np.random.default_rng(13)
        x = rng.integers(-2, 3, (1, 2, 3, 5))
        weight = rng.integers(-4, 5, (2, 4, 32, 32))
        bias = np.arange(4)
        expected = np.zeros((1, 4, 64, 96), dtype=int)
        for y in range(3):
            for u in range(5):
                patch = np.einsum("c,coij->oij", x[0, :, y, u], weight)
                expected[0, :, 16*y:16*y+32, 16*u:16*u+32] += patch

        def stride_one(image, kernel):
            tiles = np.zeros((1, 4, 6, 1024), dtype=int)
            for i in range(2):
                for j in range(2):
                    tiles[:, i:i+3, j:j+5] += image @ kernel[:, i, j, :].T
            return tiles

        result = fast_path.reconstruct(Mock(conv_transpose2d=stride_one), x, weight, bias)
        np.testing.assert_array_equal(result, expected[:, :, 8:-8, 8:-8] + bias[None, :, None, None])

    def test_mlx_levels_odd_padding_and_fallbacks(self):
        original = self.pipeline.encode_frame
        with patch.object(self.pipeline, "encode_frame", original):
            fast_path.install_mlx(self.pipeline)
            for frame in (fast_path.ramp(self.np), self.raw, self.raw[:, :, 0],
                          self.raw.astype("uint16") * 257, self.np.pad(self.raw, ((0,0),(0,0),(0,1)))):
                shape = (128, 256)
                self.assert_views_equal(original(frame, shape), self.pipeline.encode_frame(frame, shape))

    def test_staged_inputs_and_bounded_cache(self):
        video = self.io.preprocess_video_frame_views
        image = self.io.preprocess_frame_dir_path
        with (patch.object(self.io, "preprocess_video_frame_views", video),
              patch.object(self.io, "preprocess_frame_dir_path", image),
              patch.object(self.runtime, "SequentialFrameDirWindowReader"),
              patch.object(self.runtime, "SequentialVideoWindowReader"),
              tempfile.TemporaryDirectory() as temp):
            fast_path.install_torch(self.io, self.runtime)
            for need in (True, False):
                for meta in (self.meta, self.meta | dict(linear_brightness=.8),
                             self.meta | dict(model_native_hw=(24, 48))):
                    self.assert_views_equal(video(self.raw, meta, need_model=need),
                                            self.io.preprocess_video_frame_views(self.raw, meta, need_model=need))
            for count, reads in ((1, 1), (100000, 2)):
                path = str(Path(temp) / f"{count}.png")
                self.assertTrue(self.io.cv2.imwrite(path, self.raw))
                meta = self.meta | dict(num_frames=count)
                expected = [image(path, meta, need_model=need) for need in (False, True)]
                with patch.object(self.io.cv2, "imread", wraps=self.io.cv2.imread) as read:
                    for need, views in zip((False, True), expected):
                        self.assert_views_equal(views, self.io.preprocess_frame_dir_path(path, meta, need_model=need))
                    self.assertEqual(read.call_count, reads)
