import contextlib
import dataclasses
import io
import json
from pathlib import Path
import signal
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import ckmac as c
import fast_path


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(c.CANCELLED.clear)
        self.root = Path(folder.name)
        self.media = c.Media(self.root / "name ; -$().mov", 1280, 720, 8, 24, "video")
        self.plan = c.Plan(self.media, "mlx", "fp16", 4, 2, 5.4, "video")

    def test_reserve_even_with_one_worker(self):
        for total, available in [(16, 3.6), (16, 6.89), (9, 8), (None, None), (16, None)]:
            self.assertTrue(c.admission_error(self.plan, total, available))
        self.assertIsNone(c.admission_error(self.plan, 16, 6.9))
        self.assertEqual(c.concurrency([self.plan]*2, 16, 12.29, 2), 1)
        with patch("ckmac.os.cpu_count", return_value=10):
            self.assertEqual(c.concurrency([self.plan]*2, 16, 12.3, 2), 2)

    def test_refusal_and_dry_run_never_spawn_backend(self):
        output = self.root / "out"
        args = ["run", "clip", "--output-dir", str(output), "--fast-path"]
        for dry in (False, True):
            log = io.StringIO()
            with (patch("ckmac.probe", return_value=self.media),
                  patch("ckmac.choose", return_value=self.plan),
                  patch("ckmac.memory_budget", return_value=(16, 3.5)),
                  patch("signal.signal"), patch("ckmac.worker") as worker,
                  contextlib.redirect_stdout(log)):
                self.assertEqual(c.main(args + (["--dry-run"] if dry else [])), 0 if dry else 1)
            worker.assert_not_called()
            self.assertFalse(output.exists())
            plan = json.loads(log.getvalue().splitlines()[0])
            self.assertEqual(plan["workers"], 0)
            self.assertIn("6.90", plan["admission_error"])

    def test_low_memory_default_and_opt_in_rejected(self):
        for fast in (False, True):
            for backend, estimate in (("mlx", 5.4), ("mps", 8.0), ("cpu", 8.0)):
                plan=dataclasses.replace(self.plan,backend=backend,estimate_gib=estimate)
                output=self.root / "out"
                args=["run","clip","--output-dir",str(output)] + (["--fast-path"] if fast else [])
                with (patch("ckmac.probe", return_value=self.media),
                      patch("ckmac.choose", return_value=plan),
                      patch("ckmac.memory_budget", return_value=(8,7)),
                      patch("signal.signal"), patch("ckmac.worker") as worker,
                      contextlib.redirect_stdout(io.StringIO()) as log):
                    self.assertEqual(c.main(args),1)
                    worker.assert_not_called()
                    self.assertFalse(output.exists())
                    self.assertEqual(json.loads(log.getvalue().splitlines()[0])["workers"],0)

    def test_mixed_queue_finishes_eligible_clip_and_reports_partial(self):
        second=dataclasses.replace(self.media,path=self.root / "larger.mov",width=1920,height=1080)
        larger=dataclasses.replace(self.plan,media=second,backend="mps",estimate_gib=8.0)
        args=["run","first","second","--output-dir",str(self.root / "out")]
        for fast in (False,True):
            with (patch("ckmac.probe",side_effect=lambda path,_fps: self.media if str(path)=="first" else second),
                  patch("ckmac.choose",side_effect=lambda _root,m,*_args: self.plan if m==self.media else larger),
                  patch("ckmac.memory_budget",return_value=(16,8)), patch("signal.signal"),
                  patch("ckmac.worker",return_value=True) as worker,
                  contextlib.redirect_stdout(io.StringIO()) as log):
                self.assertEqual(c.main(args + (["--fast-path"] if fast else [])),1)
                worker.assert_called_once()
                self.assertEqual(worker.call_args.args[1],self.plan)
                events=[json.loads(line) for line in log.getvalue().splitlines()]
                self.assertEqual(events[0]["workers"],1)
                self.assertEqual(events[0]["deferred_count"],1)
                self.assertIsNone(events[0]["plans"][0]["admission_error"])
                self.assertIn("9.50",events[0]["plans"][1]["admission_error"])
                self.assertEqual(events[1]["event"],"deferred")
                self.assertEqual(events[-1],dict(event="summary",verified=1,deferred=1,failed=0,cancelled=False))

    def test_recheck_queued_worker(self):
        with patch("ckmac.memory_budget", return_value=(16, 5)), patch("ckmac.emit") as event:
            self.assertFalse(c.worker(self.root, self.plan, self.root, None, 1))
        self.assertEqual(event.call_args.kwargs["event"], "error")
        self.assertFalse(list(self.root.iterdir()))

    def test_commands_preserve_every_backend_option(self):
        py = self.root / ".venv/bin/python"
        py.parent.mkdir(parents=True)
        py.touch()
        for backend in ("mlx", "cpu", "mps"):
            plan = dataclasses.replace(self.plan, backend=backend)
            args = (self.root, plan, self.root / "out", "blue", .7, 3, ["alpha", "cutout"],
                    self.root / "hint", self.root / "hints")
            baseline, cwd = c.command(*args)
            candidate, work = c.command(*args, fast_path=True)
            self.assertEqual(cwd, work)
            self.assertEqual(candidate[:3], [str(py), str(c.SOURCE_ROOT / "fast_path.py"), backend])
            self.assertEqual(candidate[3:], baseline[3 if backend == "mlx" else 2:])
            self.assertIn(str(self.media.path), candidate)
            self.assertNotIn("fast_path.py", " ".join(baseline))

    def test_changed_sources_refused(self):
        path = self.root / "publisher.py"
        path.write_text("different")
        with self.assertRaisesRegex(RuntimeError, "Retry without"):
            fast_path.check_sources(self.root, {path.name: "0"*64})

    def test_single_frame_sequence_probed_once(self):
        (self.root / "0.png").touch()
        (self.root / ".ignored.png").touch()
        with patch("ckmac.ffprobe", return_value={"width": 13, "height": 7}) as probe:
            self.assertEqual(c.probe(self.root).frames, 1)
            probe.assert_called_once()

    def test_verification_uses_decoded_frames_in_order(self):
        kinds = ["checker", "alpha", "cutout"]
        for name in ("alpha.mp4", "checker.mp4", "cutout.mov"):
            (self.root / name).touch()
        stream = dict(width=1280, height=720, nb_read_frames="8", nb_frames="8",
                      codec_name="prores", pix_fmt="yuva444p12le")
        with patch("ckmac.ffprobe", return_value=stream) as probe:
            result = c.verify_outputs(self.root, self.plan, self.root, kinds, 8)
            self.assertEqual([s["kind"] for s in result], kinds)
            self.assertEqual(probe.call_count, 3)
            for call in probe.call_args_list:
                self.assertEqual(call.kwargs, {"count": True, "threads": 2})
        for corrupt in (dict(nb_read_frames="7"), dict(nb_read_frames="N/A"),
                        dict(width=640), dict(pix_fmt="yuv444p12le"), dict(codec_name="h264")):
            with patch("ckmac.ffprobe", return_value=stream | corrupt), self.assertRaises(RuntimeError):
                c.verify_outputs(self.root, self.plan, self.root, kinds, 8)

    def test_png_rejects_missing_or_reduced_alpha(self):
        folder = self.root / "cutout"
        folder.mkdir()
        for index in range(8):
            (folder / f"{index}.png").touch()
        for fmt in ("rgba", "rgb48be"):
            with (patch("ckmac.ffprobe", return_value=dict(width=1280, height=720, pix_fmt=fmt)),
                  self.assertRaisesRegex(RuntimeError, "16-bit")):
                c.verify_outputs(self.root, dataclasses.replace(self.plan, output="png"),
                                 self.root, ["cutout"], 8)

    def test_cancel_stops_real_subprocess_and_blocks_next(self):
        with c.active_process([sys.executable, "-c", "import time; time.sleep(30)"]) as proc:
            c.cancel()
            self.assertEqual(proc.wait(timeout=3), -signal.SIGTERM)
        self.assertFalse(c._ACTIVE)
        with self.assertRaisesRegex(RuntimeError, "Cancelled"):
            with c.active_process([sys.executable, "-V"]):
                self.fail("started after cancellation")

    def test_worker_cancellation_and_invalid_cast_never_complete(self):
        args = SimpleNamespace(screen="blue", despill=1, outputs=["cutout"],
                               hint=None, hint_video=None, fast_path=False)
        for status, script in (
            ("failed", "print('invalid value encountered in cast')"),
            ("cancelled", "import time; print('started', flush=True); time.sleep(30)"),
        ):
            out = self.root / status
            out.mkdir()
            events = []

            def collect(**message):
                events.append(message["event"])
                if message["event"] == "progress" and status == "cancelled":
                    c.cancel()

            with (patch("ckmac.emit", side_effect=collect),
                  patch("ckmac.memory_budget", return_value=(16, 10)),
                  patch("ckmac.command", return_value=([sys.executable, "-c", script], out)),
                  patch("ckmac.verify_outputs") as verify):
                self.assertFalse(c.worker(self.root, self.plan, out, args, 2))
            verify.assert_not_called()
            record = json.loads(next(out.glob("*/job.json")).read_text())
            self.assertEqual(record["status"], status)
            self.assertEqual(events, ["start", "progress", status])
            self.assertFalse(c._ACTIVE)
