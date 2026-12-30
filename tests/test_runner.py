import unittest, tempfile, pathlib, sys
from unittest.mock import patch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import ckmac as c

class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=pathlib.Path(self.temp.name)
        self.media=c.Media(pathlib.Path("/clip.mp4"),1280,720,8,24,"video")
        p=self.root/"mlx/corridorkey_mlx/cli.py";p.parent.mkdir(parents=True);p.touch()
        for f in c.profile_files(self.root,"fp16",self.media,4):
            f.parent.mkdir(parents=True,exist_ok=True);f.touch()
    def tearDown(self):self.temp.cleanup()
    def choose(self,m=None,b="auto",p="auto",fmt="video",window=4,experimental=False,arch="arm64"):
        return c.choose(self.root,m or self.media,b,p,fmt,window,experimental,arch)
    def add_mps(self):
        for f in c.mps_assets(self.root):
            f.parent.mkdir(parents=True,exist_ok=True);f.touch()
    def test_exact_profile(self):
        p=self.choose();self.assertEqual((p.backend,p.precision,p.window,p.stride),("mlx","fp16",4,2))
    def test_no_implicit_resize(self):
        m=c.Media(self.media.path,1920,1080,8,24,"video")
        with self.assertRaisesRegex(ValueError,"No matching MLX"):self.choose(m,b="mlx")
        self.add_mps();self.assertEqual(self.choose(m).backend,"mps")
    def test_short_temporal_never_silent_drop(self):
        m=c.Media(self.media.path,1280,720,3,24,"video")
        with self.assertRaises(ValueError):self.choose(m,b="mlx")
        self.add_mps();p=self.choose(m);self.assertEqual(p.window,3)
    def test_explicit_precision_not_silently_changed(self):
        self.add_mps()
        with self.assertRaisesRegex(ValueError,"precision"):self.choose(p="fp32")
    def test_cpu_explicit(self):
        self.add_mps()
        with self.assertRaisesRegex(ValueError,"experimental"):self.choose(b="cpu",arch="x86_64")
        self.assertEqual(self.choose(b="cpu",experimental=True,arch="x86_64").backend,"cpu")
    def test_intel_not_auto_claimed(self):
        self.add_mps()
        with self.assertRaisesRegex(ValueError,"Intel"):self.choose(arch="x86_64")
    def test_16GB_single_worker_limited_by_available(self):
        p=self.choose()
        self.assertEqual(c.concurrency([p,p],16,5.3,0),0)
        self.assertEqual(c.concurrency([p,p],16,6.9,0),1)
    def test_larger_memory_respects_requested_and_estimate(self):
        p=self.choose()
        with patch("ckmac.os.cpu_count",return_value=8):
            self.assertEqual(c.concurrency([p,p,p,p],32,20,2),2)
            self.assertEqual(c.concurrency([p,p,p,p],32,20,0),3)
    def test_rosetta_page_size(self):
        stats="Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 100000.\nPages inactive: 300000.\nPages speculative: 5.\n"
        self.assertEqual(c.vm_stat_available(stats),6553600000)
    def test_low_memory_refuses(self):
        with self.assertRaisesRegex(RuntimeError,"Less than 2"):c.concurrency([self.choose()],8,1.5,0)
    def test_uncalibrated_backend_serial(self):
        self.add_mps();m=c.Media(self.media.path,1920,1080,8,24,"video")
        p=self.choose(m);self.assertEqual(c.concurrency([p,p],64,50,2),1)
    def test_png_requires_matching_mlx(self):
        self.add_mps();m=c.Media(self.media.path,1920,1080,8,24,"video")
        with self.assertRaisesRegex(ValueError,"PNG"):self.choose(m,fmt="png")
    def test_command_no_shell_interpolation(self):
        p=self.choose();py=self.root/".venv/bin/python";py.parent.mkdir(parents=True);py.touch()
        dest=self.root/"out with spaces";args,_=c.command(self.root,p,dest,"blue",.7,4,["alpha","cutout"],None,None)
        self.assertIn(str(dest),args);self.assertIn("blue",args);self.assertIn("4",args)
if __name__=="__main__":unittest.main()
