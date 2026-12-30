import pathlib
import subprocess
import sys
import tempfile
import unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from setup_runtime import clone, compatible_backend

class InterruptedCheckoutTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=pathlib.Path(self.tmp.name)
        self.source=self.root/'source'; self.source.mkdir()
        self.git(self.source,'init','-q')
        (self.source/'engine.txt').write_text('fixture')
        self.git(self.source,'add','engine.txt')
        self.git(self.source,'-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','-qm','fixture')
        self.pin=self.git(self.source,'rev-parse','HEAD')
        self.dest=self.root/'dest'
    def tearDown(self): self.tmp.cleanup()
    def git(self,path,*args):
        return subprocess.check_output(['git','-C',str(path),*args],text=True).strip()
    def test_empty_dir_recovery(self):
        self.dest.mkdir()
        clone(str(self.source),self.pin,self.dest)
        self.assertEqual(self.git(self.dest,'rev-parse','HEAD'),self.pin)
        clone(str(self.source),self.pin,self.dest)
    def test_unborn_matching_remote_recovery(self):
        self.dest.mkdir(); self.git(self.dest,'init','-q'); self.git(self.dest,'remote','add','origin',str(self.source))
        clone(str(self.source),self.pin,self.dest)
        self.assertEqual((self.dest/'engine.txt').read_text(),'fixture')
    def test_unborn_without_origin_recovery(self):
        self.dest.mkdir(); self.git(self.dest,'init','-q')
        clone(str(self.source),self.pin,self.dest)
        self.assertEqual(self.git(self.dest,'rev-parse','HEAD'),self.pin)
    def test_other_remote_refused(self):
        self.dest.mkdir(); self.git(self.dest,'init','-q'); self.git(self.dest,'remote','add','origin',str(self.root/'other'))
        with self.assertRaisesRegex(RuntimeError,'unexpected origin'): clone(str(self.source),self.pin,self.dest)
    def test_nonempty_directory_preserved(self):
        self.dest.mkdir(); f=self.dest/'keep.txt'; f.write_text('keep')
        with self.assertRaisesRegex(RuntimeError,'nonempty'): clone(str(self.source),self.pin,self.dest)
        self.assertEqual(f.read_text(),'keep')
class BackendCompatibilityTests(unittest.TestCase):
    def test_older_apple_silicon_uses_mps_without_mlx(self):
        self.assertEqual(compatible_backend('arm64',15,'all'),'mps')
        with self.assertRaisesRegex(ValueError,'macOS 26'): compatible_backend('arm64',15,'mlx')
    def test_current_apple_silicon_keeps_mlx(self):
        self.assertEqual(compatible_backend('arm64',26,'all'),'all')
        self.assertEqual(compatible_backend('arm64',27,'mlx'),'mlx')
    def test_older_runtime_refused_explicitly(self):
        with self.assertRaisesRegex(ValueError,'macOS 14'): compatible_backend('arm64',13,'all')
        with self.assertRaisesRegex(ValueError,'Apple Silicon'): compatible_backend('x86_64',26,'mlx')
if __name__=='__main__': unittest.main()
