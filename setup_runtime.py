#!/usr/bin/env python3
"""Install public CorridorKey runtimes in a user-chosen private directory."""
import argparse, hashlib, os, platform, shutil, subprocess, sys, tarfile, tempfile, urllib.request
from pathlib import Path

HERE=Path(__file__).resolve().parent
MLX_PIN="74065491ebd2eddea494ab34c15a6d84d7415353"
MPS_PIN="2ff9d29f907ae5da39f66b40eb20924e63f857db"
MODEL_PIN="cf44a8db3f024bb49fd59daa408848ccf05f7477"
PROFILES={
 "fp16":("cdelta/CorridorKey-v2-MLX-fp16","3c75d4756579e2bdd21307c64a1af381bde1cdc1"),
 "fp32":("cdelta/CorridorKey-v2-MLX-fp32","7bb9a4443d5f1b4b696bcc0547d49ae0ac5e5f7e"),
 "q8":("cdelta/CorridorKey-v2-MLX-8bit","d71d2e1b27021bdea614d8e4de4e5aa662e7dd41"),
}
MAMBA={
 "arm64":("osx-arm64","9288bb5412a65b1f71ee0651292750fe53c91bd49561707a5d4d164d6afdeb6f"),
 "x86_64":("osx-64","535116f6c9ef426f43ca9500615954951fc6f0664f98d43f0d20bc02d6ee8acf"),
}
HASHES={
 "weights/corridorkey_v2.safetensors":"c43596de98cc8866d577c8a9f9ea239acdf3f7a130ff24e25db4375a50590436",
 "weights/foundation_stats.safetensors":"924783ceddd293fd470126332ce328166faea6c4c8d2f36402d5b95187166af3",
 "vfms/cradio/C-RADIOv4-SO400M/model.safetensors":"23e0c117de49d4ce909150fe6658d470829e6639647c7a5b035ce82e0d5b763c",
 "vfms/moge/model.pt":"16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6",
}
def run(args,env=None,cwd=None): subprocess.run([str(x) for x in args],check=True,env=env,cwd=cwd)

def clone(repo,revision,path):
    path.mkdir(exist_ok=True)
    if not (path/".git").is_dir():
        if any(path.iterdir()):
            raise RuntimeError(f"Refusing to change nonempty non-repository {path}")
        run(["git","-C",path,"init"])
    def git(*args):
        return subprocess.run(["git","-C",str(path),*args],capture_output=True,text=True)
    head=git("rev-parse","--verify","HEAD")
    if head.returncode==0:
        actual=head.stdout.strip()
        if actual!=revision:raise RuntimeError(f"Refusing to change existing checkout {path}: {actual} != {revision}")
        return
    # First-run interruption may leave an empty or unborn checkout. Only resume
    # the known publisher's empty repository; never overwrite a worktree.
    if any(item.name!=".git" for item in path.iterdir()):
        raise RuntimeError(f"Refusing to change nonempty interrupted checkout {path}")
    remote=git("remote","get-url","origin")
    if remote.returncode!=0:
        run(["git","-C",path,"remote","add","origin",repo])
    elif remote.stdout.strip()!=repo:
        raise RuntimeError(f"Refusing to change checkout with unexpected origin {path}")
    run(["git","-C",path,"fetch","--depth=1","origin",revision])
    run(["git","-C",path,"checkout","--detach","FETCH_HEAD"])
    actual=subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD"],text=True).strip()
    if actual!=revision:raise RuntimeError(f"Unexpected checkout {path}: {actual} != {revision}")

def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def mamba(root,arch):
    target=root/"micromamba"
    if target.is_file():return target
    subdir,sha=MAMBA[arch]
    data=urllib.request.urlopen(f"https://conda.anaconda.org/conda-forge/{subdir}/micromamba-2.10.0-1.tar.bz2").read()
    if hashlib.sha256(data).hexdigest()!=sha:raise RuntimeError("micromamba checksum mismatch")
    with tempfile.NamedTemporaryFile(dir=root) as archive:
        archive.write(data);archive.flush()
        with tarfile.open(archive.name,"r:bz2") as tar:
            target.write_bytes(tar.extractfile(tar.getmember("bin/micromamba")).read())
    target.chmod(0o755);return target

def environment(root,arch,env,intel=False):
    prefix=root/".venv"
    py=prefix/"bin/python"
    if intel:
        # Native Intel dependency builds from conda-forge. No old/unpatched Torch wheel.
        if not py.exists():
            tool=mamba(root,arch)
            run([tool,"--no-rc","create","-y","--platform","osx-64","-p",prefix,"-c","conda-forge","--strict-channel-priority",
                 "python=3.12","pytorch=2.9.1=cpu_generic*","torchvision=0.24.1=cpu*","numpy<2","pip","psutil","moderngl=5.13.0"],env)
        return py,["-m","pip","install"]
    uv=shutil.which("uv")
    if not py.exists():
        if uv:run([uv,"venv","--python","3.12",prefix],env)
        elif shutil.which("python3.12"):run(["python3.12","-m","venv",prefix],env)
        else:raise RuntimeError("Install Python 3.12 or uv first; no system install attempted.")
    if uv: return py,[uv,"pip","install","--python",py]
    # A previous beta could have made a uv venv without pip. Repair it locally.
    if subprocess.run([str(py),"-m","pip","--version"],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=0:
        run([py,"-m","ensurepip","--upgrade"],env)
    return py,["-m","pip","install"]

def install(py,installer,packages,env):
    cmd=([py]+installer if installer[0]=="-m" else installer)+packages
    run(cmd,env)

def download_mlx(root,py,precision,size,env):
    repo,rev=PROFILES[precision];target=root/f"models-{precision}";target.mkdir(exist_ok=True)
    sub="" if precision=="fp32" else precision+"/"
    families=[sub+size+"-t1",sub+size+"-t4"]
    patterns=["LICENSE","README.md","SHA256SUMS","*NOTICES.md","model-manifest.json"]+[f+"/*" for f in families]
    code="from huggingface_hub import snapshot_download; snapshot_download(repo_id="+repr(repo)+", revision="+repr(rev)+", local_dir="+repr(str(target))+", allow_patterns="+repr(patterns)+", max_workers=4)"
    run([py,"-c",code],env)
    checks={}
    for line in (target/"SHA256SUMS").read_text().splitlines():
        h,n=line.split(maxsplit=1);checks[n.strip()]=h
    required=[target/families[0]/"stats.json"]
    required += [target/families[0]/component/name for component in ("rvm","foundations","stage1","stage2") for name in ("graph.json","weights.safetensors")]
    required += [target/families[1]/"stage1"/name for name in ("graph.json","weights.safetensors")]
    if not all(f.is_file() for f in required):raise RuntimeError("Required profile data is missing")
    for family in families:
        for f in (target/family).rglob("*"):
            if f.is_file():
                path=f.relative_to(target).as_posix()
                if checks.get(path)!=digest(f):raise RuntimeError(f"profile checksum mismatch: {path}")
    print("Verified profile assets",precision,size)

def compatible_backend(arch, major, requested):
    if arch=="x86_64" and requested=="mlx":raise ValueError("MLX requires Apple Silicon")
    if major<14:raise ValueError("The pinned runtime requires macOS 14 or newer; the app shell alone supports macOS 12.")
    if arch=="arm64" and major<26:
        if requested=="mlx":raise ValueError("The pinned MLX wheel requires macOS 26 or newer; use MPS on this system.")
        return "mps"
    return requested

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime",type=Path,default=HERE/".runtime")
    p.add_argument("--backend",choices=("all","mlx","mps"),default="all")
    p.add_argument("--precision",choices=tuple(PROFILES),default="fp16")
    p.add_argument("--profile",choices=("768x1280","1024x1536"),default="768x1280")
    a=p.parse_args()
    if platform.system()!="Darwin":p.error("This installer targets macOS.")
    arch=platform.machine()
    if arch not in MAMBA:p.error("Unsupported architecture")
    intel=arch=="x86_64"
    try:
        requested=a.backend
        a.backend=compatible_backend(arch,int(platform.mac_ver()[0].split(".")[0]),requested)
    except ValueError as exc: p.error(str(exc))
    if a.backend!=requested:print("This macOS cannot install the pinned MLX wheel; setting up MPS instead.")
    root=a.runtime.expanduser().resolve(); root.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env.update(UV_CACHE_DIR=str(root/"uv-cache"),HF_HOME=str(root/"hf-cache"),
          HF_HUB_DISABLE_IMPLICIT_TOKEN="1",HF_HUB_DISABLE_XET="1",MAMBA_ROOT_PREFIX=str(root/"mamba-root"))
    py,installer=environment(root,arch,env,intel)
    if intel:
        # Keep conda's Torch build, install required Python additions, then verify version.
        install(py,installer,["opencv-python==4.11.0.86","safetensors==0.8.0","huggingface-hub==0.36.2","numpy<2"],env)
        run([py,"-c","import torch; assert torch.__version__.split('+')[0]=='2.9.1'"],env)
    else:
        install(py,installer,["-r",str(HERE/"docs/requirements-m5.lock")],env)
    if not intel and a.backend in ("all","mlx"):
        install(py,installer,["-r",str(HERE/"docs/requirements-mlx.lock")],env)
        clone("https://github.com/peterteravskis/corridorkey-v2-mlx.git",MLX_PIN,root/"mlx")
        download_mlx(root,py,a.precision,a.profile,env)
    if a.backend in ("all","mps") or intel:
        clone("https://github.com/magnoborgo/CorridorKey2.0.git",MPS_PIN,root/"mps")
        if intel:install(py,installer,["-r",str(root/"mps/requirements.txt")],env)
        run([py,HERE/"patch_backend.py",root/"mps"],env)
        run([py,root/"mps/scripts/download_weights.py","--corridorkey_revision",MODEL_PIN],env)
        for rel,sha in HASHES.items():
            if digest(root/"mps"/rel)!=sha:raise RuntimeError(f"model checksum mismatch: {rel}")
    print("Runtime ready at",root)
    print("Use the doctor command to check backend capabilities. Intel remains hardware-unverified.")
if __name__=="__main__":main()
