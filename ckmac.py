#!/usr/bin/env python3
"""Independent local CorridorKey 2.0 job runner. No bundled model or paid plugin."""
from __future__ import annotations
import argparse, concurrent.futures, dataclasses, json, math, os, pathlib, platform
import shutil, signal, subprocess, sys, threading, time, uuid, re
from fractions import Fraction
from pathlib import Path
from contextlib import contextmanager

GIB = 1024**3
SOURCE_ROOT = Path(__file__).resolve().parent
RUNTIME = Path(os.environ.get("CK_RUNTIME", SOURCE_ROOT / ".runtime")).expanduser()
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".exr"}
OUTPUTS = {"alpha", "fg", "checker", "cutout"}
CANCELLED = threading.Event()
_ACTIVE: set[subprocess.Popen] = set()
_LOCK = threading.Lock()
_PRINT_LOCK = threading.Lock()

def emit(**data):
    with _PRINT_LOCK:
        print(json.dumps(data, ensure_ascii=False), flush=True)

def atomic_json(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(path)

@dataclasses.dataclass(frozen=True)
class Media:
    path: Path
    width: int
    height: int
    frames: int
    fps: float
    kind: str
    @property
    def profile(self):
        return math.ceil(self.height / 128)*128, math.ceil(self.width / 128)*128

@contextmanager
def active_process(cmd, **kwargs):
    """Keep both the backend and verification decoders cancellable."""
    if CANCELLED.is_set():
        raise RuntimeError("Cancelled")
    with subprocess.Popen(cmd, start_new_session=True, **kwargs) as proc:
        with _LOCK:
            _ACTIVE.add(proc)
        try:
            if CANCELLED.is_set():
                cancel()
            yield proc
        finally:
            with _LOCK:
                _ACTIVE.discard(proc)


def ffprobe(path: Path, count=False, threads=0) -> dict:
    exe = shutil.which("ffprobe")
    if not exe:
        raise RuntimeError("ffprobe is required. Install FFmpeg; no system changes made automatically.")
    cmd = [exe,"-v","error","-select_streams","v:0"]
    if threads: cmd += ["-threads", str(threads)]
    if count: cmd += ["-count_frames"]
    cmd += ["-show_streams","-of","json",str(path)]
    with active_process(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
        stdout, stderr = proc.communicate()
        if proc.returncode or (count and stderr.strip()):
            raise RuntimeError(f"ffprobe failed for {path.name} (exit {proc.returncode})")
    streams = json.loads(stdout).get("streams",[])
    if not streams: raise ValueError(f"No video stream: {path}")
    return streams[0]

def integer(value):
    try: return int(value)
    except (TypeError,ValueError): return 0

def probe(path: Path, default_fps=24.0) -> Media:
    path = path.expanduser().resolve(strict=True)
    if path.is_dir():
        with os.scandir(path) as entries:
            frames = sorted(x.name for x in entries if not x.name.startswith(".")
                            and Path(x.name).suffix.lower() in IMAGE_EXT and x.is_file())
        if not frames: raise ValueError(f"No image sequence in {path}")
        # The underlying engines also reject mismatched dimensions; probe endpoints cheaply.
        a = ffprobe(path / frames[0])
        b = a if len(frames) == 1 else ffprobe(path / frames[-1])
        if (a["width"],a["height"]) != (b["width"],b["height"]):
            raise ValueError(f"Sequence dimensions differ: {path}")
        return Media(path,int(a["width"]),int(a["height"]),len(frames),default_fps,"sequence")
    a=ffprobe(path)
    still=path.suffix.lower() in IMAGE_EXT
    n=1 if still else integer(a.get("nb_frames"))
    if not n: n=integer(ffprobe(path, count=True).get("nb_read_frames"))
    if n<1: raise ValueError(f"Could not determine frame count: {path}")
    fps=default_fps
    if not still:
        try: fps=float(Fraction(a.get("avg_frame_rate") or a.get("r_frame_rate")))
        except (ValueError,ZeroDivisionError,TypeError): raise ValueError(f"Could not determine FPS: {path}")
        if fps<=0: raise ValueError(f"Invalid FPS: {path}")
    return Media(path,int(a["width"]),int(a["height"]),n,fps,"still" if still else "video")

def runtime_python(root: Path) -> Path:
    p=Path(os.environ.get("CK_ENGINE_PYTHON", str(root/".venv/bin/python"))).expanduser()
    if not p.is_file():
        raise RuntimeError(f"Runtime missing at {root}. Run setup_runtime.py first.")
    return p  # preserve venv invocation path

def root_for(root, precision):
    return root/f"models-{precision}"

def profile_files(root, precision, media, window):
    directory=root_for(root,precision)
    if precision!="fp32": directory/=precision
    h,w=media.profile
    one=directory/f"{h}x{w}-t1"
    files=[one/"stats.json"]
    for component in ("rvm","foundations","stage1","stage2"):
        files += [one/component/"graph.json",one/component/"weights.safetensors"]
    if window!=1:
        files += [directory/f"{h}x{w}-t{window}"/"stage1"/x for x in ("graph.json","weights.safetensors")]
    return files

def mps_assets(root):
    d=root/"mps"
    return [d/"infer.py",d/"weights/corridorkey_v2.safetensors",d/"weights/foundation_stats.safetensors",d/"vfms/moge/model.pt",d/"vfms/rvm/pretrain_rvm_small16_256_204031069.npz",d/"vfms/cradio/C-RADIOv4-SO400M/model.safetensors"]

@dataclasses.dataclass(frozen=True)
class Plan:
    media: Media
    backend: str
    precision: str
    window: int
    stride: int
    estimate_gib: float
    output: str

def choose(root, media, backend, precision, fmt, window, experimental=False, arch=None):
    arch=arch or platform.machine()
    window=window or 4
    # The MLX release only includes 1- and 4-frame stage-one profiles.
    win=1 if media.frames==1 or window==1 else window
    candidates= ["fp16","fp32","q8"] if precision=="auto" else [precision]
    if arch=="arm64" and backend in ("auto","mlx") and fmt in ("video","png") and win in (1,4) and (media.frames>=win):
        for p in candidates:
            if (root/"mlx/corridorkey_mlx/cli.py").is_file() and all(f.is_file() for f in profile_files(root,p,media,win)):
                # Conservative 1.25x M5 FP16 observed footprint, or published estimate + headroom.
                # Only 720p FP16 T4 is independently measured at first release.
                gb={"fp16":5.4,"fp32":9.0,"q8":5.0}[p] * max(1,(media.profile[0]*media.profile[1])/(768*1280))
                return Plan(media,"mlx",p,win,max(1,win//2),gb,fmt)
    if backend=="mlx":
        raise ValueError(f"No matching MLX {media.profile[0]}x{media.profile[1]} T{win} {precision} profile; no resize or temporal downgrade.")
    if precision!="auto":
        raise ValueError("Requested MLX precision is unavailable; choose --precision auto or install matching profile.")
    if fmt=="png":
        raise ValueError("PNG sequence export currently requires an exact installed MLX profile; MPS/CPU output video or EXR.")
    # A direct still can be staged as a one-image sequence without altering it.
    if not all(f.is_file() for f in mps_assets(root)):
        raise RuntimeError("General-resolution runtime assets missing. Install MPS backend first.")
    if backend in ("mps","auto") and arch=="arm64":
        # Don't treat a failed GPU probe as CPU approval.
        return Plan(media,"mps","bf16",min(win,media.frames),max(1,min(win,media.frames)//2),8.0,fmt)
    if backend=="cpu" and experimental:
        return Plan(media,"cpu","bf16",min(win,media.frames),max(1,min(win,media.frames)//2),8.0,fmt)
    if backend=="mps" and arch!="arm64" and experimental:
        return Plan(media,"mps","bf16",min(win,media.frames),max(1,min(win,media.frames)//2),8.0,fmt)
    raise ValueError("Intel/CPU backend is experimental; explicit --backend cpu --experimental (or supported Radeon --backend mps --experimental) required.")

def vm_stat_available(text):
    page=re.search(r"page size of (\d+) bytes",text)
    if not page:return None
    pages={name:int(n) for name,n in re.findall(r"^Pages (free|inactive|speculative):\s*(\d+)\.",text,re.M)}
    if "free" not in pages or "inactive" not in pages:return None
    return int(page.group(1))*(pages["free"]+pages["inactive"])

def memory_budget(root):
    try:
        py = runtime_python(root)
        if py == Path(sys.executable):
            import psutil
            memory = psutil.virtual_memory()
            total, available = memory.total, memory.available
        else:
            raw=subprocess.check_output([str(py),"-c","import psutil,json; m=psutil.virtual_memory(); print(json.dumps([m.total,m.available]))"],text=True)
            total, available = json.loads(raw)
        if platform.system()=="Darwin":
            # Rosetta psutil may multiply actual 16 KiB host pages by 4 KiB.
            # Use the kernel-reported page size and conservative free + inactive.
            kernel=vm_stat_available(subprocess.check_output(["/usr/bin/vm_stat"],text=True))
            if kernel is None: return total/GIB, None
            available=min(total,kernel)
        return total/GIB,available/GIB
    except Exception:
        return None,None

def admission_error(plan, total, available):
    if total is None or available is None:
        return "Cannot verify available memory. Check the runtime and vm_stat before inference."
    needed = plan.estimate_gib
    if total < needed + 4 or available < needed + 1.5:
        return (f"{plan.backend} requires {needed + 1.5:.2f} GiB available and "
                f"{needed + 4:.2f} GiB total including reserve. "
                f"Measured {available:.2f} GiB available of {total:.2f} GiB.")
    return None


def concurrency(plans, total, available, requested):
    # Reserve at least 1.5 GiB free and 4 GiB of total for system/other work.
    if total is None or available is None: return 0
    if available<2: raise RuntimeError("Less than 2 GiB available; free memory before inference.")
    largest=max(p.estimate_gib for p in plans)
    limit=int(min(total-4,available-1.5)/largest)
    if limit < 1: return 0
    # General backend and non-720p precision are uncalibrated.
    if any(p.backend!="mlx" or p.precision!="fp16" or p.media.profile!=(768,1280) or p.window!=4 for p in plans):
        limit=1
    return max(1,min(len(plans),limit,requested or len(plans),max(1,(os.cpu_count() or 2)//2)))

def command(root, plan, dest, screen, despill, threads, outputs, hint, hint_video, fast_path=False):
    py=str(runtime_python(root)); media=plan.media; cwd=root/plan.backend
    if plan.backend=="mlx":
        h,w=media.profile
        entry = [str(SOURCE_ROOT/"fast_path.py"), "mlx"] if fast_path else ["-m","corridorkey_mlx"]
        cmd=[py,*entry,"--compile","--model-root",str(root_for(root,plan.precision)),"--precision",plan.precision,
             "--height",str(h),"--width",str(w),"--input",str(media.path),"--output-dir",str(dest),
             "--hann-chunk",str(plan.window),"--hann-stride",str(plan.stride),"--screen",screen,
             "--despill-strength",str(despill),"--threads",str(threads),"--benchmark-json",str(dest/"benchmark.json"),
             "--outputs",*outputs]
        if plan.output=="png": cmd+=["--image-sequence"]
        elif media.kind=="sequence" and media.fps!=24.0:
            raise ValueError("MLX image-sequence video export uses 24 fps; use video input or MPS for a custom frame rate.")
        if hint: cmd+=["--hint-first-frame",str(hint)]
        if hint_video: cmd+=["--hint-video",str(hint_video)]
        return cmd,cwd
    cwd=root/"mps"
    entry = [str(SOURCE_ROOT/"fast_path.py"), plan.backend] if fast_path else [str(cwd/"infer.py")]
    cmd=[py,*entry,"--device",plan.backend,"--input",str(media.path),"--output_dir",str(dest),
         "--low_vram","--hann_chunk",str(plan.window),"--hann_stride",str(plan.stride),
         "--screen",screen,"--despill_strength",str(despill),"--frame_dir_fps",str(media.fps),
         "--temp_dir",str(dest/"scratch"),"--ffmpeg_threads",str(threads),"--outputs",*outputs,
         "--low_vram_foundation_chunk","1","--low_vram_swin_window_batch","1"]
    if plan.output=="exr":cmd+=["--output_format","exr"]
    if hint:cmd+=["--hint_first_frame",str(hint)]
    if hint_video:cmd+=["--hint_video",str(hint_video)]
    return cmd,cwd

def verify_outputs(root, plan, dest, outputs, threads=1):
    # Amortize probe startup across short exports. Keep the full decoder pool
    # for long or large movies and never multiply it by the number of outputs.
    parallel = min(3, len(outputs), max(1, threads // 2))
    if (plan.output == "exr" or plan.media.width * plan.media.height > 1920 * 1080
            or (plan.output == "video" and plan.media.frames > 64)):
        parallel = 1
    decoder_threads = threads // parallel if parallel > 1 else 0

    def verify(kind):
        if plan.backend == "mlx" and plan.output == "png":
            files = sorted((dest / kind).glob("*.png"))
            if len(files) != plan.media.frames:
                raise RuntimeError(f"{kind}: {len(files)} frames, expected {plan.media.frames}")
            for f in dict.fromkeys((files[0], files[-1])):
                s = ffprobe(f, threads=decoder_threads)
                if (s["width"], s["height"]) != (plan.media.width, plan.media.height):
                    raise RuntimeError(f"{f.name}: native dimensions changed")
                if kind == "cutout" and not s.get("pix_fmt", "").startswith("rgba64"):
                    raise RuntimeError("Cutout is missing 16-bit RGBA")
            return {"kind": kind, "frames": len(files), "path": str(dest / kind)}
        if plan.output == "exr":
            files = [x for x in dest.rglob("*.exr") if kind in str(x.relative_to(dest)).lower()]
            if len(files) != plan.media.frames:
                raise RuntimeError(f"{kind}: {len(files)} EXRs, expected {plan.media.frames}")
            return {"kind": kind, "frames": len(files), "path": str(files[0].parent)}
        matches = [p for p in dest.glob("*.mov" if kind == "cutout" else "*.mp4") if kind in p.stem.lower()]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one {kind} video; found {matches}")
        p = matches[0]
        s = ffprobe(p, count=True, threads=decoder_threads)
        n = integer(s.get("nb_read_frames"))
        if n != plan.media.frames or (s["width"], s["height"]) != (plan.media.width, plan.media.height):
            raise RuntimeError(f"{p.name}: output dimensions/frame count mismatch ({n})")
        if kind == "cutout" and (s.get("codec_name") != "prores" or not s.get("pix_fmt", "").startswith("yuva")):
            raise RuntimeError(f"{p.name}: ProRes alpha not verified")
        return {"kind": kind, "frames": n, "codec": s.get("codec_name"),
                "pixel_format": s.get("pix_fmt"), "path": str(p)}

    if parallel <= 1:
        return list(map(verify, outputs))
    with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as pool:
        return list(pool.map(verify, outputs))


def cancel(sig=None,frame=None):
    CANCELLED.set()
    with _LOCK: jobs=list(_ACTIVE)
    for proc in jobs:
        try: os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError: pass

def worker(root,plan,out_root,args,threads):
    if CANCELLED.is_set(): return False
    # Other apps may have claimed the memory since queue planning.
    error = admission_error(plan, *memory_budget(root))
    if error:
        emit(event="error", input=str(plan.media.path), error=error)
        return False
    basename=plan.media.path.stem if plan.media.kind!="sequence" else plan.media.path.name
    dest=out_root/f"{basename}-{uuid.uuid4().hex[:10]}"
    dest.mkdir(parents=False)
    if plan.media.path.is_dir() and (dest.is_relative_to(plan.media.path) or plan.media.path.is_relative_to(dest)):
        raise RuntimeError("Input/output directories cannot overlap")
    cmd,cwd=command(root,plan,dest,args.screen,args.despill,threads,args.outputs,args.hint,args.hint_video,args.fast_path)
    record={"status":"running","input":str(plan.media.path),"backend":plan.backend,"precision":plan.precision,
            "width":plan.media.width,"height":plan.media.height,"frames":plan.media.frames,"fps":plan.media.fps,
            "temporal_window":plan.window,"stride":plan.stride,"audio":"not muxed; source unchanged",
            "fast_path":args.fast_path,"threads":threads,"outputs":[]}
    atomic_json(dest/"job.json",record)
    started=time.monotonic()
    emit(event="start",input=str(plan.media.path),destination=str(dest),backend=plan.backend,frames=plan.media.frames)
    try:
        env=os.environ.copy(); env.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONUNBUFFERED="1",
             PYTORCH_ENABLE_MPS_FALLBACK="0",OMP_NUM_THREADS=str(threads),VECLIB_MAXIMUM_THREADS=str(threads),
             MKL_NUM_THREADS=str(threads))
        if plan.backend!="mlx":
            (dest/"scratch").mkdir()
            if plan.media.kind=="still":
                source_dir=dest/"scratch"/"source_still"
                source_dir.mkdir()
                shutil.copy2(plan.media.path,source_dir/("000000"+plan.media.path.suffix.lower()))
                cmd[cmd.index("--input")+1]=str(source_dir)
        with (dest/"run.log").open("w",encoding="utf-8") as log:
            invalid_cast = False
            with active_process(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1) as proc:
                for line in proc.stdout:
                    invalid_cast |= "invalid value encountered in cast" in line
                    log.write(line)
                    log.flush()
                    emit(event="progress", destination=str(dest),
                         line=re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line).strip())
                rc = proc.wait()
        record["backend_seconds"] = time.monotonic() - started
        if rc != 0:
            raise RuntimeError(f"Backend exited {rc}; see run.log")
        if invalid_cast:
            raise RuntimeError("Non-finite backend output warning; refusing to mark as verified")
        if CANCELLED.is_set():
            raise RuntimeError("Cancelled")
        verify_start = time.monotonic()
        record["outputs"] = verify_outputs(root, plan, dest, args.outputs, threads)
        record["verification_seconds"] = time.monotonic() - verify_start
        if CANCELLED.is_set():
            raise RuntimeError("Cancelled")
        record["status"]="complete"
        emit(event="complete",destination=str(dest),outputs=record["outputs"])
        return True
    except Exception as exc:
        record["status"]="cancelled" if CANCELLED.is_set() else "failed"
        record["error"]=str(exc)
        emit(event=record["status"],destination=str(dest),error=str(exc))
        return False
    finally:
        record["wall_seconds"]=time.monotonic()-started
        atomic_json(dest/"job.json",record)

def doctor(root):
    total,available=memory_budget(root)
    hw={"architecture":platform.machine(),"os":platform.platform(),"total_gib":total,"available_gib":available,
        "runtime":str(root),"ffmpeg":shutil.which("ffmpeg"),"mlx_inference_profiles":[],
        "mps_assets_present":all(p.is_file() for p in mps_assets(root))}
    for p in sorted(root.glob("models-*/**/*x*-t1")):
        if p.is_dir():hw["mlx_inference_profiles"].append(str(p.relative_to(root)))
    try:
        p=subprocess.run([str(runtime_python(root)),"-c","import torch;print(torch.backends.mps.is_available())"],capture_output=True,text=True,timeout=20)
        hw["mps_available"]=(p.returncode==0 and p.stdout.strip()=="True")
        p=subprocess.run([str(runtime_python(root)),"-c","import mlx.core as m;x=m.arange(4);m.eval(x);print(m.default_device())"],capture_output=True,text=True,timeout=20)
        hw["mlx_gpu_available"]=(p.returncode==0 and "gpu" in p.stdout)
        if not hw["mlx_gpu_available"]:hw["mlx_probe_error"]=p.stderr.strip().splitlines()[-1] if p.stderr.strip() else "No GPU"
    except Exception as exc:hw["runtime_error"]=str(exc)
    emit(event="doctor",**hw)
    return 0

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime",type=Path,default=RUNTIME)
    sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("doctor")
    run=sub.add_parser("run")
    run.add_argument("inputs",nargs="+",type=Path)
    run.add_argument("--output-dir",type=Path,required=True)
    run.add_argument("--backend",choices=("auto","mlx","mps","cpu"),default="auto")
    run.add_argument("--precision",choices=("auto","fp32","fp16","q8"),default="auto")
    run.add_argument("--format",choices=("video","png","exr"),default="video")
    run.add_argument("--screen",choices=("green","blue"),default="green")
    run.add_argument("--despill",type=float,default=1.)
    run.add_argument("--outputs",nargs="+",choices=sorted(OUTPUTS),default=["alpha","checker","cutout"])
    run.add_argument("--hint",type=Path)
    run.add_argument("--hint-video",type=Path)
    run.add_argument("--window",type=int,choices=(1,4,8,16),default=4)
    run.add_argument("--jobs",type=int,default=0,help="Maximum independent jobs (0=auto memory budget)")
    run.add_argument("--fps",type=float,default=24.)
    run.add_argument("--experimental",action="store_true")
    run.add_argument("--fast-path",action="store_true",help="Opt into pinned SDR input and MLX 720p FP16 optimizations")
    run.add_argument("--dry-run",action="store_true")
    a=p.parse_args(argv); root=a.runtime.expanduser().resolve()
    if a.cmd=="doctor":return doctor(root)
    if not math.isfinite(a.despill) or not 0<=a.despill<=1 or a.jobs<0 or not math.isfinite(a.fps) or a.fps<=0:p.error("Invalid despill, jobs or fps")
    if (a.hint or a.hint_video) and len(a.inputs)>1:p.error("Use separate runs for per-clip hints")
    if a.hint:a.hint=a.hint.resolve(strict=True)
    if a.hint_video:a.hint_video=a.hint_video.resolve(strict=True)
    try:
        signal.signal(signal.SIGTERM,cancel);signal.signal(signal.SIGINT,cancel)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4,len(a.inputs))) as pool:
            media=list(pool.map(lambda path:probe(path,a.fps), a.inputs))
        if len({m.path for m in media})!=len(media):raise ValueError("Duplicate input")
        plans=[choose(root,m,a.backend,a.precision,a.format,a.window,a.experimental) for m in media]
        if a.fast_path:
            from fast_path import CACHE_BYTES
            plans = [dataclasses.replace(p, estimate_gib=p.estimate_gib + CACHE_BYTES/GIB)
                     if p.backend != "mlx" and p.media.kind != "video" else p for p in plans]
        out=a.output_dir.expanduser().resolve()
        for m in media:
            if m.path.is_dir() and (out==m.path or out.is_relative_to(m.path)):
                raise ValueError("Destination cannot be inside an input sequence")
        total,available=memory_budget(root)
        admissions=[(p,admission_error(p,total,available)) for p in plans]
        eligible=[p for p,error in admissions if error is None]
        deferred=[(p,error) for p,error in admissions if error is not None]
        # A nonfitting clip cannot block independently admissible work; no reserve is relaxed.
        error=deferred[0][1] if not eligible else None
        workers=concurrency(eligible,total,available,a.jobs) if eligible else 0
        threads=max(1,min(8,(os.cpu_count() or 2)//max(1,workers)))
        emit(event="plan",workers=workers,threads_per_worker=threads,available_gib=available,
             admission_error=error,fast_path=a.fast_path,deferred_count=len(deferred),
             plans=[{"input":str(p.media.path),"backend":p.backend,"precision":p.precision,
                     "size":[p.media.width,p.media.height],"frames":p.media.frames,"window":p.window,
                     "estimated_gib":p.estimate_gib,"admission_error":reason} for p,reason in admissions])
        if a.dry_run:return 0
        for p,reason in deferred:
            emit(event="deferred",input=str(p.media.path),error=reason)
        if error:raise RuntimeError(error)
        if CANCELLED.is_set():raise RuntimeError("Cancelled")
        out.mkdir(parents=True,exist_ok=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            ok=list(pool.map(lambda p:worker(root,p,out,a,threads),eligible))
        emit(event="summary",verified=sum(ok),deferred=len(deferred),failed=len(ok)-sum(ok),cancelled=CANCELLED.is_set())
        return 0 if all(ok) and not deferred and not CANCELLED.is_set() else 1
    except Exception as exc:
        emit(event="error",error=str(exc));return 1

if __name__=="__main__":raise SystemExit(main())
