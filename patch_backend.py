"""Patch only the pinned, locally fetched MPS fork; never touch unrelated files."""
from pathlib import Path
import argparse
import subprocess

PIN = "2ff9d29f907ae5da39f66b40eb20924e63f857db"
def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError("Pinned source did not match expected patch: " + old[:90])
    return text.replace(old, new, 1)

def apply(root: Path):
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if actual != PIN:
        raise RuntimeError(f"expected {PIN}, got {actual}; refusing to patch")
    runtime = root / "corridorkey/runtime.py"
    infer = root / "infer.py"
    r = runtime.read_text()
    i = infer.read_text()
    if "# CKMAC-PATCH-v2" in r and "# CKMAC-PATCH-v2" in i:
        return
    if "# CKMAC-PATCH-v1" in r and "# CKMAC-PATCH-v1" in i:
        upgrade(runtime, infer, r, i)
        return
    if "# CKMAC-PATCH-v1" in r or "# CKMAC-PATCH-v1" in i:
        raise RuntimeError("partial patch; restore pinned clone explicitly")
    changes = [
        ('    despill_strength: float = 0.5\n', '    despill_strength: float = 0.5\n    screen: str = "green"\n'),
        ('    """Select a GPU backend. CPU execution and MPS CPU fallback are forbidden."""', '    """Select explicitly requested backend; no silent accelerator fallback."""'),
        ('    if requested not in ("auto", "cuda", "mps"):', '    if requested not in ("auto", "cuda", "mps", "cpu"):'),
        ('    if requested in ("auto", "cuda") and torch.cuda.is_available():', '    if requested == "cpu":\n        return torch.device("cpu")\n    if requested in ("auto", "cuda") and torch.cuda.is_available():'),
        ('def _despill_average_srgb_torch(fg: torch.Tensor, strength: float = 0.5) -> torch.Tensor:\n    if strength <= 0.0:', 'def _despill_average_srgb_torch(fg: torch.Tensor, strength: float = 0.5, screen: str = "green") -> torch.Tensor:\n    if screen == "blue":\n        return _despill_average_srgb_torch(fg[:, [0, 2, 1]], strength, "green")[:, [0, 2, 1]]\n    if screen != "green":\n        raise ValueError(f"unsupported screen: {screen}")\n    if strength <= 0.0:'),
        ('    meta["despill_strength"] = cfg.despill_strength', '    meta["despill_strength"] = cfg.despill_strength\n    meta["screen"] = cfg.screen'),
    ]
    for old,new in changes:
        r = replace_once(r, old, new)
    if r.count('strength=despill_strength)') != 5:
        raise RuntimeError("Unexpected despill call count")
    r = r.replace('strength=despill_strength)', 'strength=despill_strength, screen=meta.get("screen", "green"))')
    # Explicit CPU mode requires conservative staged settings; auto memory estimation is GPU-specific.
    i = replace_once(i, 'choices=("auto", "cuda", "mps")', 'choices=("auto", "cuda", "mps", "cpu")')
    i = replace_once(i, '    ap.add_argument("--despill_strength", type=float, default=0.5,', '    ap.add_argument("--screen", choices=("green", "blue"), default="green")\n    ap.add_argument("--despill_strength", type=float, default=0.5,')
    i = replace_once(i, '    print(f"Using accelerator: {device}")', '    print(f"Using accelerator: {device}")\n    if device.type == "cpu" and (args.hann_chunk is None or not args.low_vram):\n        ap.error("CPU requires explicit --hann_chunk and --low_vram; no GPU memory estimator.")')
    i = replace_once(i, '        despill_strength=args.despill_strength,', '        despill_strength=args.despill_strength,\n        screen=args.screen,')
    compile(r, str(runtime), "exec"); compile(i, str(infer), "exec")
    upgrade(runtime, infer, r, i)

def upgrade(runtime, infer, r, i):
    # MPS async host-to-device copies can read released temporary buffers;
    # preserve CUDA nonblocking behavior but require blocking copies on MPS/CPU.
    if r.count("non_blocking=True") != 11:
        raise RuntimeError("Unexpected host-transfer call count")
    r = r.replace("non_blocking=True", 'non_blocking=(device.type == "cuda")')
    # Validate actual model output before quantization can hide NaNs as black.
    anchor = '    alpha_model = logits[:, 0:1].float()'
    if r.count(anchor) != 2:
        raise RuntimeError("Unexpected render path count")
    r = r.replace(anchor, '    if not torch.isfinite(logits).all().item():\n        raise RuntimeError("non-finite model prediction; refusing to export corrupt alpha")\n' + anchor)
    compile(r, str(runtime), "exec"); compile(i, str(infer), "exec")
    runtime.write_text(r.replace("# CKMAC-PATCH-v1", "") + "\n# CKMAC-PATCH-v2\n")
    infer.write_text(i.replace("# CKMAC-PATCH-v1", "") + "\n# CKMAC-PATCH-v2\n")

if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);apply(p.parse_args().root)
