#!/usr/bin/env python3
"""Compare decoded alpha against supplied known 16-bit alpha PNGs, streaming MOV."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
import cv2

def pred_frames(source,width,height):
    if source.is_dir():
        for p in sorted(source.glob("*.png")):
            img=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
            if img is None or img.ndim!=3 or img.shape[2]!=4:raise ValueError(f"Missing true alpha in {p}")
            if img.shape[:2]!=(height,width):raise ValueError(f"Wrong size {p}")
            if img.dtype!=np.uint16:raise ValueError(f"Not 16-bit {p}")
            yield img[:,:,3].astype(np.float64)/65535
        return
    n=width*height*2
    p=subprocess.Popen(["ffmpeg","-v","error","-i",str(source),"-vf","alphaextract,format=gray16le","-f","rawvideo","-"],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        while True:
            data=p.stdout.read(n)
            if not data:break
            if len(data)!=n:raise ValueError("Partial decoded frame")
            yield np.frombuffer(data,dtype="<u2").reshape(height,width).astype(np.float64)/65535
        if p.wait()!=0:raise RuntimeError(p.stderr.read().decode(errors="replace"))
    finally:
        if p.poll() is None:p.kill();p.wait()

def compare(source,truth):
    files=sorted(truth.glob("*.png"))
    if not files:raise ValueError("No reference alpha PNGs")
    sample=cv2.imread(str(files[0]),cv2.IMREAD_UNCHANGED)
    h,w=sample.shape;acc=0.;px=0;inter=0;union=0;soft=0.;soft_count=0;residual=0.;residual_count=0;prev=None;per=[]
    count=0
    for pred in pred_frames(source,w,h):
        if count>=len(files):raise ValueError("More predicted than reference frames")
        y=cv2.imread(str(files[count]),cv2.IMREAD_UNCHANGED)
        if y.shape!=(h,w) or y.dtype!=np.uint16:raise ValueError("Invalid reference alpha")
        ref=y.astype(np.float64)/65535;err=pred-ref;ae=np.abs(err)
        acc+=ae.sum();px+=ae.size;inter+=((pred>.5)&(ref>.5)).sum();union+=((pred>.5)|(ref>.5)).sum()
        mask=(ref>.01)&(ref<.99);soft+=ae[mask].sum();soft_count+=mask.sum()
        if prev is not None:residual+=np.abs(err-prev).sum();residual_count+=err.size
        prev=err
        per.append({"frame":count,"mae":float(ae.mean()),"alpha_mean":float(pred.mean())});count+=1
    if count!=len(files):raise ValueError(f"Expected {len(files)} frames, got {count}")
    return {"frames":count,"width":w,"height":h,"mean_alpha_error":acc/px,"binary_iou":float(inter/union) if union else None,
            "soft_edge_mae":float(soft/soft_count) if soft_count else None,"temporal_residual_mae":float(residual/residual_count) if residual_count else None,
            "per_frame":per}
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("prediction",type=Path);a.add_argument("truth",type=Path);a.add_argument("--json",type=Path);p=a.parse_args()
    r=compare(p.prediction,p.truth);text=json.dumps(r,indent=2);print(text)
    if p.json:p.json.write_text(text+"\n")
