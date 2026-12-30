"""Deterministic synthetic plates and matching ground truth alpha, no personal footage."""
from pathlib import Path
import numpy as np
import cv2

root = Path(__file__).resolve().parent
W, H = 1280, 720
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
def srgb(x):
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 0) ** (1/2.4) - .055)
for screen, bg in [('green', [0.025, .62, .035]), ('blue', [.025, .055, .70])]:
    path = root / screen
    (path / 'input').mkdir(parents=True, exist_ok=True)
    (path / 'alpha').mkdir(exist_ok=True)
    for i in range(8):
        cx = 590 + i*11; cy = 347 + 7*np.sin(i*.65)
        d = np.sqrt(((XX-cx)/182)**2 + ((YY-cy)/230)**2)
        body = np.clip((1.007-d)*140, 0, 1)
        # Draw soft, moving wisps and semi-transparent fabric around the solid body.
        hair = np.zeros((H,W), np.float32)
        for k in range(25):
            angle = -np.pi * (.15 + .7*k/24)
            points = np.array([[cx+180*np.cos(angle), cy+220*np.sin(angle)], [cx+220*np.cos(angle)+12*np.sin(i*.8+k),cy+255*np.sin(angle)], [cx+260*np.cos(angle)+18*np.sin(.7*i+k), cy+285*np.sin(angle)]], np.int32)
            cv2.polylines(hair,[points],False,float(.45+.5*(k%3)/2),1+int(k%4==0),cv2.LINE_AA)
        hair = cv2.GaussianBlur(hair,(5,5),.8)
        veil = .30*np.clip(1-np.sqrt(((XX-cx-215)/100)**2+((YY-cy+8)/155)**2),0,1)
        alpha = np.maximum.reduce([body,hair,veil]).astype(np.float32)
        fg = np.empty((H,W,3), np.float32)
        fg[:,:,0] = .53 + .13*np.sin(YY*.025)
        fg[:,:,1] = .13 + .05*np.cos(XX*.04)
        fg[:,:,2] = .055 + .08*np.sin((XX+YY)*.01)**2
        b = np.asarray(bg,np.float32)[None,None,:] * (.88+.12*XX[:,:,None]/W)
        rgb = srgb(alpha[:,:,None]*fg + (1-alpha[:,:,None])*b)
        cv2.imwrite(str(path/'input'/f'{i:06d}.png'), np.round(np.clip(rgb,0,1)*255).astype(np.uint8)[:,:,::-1])
        cv2.imwrite(str(path/'alpha'/f'{i:06d}.png'), np.round(alpha*65535).astype(np.uint16))
print('generated', W,H,'two 8-frame clips and exact alpha')
