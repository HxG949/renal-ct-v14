"""Inference-only PointUNet for 96 x 96 grayscale crops."""
import cv2
import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn
import torch.nn.functional as F

SIZE = 96

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),
                    nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU())
class PointUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.d0=block(1,12)
        self.d1=block(12,24)
        self.d2=block(24,48)
        self.bottom=block(48,96)
        self.u2=block(96+48,48)
        self.u1=block(48+24,24)
        self.u0=block(24+12,12)
        self.logits=nn.Conv2d(12,1,1)
    def forward(self,x):
        pool=lambda t:F.max_pool2d(t,2)
        up=lambda t,s:torch.cat((F.interpolate(t,scale_factor=2,mode="bilinear",align_corners=False),s),1)
        a=self.d0(x)
        b=self.d1(pool(a))
        c=self.d2(pool(b))
        d=self.bottom(pool(c))
        e=self.u2(up(d,c))
        f=self.u1(up(e,b))
        return self.logits(self.u0(up(f,a)))

def patch_geometry(box):
    x,y,u,v=box
    size=max(16.,max(u-x,v-y)*1.6)
    s=size/SIZE
    return np.float32([[s,0,(x+u)/2-size/2+s/2-.5],[0,s,(y+v)/2-size/2+s/2-.5]])
def crop(a,M,label=False):
    return cv2.warpAffine(a,M,(SIZE,SIZE),flags=cv2.WARP_INVERSE_MAP|(cv2.INTER_NEAREST if label else cv2.INTER_LINEAR))


@torch.inference_mode()
def foreground(model,ct,box,device):
    # Use only image pixels in the native predicted box. No patient IDs, masks or label-derived point coordinates.
    M=patch_geometry(box)
    p=crop(ct,M)
    prob=model(torch.as_tensor(p,device=device,dtype=torch.float32)[None,None]/255).sigmoid()[0,0].cpu().numpy()
    yy,xx=np.mgrid[:SIZE,:SIZE]
    X=M[0,0]*xx+M[0,2]
    Y=M[1,1]*yy+M[1,2]
    x,y,u,v=box
    valid=(X>=x)&(X<u)&(Y>=y)&(Y<v)
    candidate=(prob>=.5)&valid
    if candidate.sum()<max(9,.03*valid.sum()):
        return None
    distance=ndi.distance_transform_edt(candidate)
    py,px=np.unravel_index(np.argmax(distance*prob),candidate.shape)
    return [float(X[py,px]),float(Y[py,px])]
