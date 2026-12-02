"""Deterministic, original-resolution Zoom; EMA; immutable Gen1 addition."""
from copy import deepcopy
from math import ceil, exp, floor
from random import Random
import hashlib

import numpy as np
import torch

from hpsa_ppe._detections import read_image
from hpsa_ppe._yolo import TrainingImages, transform
from hpsa_ppe._sar_features import overlap


def clip_rows(rows,window):
    x,y,r,b=window
    out=[]
    for row in rows:
        a,c,d,e=row["box"]
        l,t,rr,bb=max(a,x),max(c,y),min(d,r),min(e,b)
        before=(d-a)*(e-c)
        w,h=rr-l,bb-t
        if before>0 and w>=4 and h>=4 and w*h>=.40*before:
            out.append([row["cls"],l-x,t-y,rr-x,bb-y,1.])
    return out


def zoom_window(rows,width,height,rng):
    scale=640/max(width,height)
    small=[row for row in rows if (row["box"][2]-row["box"][0])*(row["box"][3]-row["box"][1])*scale**2<64**2]
    a,b,c,d=rng.choice(small or rows)["box"]
    long=max(c-a,d-b)
    # Use a square if possible, otherwise allow up to a 1.25:1 context window.
    lower=ceil(max(.45*max(width,height),2.5*long))
    upper=floor(min(.75*max(width,height),max(width,height),1.25*min(width,height)))
    if upper<lower or min(c-a,d-b)<4:
        return None
    side=rng.randint(lower,upper)
    w,h=min(side,width),min(side,height)
    minx,maxx=max(0,ceil(c-w)),min(width-w,floor(a))
    miny,maxy=max(0,ceil(d-h)),min(height-h,floor(b))
    if minx>maxx or miny>maxy:
        return None
    x,y=rng.randint(minx,maxx),rng.randint(miny,maxy)
    return x,y,x+w,y+h


def private_rng(seed,step,slot,index):
    data=f"{seed}/{step}/{slot}/{index}".encode()
    return Random(int.from_bytes(hashlib.sha256(data).digest()[:8],"big"))


class Target(TrainingImages):
    def __init__(self,size,pseudo,seed,enabled):
        super().__init__("target_train",size)
        self.pseudo,self.seed,self.enabled=pseudo,seed,enabled
        if len(self.files)!=700 or set(pseudo)!={p.as_posix() for p in self.files}:
            raise ValueError("Unexpected target train keys")

    def __getitem__(self,key):
        index,flip,step,slot=key
        path=self.files[index]
        image=read_image(path)
        rows=self.pseudo[path.as_posix()]["positive"]
        if self.enabled and rows:
            rng=private_rng(self.seed,step,slot,index)
            if rng.random()<.5:
                h,w=image.shape[:2]
                window=zoom_window(rows,w,h,rng)
                if window is not None:
                    x,y,r,b=window
                    clipped=clip_rows(rows,window)
                    if clipped:
                        pixels,labels=transform(image[y:b,x:r],clipped,self.size,flip)
                        return pixels,labels,torch.empty((0,6))
        pixels,labels=transform(image,[[p["cls"],*p["box"],1.] for p in rows],self.size,flip)
        return pixels,labels,torch.empty((0,6))


def augment_keys(seq):
    return [[(index,flip,step,slot) for slot,(index,flip) in enumerate(batch)]
            for step,batch in enumerate(seq,1)]


class Ema:
    def __init__(self,model):
        self.model=deepcopy(model).eval().requires_grad_(False)
        self.pairs=list(zip(self.model.parameters(),model.parameters(),strict=True))
        self.buffers=list(zip(self.model.buffers(),model.buffers(),strict=True))

    @torch.no_grad()
    def update(self,step):
        d=.995*(1-exp(-step/400))
        for shadow,live in self.pairs:
            shadow.mul_(d).add_(live.detach(),alpha=1-d)
        for shadow,live in self.buffers:
            shadow.copy_(live)


def merge_one(original,proposals):
    # Neutral semantic wrapper (baseline q is implicit 1.0). Original rows stay byte-equivalent after JSON.
    result=list(original)
    for r in sorted(proposals,key=lambda x:-x["score"]):
        if not overlap(r,result):
            result.append(dict(r,q=1.))
    assert result[:len(original)]==original and len(result)>=len(original)
    return result


def tests(device):
    rows=[{"cls":1,"box":[20.,25.,50.,65.]},{"cls":0,"box":[90.,20.,150.,40.]}]
    window=(10,10,110,110)
    assert clip_rows(rows,window)==[[1,10.,15.,40.,55.,1.]]
    img=np.zeros((120,160,3),dtype=np.uint8)
    _,mapped=transform(img[10:110,10:110],clip_rows(rows,window),640,True)
    torch.testing.assert_close(mapped,torch.tensor([[1.,384.,96.,576.,352.,1.]]))
    assert torch.isfinite(mapped).all() and mapped[:,1:5].min()>=0 and mapped[:,1:5].max()<=640
    a=zoom_window([rows[0]],160,120,private_rng(42,10,1,2))
    assert a==zoom_window([rows[0]],160,120,private_rng(42,10,1,2))
    assert a is not None and 0<=a[0]<=20<=50<=a[2]<=160 and 0<=a[1]<=25<=65<=a[3]<=120
    torch_model=torch.nn.BatchNorm1d(2).to(device)
    current=Ema(torch_model)
    with torch.no_grad():
        torch_model.weight.fill_(2)
        torch_model.running_mean.fill_(3)
    current.update(400)
    d=.995*(1-exp(-1))
    torch.testing.assert_close(current.model.weight,torch.full_like(torch_model.weight,2-d))
    torch.testing.assert_close(current.model.running_mean,torch_model.running_mean)
    assert torch_model.training and not current.model.training
    original=[{"cls":0,"box":[10,10,20,20],"score":.8,"q":1.}]
    duplicate={"cls":0,"box":[11,10,21,20],"score":.9}
    extra={"cls":0,"box":[30,30,40,40],"score":.7}
    assert merge_one(original,[duplicate,extra])==original+[dict(extra,q=1.)]
    print("PASS: raw crop, visible-area filter, letterbox/flip, bounds, deterministic RNG, EMA/BN, immutable merge.",flush=True)
