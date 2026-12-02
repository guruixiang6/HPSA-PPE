"""Generate a reproducible 2x2 uniform-slicing baseline and measure offline costs."""
import math
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from ultralytics import YOLO

import hpsa_ppe._detections as pgr
from hpsa_ppe.data import paths
from hpsa_ppe.evaluate import validation
from hpsa_ppe._sar_features import overlap
from hpsa_ppe import pgr as flip
from hpsa_ppe._candidate_metrics import measure
from hpsa_ppe.residual_sar import high_set, match_anchors
from hpsa_ppe import _cppe_refresh as refresh
from hpsa_ppe.pg_st import merge_one
from hpsa_ppe._cppe_state import ROOT, V7, V6, formal, read, sha, store

ABL=Path("outputs/pgr_only")
BACK=pgr.predict_boxes
FLIP_BACK=flip.PREDICT
CACHE=ROOT/"cache"


def grid(width,height):
    w,h=math.ceil(width/1.8),math.ceil(height/1.8)
    return [(x,y,x+w,y+h) for y in (0,height-h) for x in (0,width-w)]


def fuse(anchors,local):
    result=[dict(row,q=1.) for row in anchors]
    for row in sorted(local,key=lambda x:-x["score"]):
        if row["score"]>=.5 and not overlap(row,result):
            result.append(dict(row,q=1.))
    assert result[:len(anchors)]==[dict(row,q=1.) for row in anchors]
    return {"positive":result,"uncertain":[]}


def sahi(split,teacher,cfg):
    files=paths(split)
    fixed=read(f"outputs/cppe_initial/cache/{split}_baseline.json")
    out={}
    tile_count=full_exact=0
    torch.cuda.synchronize()
    start=time.perf_counter()
    for at in range(0,len(files),8):
        group=files[at:at+8]
        images=[pgr.read_image(x) for x in group]
        full=BACK(teacher,images,cfg,640,.10,pgr.SOURCE_IDS)
        crops,positions=[],[]
        for idx,im in enumerate(images):
            h,w=im.shape[:2]
            for x,y,r,b in grid(w,h):
                crops.append(im[y:b,x:r].copy())
                positions.append((idx,x,y))
        tile_count+=len(crops)
        rows=[[] for _ in group]
        for start_idx in range(0,len(crops),24):
            found=BACK(teacher,crops[start_idx:start_idx+24],cfg,320,.50,pgr.SOURCE_IDS,batch=24)
            for (idx,x,y),rs in zip(positions[start_idx:start_idx+24],found,strict=True):
                for item in rs:
                    a,b,c,d=item["box"]
                    rows[idx].append(dict(item,cls=pgr.COMMON[item["raw_cls"]],box=[a+x,b+y,c+x,d+y]))
        for key,whole,local in zip(group,full,rows,strict=True):
            anchors=[dict(x,cls=pgr.COMMON[x["raw_cls"]]) for x in whole if x["score"]>=.5]
            locked=fixed[key.as_posix()]["positive"]
            full_exact+=anchors==locked
            out[key.as_posix()]=fuse(locked,local)
    torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    assert tile_count==4*len(files)
    return out,{"images":len(files),"tiles":tile_count,"seconds":seconds,"pose_seconds":0.0,
                "full_replay_exact_images":full_exact}
