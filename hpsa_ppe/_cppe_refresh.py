"""One mid-run teacher refresh. Training inputs are target images and frozen caches."""
import argparse
from pathlib import Path
import time
from unittest.mock import patch

import torch
from ultralytics import YOLO

import hpsa_ppe._detections as pgr
from hpsa_ppe.data import paths
from hpsa_ppe.evaluate import validation
from hpsa_ppe._sar_features import residual
from hpsa_ppe._fusion import trace_merge
from hpsa_ppe import pgr as flip
from hpsa_ppe._candidate_metrics import measure
from hpsa_ppe import residual_sar as v6
from hpsa_ppe._cppe import cfg_for
from hpsa_ppe.pg_st import merge_one
from hpsa_ppe._cppe_state import V6, read


def proposals(teacher,split,mode,cfg,limit=None):
    files=paths(split)
    poses=read(f"outputs/cppe_initial/cache/{split}_pose.json") if mode!="strong_ema_mt" else None
    if poses is not None and set(poses)!={x.as_posix() for x in files}:
        raise ValueError("Frozen pose cache does not cover the split")
    if limit is not None:
        files=files[:limit]
    items={}
    for start in range(0,len(files),8):
        keys=files[start:start+8]
        images=[pgr.read_image(p) for p in keys]
        full=pgr.predict_boxes(teacher,images,cfg,640,.5 if poses is None else .1,
                               pgr.SOURCE_IDS if poses is None else (*pgr.SOURCE_IDS,*pgr.SUPPORT))
        if poses is None:
            for key,rows in zip(keys,full,strict=True):
                items[key.as_posix()]=[dict(r,cls=pgr.COMMON[r["raw_cls"]],q=1.) for r in rows if r["score"]>=.5]
            continue
        people=[poses[p.as_posix()] for p in keys]
        with patch.object(pgr,"merge",flip.capture):
            originals=pgr.candidates_for_batch(teacher,images,full,people,cfg)
            with patch.object(pgr,"predict_boxes",flip.flip_predictions):
                mirrored=pgr.candidates_for_batch(teacher,images,full,people,cfg)
        for key,global_rows,old,new in zip(keys,full,originals,mirrored,strict=True):
            det,regions,selected,w,h=old
            assert old[2:]==new[2:]
            reflected=[dict(p,view=p["view"]+"_flip") for p in new[0] if p["view"]!="global"]
            three=trace_merge(*old)
            five=flip.merge(det+reflected,regions,selected,w,h)
            anchors=[dict(row,cls=pgr.COMMON[row["raw_cls"]]) for row in global_rows
                     if row["raw_cls"] in pgr.COMMON and row["score"]>=.5]
            high=v6.high_set(anchors,three)
            low=residual([p for p in five if .1<=p["score"]<.5],high)
            items[key.as_posix()]={"shape":[h,w],"high":high,"low":low}
    if poses is None:
        return items
    weights=torch.load(V6/"sar_v6.pt",map_location="cpu",weights_only=True)
    sar=pgr.SAR(len(v6.SCHEMA[5][0]))
    sar.load_state_dict(weights["model"])
    sar.eval()
    scores,_=v6.score(items,5,sar,weights["center"],weights["scale"])
    _,out=v6.outputs(items,scores,.60,.60)
    return {key:[dict(row,q=1.) for row in doc["positive"]] for key,doc in out.items()}
