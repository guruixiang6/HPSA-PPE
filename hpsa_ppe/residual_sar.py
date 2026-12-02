"""Source-only three-/five-view calibration, truncation-aware fusion, and the frozen additive residual gate."""
from collections import Counter
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch

import hpsa_ppe._detections as pgr
from hpsa_ppe.data import CLASSES, config
from hpsa_ppe.evaluate import small_truth, validation
from hpsa_ppe import _sar_features as sar
from hpsa_ppe._fusion import edge_flags
from hpsa_ppe import pgr as flip
from hpsa_ppe import _pgr_views as v5
from hpsa_ppe._candidate_metrics import measure
from hpsa_ppe._records import read, sha, store

ROOT=Path("outputs/sar")
CACHE=ROOT/"cache"
ABL=Path("outputs/pgr_only")
SOURCE=("sar_fit_v5","sar_cal_v5")
SCHEMA={3:(v5.FEATURES,v5.BINARY),5:(flip.FEATURES,flip.BINARY)}
POLICY=ROOT/"frozen_source.json"


def inputs(split,views):
    if views==5:
        p=Path("outputs/five_views/cache")/f"{split}_input.json"
    elif split=="sar_fit_v5":
        # Existing V5 features are identical; fitting does not fuse or need crop coordinates.
        p=Path("outputs/three_views/cache")/f"{split}_input.json"
    elif split=="sar_cal_v5":
        p=Path("outputs/three_view_fusion/cache")/f"{split}_input.json"
    else:
        p=Path("outputs/three_views/cache")/f"{split}_input.json"
    doc=read(p)
    if doc["features"]!=list(SCHEMA[views][0]):
        raise ValueError(f"Wrong feature layout in {p}")
    return doc["data"]


def high_set(anchors, candidates):
    result=[dict(row,q=1.) for row in anchors]
    for row in sorted(candidates,key=lambda x:-x["score"]):
        if row["score"]<.50:
            break
        if not sar.overlap(row,result):
            result.append(dict(row,q=1.))
    return result


def match_anchors(rows):
    return [{k:r[k] for k in ("cls","box","score","q")} for r in rows]


def dataset(split,view, target=False):
    canonical, raw=inputs(split,3),inputs(split,view)
    assert set(canonical)==set(raw)
    if not target:
        assert set(canonical)=={p.as_posix() for p in v5.files_for(split)}
    items={}
    baseline=read(f"outputs/cppe_initial/cache/{split}_baseline.json") if target else None
    expected=read(ABL/f"{split}.json") if target else None
    config_source=sar.source_data(canonical,.5) if not target else None
    for key,item in canonical.items():
        assert raw[key]["shape"]==item["shape"]
        anchors=baseline[key]["positive"] if target else config_source[key]["anchors"]
        high=high_set(anchors,item["pgr"])
        if target and match_anchors(high)!=match_anchors(expected[key]["positive"]):
            raise ValueError(f"P_high is not exactly ab1: {key}")
        low=sar.residual([r for r in raw[key]["pgr"] if .10<=r["score"]<.50],high)
        items[key]={"shape":item["shape"],"anchors":anchors,"high":high,"low":low}
        if not target:
            items[key]["truth"]=config_source[key]["truth"]
    return items


def fuse(row,shape):
    views=row.get("view_boxes",{})
    leader=row.get("view")
    if leader in (None,"global") or leader not in views:
        return row
    edges={k:edge_flags(v,shape,.03) for k,v in views.items()}
    if not edges[leader] or not any(k in views and not edges[k] for k in ("global","expanded","expanded_flip")):
        return row
    weights=[r["score"]*(.15 if edges[k] else 1.) for k,r in views.items()]
    box=np.average([r["box"] for r in views.values()],axis=0,weights=weights).tolist()
    return dict(row,box=box,original_box=row["box"],truncation_fusion=True)


def feature_scope(view):
    names,binary=SCHEMA[view]
    return patch.multiple(sar, FEATURES=names, BINARY=binary,
                          CONTINUOUS=tuple(i for i in range(len(names)) if i not in binary),
                          NEAREST=names.index("has_nearest"))


def fit(items,view):
    torch.manual_seed(42)
    rows,quality=[],[]
    for x in items.values():
        low=x["low"]
        _, hits=sar.assignment(x["high"],low,x["truth"])
        rows.extend(low)
        quality.extend(hits[i][1] if i in hits else 0. for i in range(len(low)))
    with feature_scope(view):
        x=sar.matrix(rows)
        center,scale=sar.fit_transform(x)
        x=sar.normalize(x,center,scale)
    y=torch.tensor(quality,dtype=torch.float32)
    model=pgr.SAR(len(SCHEMA[view][0]))
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0005)
    loss=torch.nn.BCEWithLogitsLoss()
    for _ in range(60):
        for batch in torch.randperm(len(x)).split(128):
            opt.zero_grad(set_to_none=True)
            objective=loss(model(x[batch]),y[batch])
            objective.backward()
            opt.step()
    assert torch.isfinite(objective)
    model.eval()
    return model,center,scale,len(rows),sum(q>0 for q in quality)


def score(items,view,model,center,scale):
    with feature_scope(view):
        return sar.score(model,center,scale,{k:{"pgr":x["low"]} for k,x in items.items()})


def choose_rows(scored,start,stop,avoid):
    out=[]
    for r in sorted(scored,key=lambda x:-x["q"]):
        if start<=r["q"]<stop and not sar.overlap(r,avoid) and not sar.overlap(r,out):
            out.append(dict(r,score=r["q"]))
    return out


def outputs(items,scored,hi,lo,use_wbf=True):
    high,full={},{}
    for k,x in items.items():
        prior=x["high"]
        stable=[fuse(r,x["shape"]) for r in prior] if use_wbf else prior
        add=choose_rows(scored[k],hi,1.00001,prior)
        if use_wbf:
            add=[fuse(r,x["shape"]) for r in add]
        # Fused residuals still cannot overlap the immutable high set, in either geometry.
        clean=[]
        for r in add:
            if not sar.overlap(r,stable) and not sar.overlap(r,prior) and not sar.overlap(r,clean):
                clean.append(r)
        positive=stable+clean
        gray=choose_rows(scored[k],lo,hi,positive+prior)
        high[k]={"positive":stable,"uncertain":[]}
        full[k]={"positive":positive,"uncertain":gray}
        for old,new in zip(prior,positive[:len(prior)],strict=True):
            assert new["q"]==old["q"]==1. and new["cls"]==old["cls"] and new["score"]==old["score"]
            assert new.get("original_box",new["box"])==old["box"]
    return high,full


def plain(items,field):
    return {k:{"positive":v[field],"uncertain":[]} for k,v in items.items()}


def evaluated(val,items,pred):
    return measure(val,{k:x["anchors"] for k,x in items.items()},pred)


def gray_stats(val,positive_hits,full):
    totals=Counter()
    for key,pred in full.items():
        truth=val[key]["truth"]
        remain=[(i,x) for i,x in enumerate(truth) if i not in positive_hits[key]]
        mapping=pgr.match(pred["uncertain"],[x for _,x in remain])
        small=small_truth(val[key],at_input_scale=True)
        totals.update(boxes=len(pred["uncertain"]),remaining=len(remain),covered=len(mapping),
                      small=sum(remain[j][0] in small for j,_ in mapping.values()))
    totals["precision"]=totals["covered"]/max(totals["boxes"],1)
    totals["f1"]=2*totals["covered"]/max(totals["boxes"]+totals["remaining"],1)
    return dict(totals)


def auc(items,scored):
    rows=[]
    for key,x in items.items():
        _,hit=sar.assignment(x["high"],x["low"],x["truth"])
        rows.extend((r["q"],i in hit) for i,r in enumerate(scored[key]))
    pos=sum(y for _,y in rows)
    neg=len(rows)-pos
    if not pos or not neg:
        return None,None
    groups={}
    for q,y in rows:
        p,n=groups.get(q,(0,0))
        groups[q]=(p+int(y),n+int(not y))
    tp=fp=0
    prev=(0.,0.,1.)
    roc=pr=0.
    for q in sorted(groups,reverse=True):
        a,b=groups[q];tp+=a;fp+=b
        f,t,p=fp/neg,tp/pos,tp/(tp+fp)
        roc+=(f-prev[0])*(t+prev[1])/2
        pr+=(t-prev[1])*(p+prev[2])/2
        prev=f,t,p
    return roc,pr


def source_stage():
    if POLICY.exists():
        raise FileExistsError(POLICY)
    ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    models={}
    results={}
    for view in (3,5):
        fit_set,cal=(dataset(s,view) for s in SOURCE)
        assert len(fit_set)==280 and len(cal)==120 and not set(fit_set)&set(cal)
        model,center,scale,n,positives=fit(fit_set,view)
        models[view]=(model,center,scale)
        scored,numeric=score(cal,view,model,center,scale)
        val={k:{"truth":x["truth"],"shape":x["shape"]} for k,x in cal.items()}
        high=plain(cal,"high")
        base,base_hit,_=evaluated(val,cal,high)
        wbf,_=outputs(cal,scored,1.01,1.01)
        only,wbf_hit,_=evaluated(val,cal,wbf)
        grid=[]
        for i in range(26,101):
            hi=i/100
            _,doc=outputs(cal,scored,hi,hi)
            m,hit,_=evaluated(val,cal,doc)
            additional=sum(len(set(hit[k])-set(wbf_hit[k])) for k in hit)
            added=m["predicted"]-only["predicted"]
            precision=additional/max(added,1)
            admissible=(m["precision"]>=base["precision"]-.015 or (added>0 and precision>=.80))
            grid.append({"high":hi,"metrics":m,"added":added,"increment_precision":precision,"eligible":admissible})
        eligible=[x for x in grid if x["eligible"]]
        if not eligible:
            raise ValueError(f"No source-calibrated working point for {view} views")
        selected=max(eligible,key=lambda x:(x["metrics"]["f1"],x["metrics"]["precision"],x["high"]))
        hi=selected["high"]
        gray_choices=[]
        for lo in (.25,.30):
            if lo<hi:
                _,doc=outputs(cal,scored,hi,lo)
                _,hit,_=evaluated(val,cal,doc)
                gray_choices.append({"low":lo,**gray_stats(val,hit,doc)})
        gray=max(gray_choices,key=lambda x:(x["f1"],x["precision"],x["low"]))
        _,raw_doc=outputs(cal,scored,hi,gray["low"],False)
        before,_,_=evaluated(val,cal,raw_doc)
        _,fused_doc=outputs(cal,scored,hi,gray["low"])
        after,_,_=evaluated(val,cal,fused_doc)
        # High-IoU check covers all positive increments over frozen global anchors.
        same_precision=after["precision"]>=before["precision"]
        rate=after["added_rate_iou75"]>=before["added_rate_iou75"]
        med=after["added_median_iou"]>=before["added_median_iou"]
        benefit=after["added_rate_iou75"]>before["added_rate_iou75"] or after["added_median_iou"]>before["added_median_iou"]
        roc,pr=auc(cal,scored)
        results[str(view)]={"fit_candidates":n,"fit_quality_hits":positives,
                            "cal_candidates":sum(len(v["low"]) for v in cal.values()),
                            "roc_auc":roc,"pr_auc":pr,"base":base,"wbf_only":only,"selected":selected,
                            "gray_candidates":gray_choices,"gray":gray,"numeric":numeric,"wbf_before":before,
                            "wbf_after":after,"wbf_passed":same_precision and rate and med and benefit,"grid":grid}
    # Select only on source. Highest constrained F1, AP/ROC and 3-view tie break.
    view=max((3,5),key=lambda v:(results[str(v)]["selected"]["metrics"]["f1"],
                                 results[str(v)]["pr_auc"] or -1,results[str(v)]["roc_auc"] or -1,-v))
    model,center,scale=models[view]
    winner=results[str(view)]
    weight=ROOT/"sar_v6.pt"
    torch.save({"model":model.state_dict(),"center":center,"scale":scale},weight)
    store(ROOT/"source_calibration.json",results)
    store(POLICY,{"views":view,"high":winner["selected"]["high"],"low":winner["gray"]["low"],
                  "source_wbf_passed":winner["wbf_passed"],"sar_sha256":sha(weight),
                  "source_calibration_sha256":sha(ROOT/"source_calibration.json"),"source_code_sha256":sha(__file__),
                  "wbf_edge":.03,"wbf_weight":.15})
    print("SOURCE FROZEN",read(POLICY),flush=True)
