"""Matched clean/relit evaluation and paired whole-group uncertainty."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import hashlib

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .core import write
from .data import load_item, relight
from .model import predict


def div(a,b):
    return float(a/b) if b else None


def scores(row):
    tp,fp,fn,tn=map(int,row)
    recall,specificity=div(tp,tp+fn),div(tn,tn+fp)
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,accuracy=div(tp+tn,tp+fp+fn+tn),recall=recall,specificity=specificity,
                balanced_accuracy=(recall+specificity)/2 if recall is not None and specificity is not None else None,
                precision=div(tp,tp+fp),dice=div(2*tp,2*tp+fp+fn),f1=div(2*tp,2*tp+fp+fn),
                iou=div(tp,tp+fp+fn),fpr=div(fp,fp+tn),fnr=div(fn,tp+fn))


def confusion(y,p):
    packed=np.bincount((y.astype(np.uint8)*2+p).ravel(),minlength=4)
    return packed[[3,1,2,0]]


def component_counts(y,p,residual):
    n, ids, stats,_=cv2.connectedComponentsWithStats(y.astype(np.uint8),connectivity=8)
    w,h,area=stats[1:,2:].T
    overlap=np.bincount(ids[p],minlength=n)[1:]
    hit=overlap>=.25*area
    low=np.bincount(ids.ravel(),weights=residual.ravel(),minlength=n)[1:]/area
    thin=(np.minimum(w,h)<=3)&(np.maximum(w,h)>=3*np.minimum(w,h))
    size_groups=[area<=64,(area>64)&(area<=256),area>256,(area<=64)&(low<.04),thin]
    groups=[i for s in size_groups for i in ((s&hit).sum(),s.sum())]
    npred, pred_ids=cv2.connectedComponents(p.astype(np.uint8),connectivity=8)
    return np.asarray(groups+[int((np.bincount(pred_ids[y],minlength=npred)[1:]==0).sum())])


def boundaries(y,p):
    k=np.ones((3,3),np.uint8)
    a=y.astype(np.uint8)
    b=p.astype(np.uint8)
    a=a-cv2.erode(a,k)
    b=b-cv2.erode(b,k)
    d=np.ones((5,5),np.uint8)
    return np.asarray([(a&cv2.dilate(b,d)).sum(),a.sum(),(b&cv2.dilate(a,d)).sum(),b.sum()],dtype=np.int64)


def conditions(image,id_,name):
    key="glare" if name=="glare_mild" else name
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f"{id_}:{key}:dpgs".encode()).digest()[:8],"little"))
    return relight(image,name,rng)


def calibrate(model,raw,labels,rows,device):
    hist=np.zeros((4,2,201),np.int64)
    for row in rows:
        image,mask=load_item(raw,labels,row,verify=True)
        p,_=predict(model,image,device)
        for c in range(4):
            b=np.minimum((200*p[c]).astype(int),200)
            hist[c,0]+=np.bincount(b[~mask[c].astype(bool)],minlength=201)
            hist[c,1]+=np.bincount(b[mask[c].astype(bool)],minlength=201)
    thresholds=[]
    for negative,positive in hist:
        tp=np.cumsum(positive[::-1])[::-1]
        fp=np.cumsum(negative[::-1])[::-1]
        dice=2*tp/np.maximum(positive.sum()+tp+fp,1)
        if not positive.sum():
            raise ValueError("Cannot calibrate class without validation positives")
        recall_floor=max(0.,tp[100]/positive.sum()-.03)
        acceptable=[i for i in range(10,181,5) if tp[i]/positive.sum()>=recall_floor]
        index=max(acceptable,key=lambda i:(dice[i],-abs(i-100)))
        thresholds.append(index/200)
    return thresholds


def recall_table(counts):
    names=("small","medium","large","faint_small","thin")
    result={}
    for i,name in enumerate(names):
        result.update({f"{name}_hits":int(counts[2*i]),f"{name}_total":int(counts[2*i+1]),
                       f"{name}_recall":div(*counts[2*i:2*i+2])})
    return dict(result,fp_components=int(counts[-1]))


def evaluate(model,raw,labels,rows,device,lights,calibrated,out=None):
    totals=defaultdict(lambda:np.zeros((4,4),np.int64))
    comps=defaultdict(lambda:np.zeros((4,11),np.int64))
    edges=defaultdict(lambda:np.zeros((4,4),np.int64))
    hist=defaultdict(lambda:np.zeros((4,2,102),np.int64))
    paired=[]
    latency=[]
    for index,row in enumerate(rows):
        image,mask=load_item(raw,labels,row,verify=True)
        mask=mask.astype(bool)
        context=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
        residual=np.abs(context-cv2.blur(context,(3,3)))
        for condition in lights:
            picture,_,lift=conditions(image,row["id"],condition)
            start=perf_counter()
            p,gate_map=predict(model,picture,device,with_gate=out is not None and index<3)
            if condition=="clean":
                clean=p>=.5
                if index:
                    latency.append(1000*(perf_counter()-start))
            for label in range(4):
                y=mask[label]
                bins=np.minimum((100*p[label]).astype(int),100)
                hist[condition][label,0]+=np.bincount(bins[~y],minlength=102)
                hist[condition][label,1]+=np.bincount(bins[y],minlength=102)
                for name,threshold in (("fixed",.5),("calibrated",calibrated[label])):
                    prediction=p[label]>=threshold
                    key=(condition,name)
                    totals[key][label]+=confusion(y,prediction)
                    comps[key][label]+=component_counts(y,prediction,residual)
                    edges[key][label]+=boundaries(y,prediction)
            if condition.startswith("glare"):
                roi=lift & ~mask.any(axis=0)
                predicted=p>=.5
                for label in range(4):
                    small=component_counts(mask[label],predicted[label],residual)
                    paired.append(dict(id=row["id"],group=row["group"],condition=condition,label=label+1,
                                       area=int(roi.sum()),new_fp=int((predicted[label]&~clean[label]&roi).sum()),
                                       total_fp=int((predicted[label]&roi).sum()),small_hits=int(small[0]),small_total=int(small[1])))
            if out is not None and index<3 and condition in ("clean","glare"):
                preview(out,row["id"],condition,picture,mask,p>=.5,gate_map)
        if out is not None and (index+1)%32==0:
            print(f"Evaluation {index+1}/{len(rows)} images",flush=True)
    records=[]
    for key,table in totals.items():
        condition,mode=key
        for i,row in enumerate(table):
            tp,ta,pp,pa=edges[key][i]
            prec,rec=div(pp,pa),div(tp,ta)
            bound=(div(2*prec*rec,prec+rec) or 0.) if prec is not None and rec is not None else None
            counts=hist[condition][i]
            # Weighted histogram ranking avoids materializing all pixels.
            observed=counts.sum()>0 and counts.sum(1).min()>0
            labels_rank=np.repeat([0,1],102)
            rank=np.tile(np.arange(102),2)
            ap=average_precision_score(labels_rank,rank,sample_weight=counts.ravel()) if observed else None
            auc=roc_auc_score(labels_rank,rank,sample_weight=counts.ravel()) if observed else None
            records.append(dict(condition=condition,threshold_mode=mode,label=i+1,**scores(row),
                                **recall_table(comps[key][i]),boundary_f1=bound,pixel_ap=ap,pixel_auroc=auc))
    table=pd.DataFrame(records)
    macros=table.groupby(["condition","threshold_mode"],sort=False).mean(numeric_only=True).reset_index().drop(columns="label")
    for key,t in totals.items():
        index=(macros.condition==key[0])&(macros.threshold_mode==key[1])
        for column,value in scores(t.sum(0)).items():
            macros.loc[index,"micro_"+column]=value
    details=dict(images=len(rows),groups=len({r["group"] for r in rows}),
                 parameters=sum(p.numel() for p in model.parameters()),latency_ms_median=float(np.median(latency)) if latency else None,
                 latency_ms_p90=float(np.quantile(latency,.9)) if latency else None,calibrated_thresholds=calibrated)
    if out is not None:
        table.to_csv(out/"per_class.csv",index=False)
        macros.to_csv(out/"summary.csv",index=False)
        frame=pd.DataFrame(paired)
        frame.to_csv(out/"paired.csv",index=False)
        if not frame.empty:
            totals=frame.groupby(["condition","label"],as_index=False)[["area","new_fp","total_fp"]].sum()
            totals["new_fp_per_million"]=1e6*totals.new_fp/totals.area.replace(0,np.nan)
            totals.to_csv(out/"glare_rates.csv",index=False)
        write(out/"metrics.json",details)
    return macros,table,pd.DataFrame(paired),details


def preview(out,id_,condition,image,mask,prediction,gate):
    target=mask.any(0)
    chosen=prediction.any(0)
    errors=np.zeros_like(image)
    errors[chosen&~target]=[242,63,92]
    errors[target&~chosen]=[27,170,238]
    overlay=image.copy()
    overlay[chosen]=(overlay[chosen]*.45+np.array([255,70,90])*.55).astype(np.uint8)
    path=out/"examples"
    path.mkdir(exist_ok=True)
    panels=[image,cv2.cvtColor(target.astype(np.uint8)*255,cv2.COLOR_GRAY2RGB),overlay,errors]
    if gate is not None:
        panels.append(cv2.cvtColor(cv2.applyColorMap(np.uint8((gate/.75).clip(0,1)*255),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB))
    cv2.imwrite(str(path/f"{id_}-{condition}.png"),cv2.cvtColor(np.concatenate(panels),cv2.COLOR_RGB2BGR))
    n,_,stats,_=cv2.connectedComponentsWithStats(target.astype(np.uint8),connectivity=8)
    sizes=[item for item in stats[1:n] if item[cv2.CC_STAT_AREA]<=64]
    if sizes:
        x,y,w,h,_=sizes[0]
        close=overlay[max(0,y-16):y+h+16,max(0,x-16):x+w+16]
        cv2.imwrite(str(path/f"{id_}-{condition}-micro.png"),cv2.cvtColor(
            cv2.resize(close,None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST),cv2.COLOR_RGB2BGR))


def paired_ci(before,after,seed=42,reps=2000):
    fields=["group","id","label","condition"]
    a,b=before.set_index(fields).sort_index(),after.set_index(fields).sort_index()
    if not a.index.equals(b.index) or not np.array_equal(a.area,b.area):
        raise ValueError("Unmatched illumination pairs or regions")
    if a.empty or a.area.sum()==0 or a.new_fp.sum()==0 or a.index.get_level_values("group").nunique()<10:
        return None
    joined=pd.DataFrame(dict(base=a.new_fp,joint=b.new_fp,area=a.area)).groupby(level="group").sum().to_numpy()
    rng=np.random.default_rng(seed)
    sample=joined[rng.integers(len(joined),size=(reps,len(joined)))].sum(1)
    valid=(sample[:,0]>0)&(sample[:,2]>0)
    if valid.sum()<.95*reps:
        return None
    delta=(sample[valid,1]-sample[valid,0])/sample[valid,0]
    rate=1e6*(sample[valid,1]-sample[valid,0])/sample[valid,2]
    before_n,after_n,area=joined.sum(0)
    return dict(before=int(before_n),after=int(after_n),area=int(area),groups=len(joined),
                relative=float((after_n-before_n)/before_n),relative_ci=np.quantile(delta,[.025,.975]).tolist(),
                per_million_change=float(1e6*(after_n-before_n)/area),rate_ci=np.quantile(rate,[.025,.975]).tolist())
