"""Verification, matched validation pilot, and explicitly approved held-out testing."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import tempfile

import cv2
import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from torch import nn
from torch.utils.data import DataLoader

from .core import ARMS, LIGHTS, VERSION, TILE, WEIGHTS, atomic, digest, freeze, locate_weights, read, sha, write
from .data import Crops, audit, choose_pilot, extract_dataset, load_item, read_labels, relight, crop, tensor, support
from .evaluate import calibrate, confusion, evaluate, paired_ci, scores, conditions
from .model import Segmenter, loss_terms, predict, stage


def arm_settings(arm):
    if arm not in (*ARMS,"ImageNet_control","C_focal","C_dice"):
        raise ValueError(f"Unknown arm {arm}")
    return dict(member="A" if arm=="A_original" else "C",frozen=arm.endswith("_original"),
                gate=arm in ("C_gate","DPGS_C"),improved=arm not in ("A_original","C_original","C_standard"),
                paired=arm in ("C_glare_loss","DPGS_C"),imagenet=arm=="ImageNet_control",
                supervised_mode={"C_focal":"focal_dice","C_dice":"dice"}.get(arm,"bce_dice"))


def build(settings,paths,device):
    model=Segmenter(settings["member"],settings["gate"],settings["imagenet"])
    if not settings["imagenet"]:
        model.load_original(paths[settings["member"]])
    if settings["frozen"]:
        model.requires_grad_(False)
    return model.to(device)


def preflight(raw,labels,rows,paths,device,seed):
    torch.manual_seed(seed)
    plain=build(arm_settings("C_original"),paths,device).eval()
    model=build(arm_settings("DPGS_C"),paths,device).eval()
    row=next(r for r in rows if any(r["labels"]))
    image,mask=load_item(raw,labels,row,True)
    y,x=np.argwhere(mask.any(0))[0]
    origin=(int(np.clip(y-TILE[0]//2,0,max(0,image.shape[0]-TILE[0]))),
            int(np.clip(x-TILE[1]//2,0,max(0,image.shape[1]-TILE[1]))))
    x=tensor(crop(image,origin))[None].to(device)
    y=torch.from_numpy(crop(mask.transpose(1,2,0),origin,mode="constant").transpose(2,0,1).copy())[None].float().to(device)
    with torch.no_grad():
        before,after=plain(x),model(x)
    if not torch.equal(before,after) or before.shape!=y.shape:
        raise ValueError("Exact C.pt identity or four-channel shape failed")
    model.requires_grad_(False)
    model.gate.requires_grad_(True)
    smooth=tensor(np.full((*TILE,3),224,np.uint8))[None].to(device)
    model(smooth).mean().backward()
    grad=float(model.gate.strength.weight.grad.norm())
    if not np.isfinite(grad) or grad<=0:
        raise ValueError("The gate has no gradient on the controlled highlight")
    with torch.no_grad():
        model.gate.strength.bias.add_(.2)
        change=float((model(smooth)-plain(smooth)).abs().max())
        model.gate.strength.bias.zero_()
    if change<=0:
        raise ValueError("The gate has no measurable influence on the controlled highlight")
    model.requires_grad_(False)
    model.base.segmentation_head.requires_grad_(True)
    model.base.decoder.blocks[-1].requires_grad_(True)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=5e-4)
    values=[]
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start=perf_counter()
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        loss=nn.functional.binary_cross_entropy_with_logits(model(x),y,pos_weight=x.new_tensor(4.))
        loss.backward()
        opt.step()
        values.append(float(loss.detach()))
    if not np.isfinite(values).all() or values[-1]>=values[0]:
        raise ValueError(f"Scratch one-crop optimization failed: {values}")
    return dict(scope="scratch preflight on one training crop",device=str(device),
                weights_sha256={key:sha(path) for key,path in paths.items()}, exact_initial_logits=True,
                gate_gradient=grad, controlled_correction=change,scratch_losses=values,
                seconds_per_scratch_step=(perf_counter()-start)/len(values),
                peak_gpu_bytes=torch.cuda.max_memory_allocated() if device.type=="cuda" else None)


def validation(model,raw,labels,rows,device):
    tables=np.zeros((2,4,4),np.int64)
    for index,row in enumerate(rows):
        im,mask=load_item(raw,labels,row)
        for i,condition in enumerate(("clean","glare") if index<16 else ("clean",)):
            p,_=predict(model,conditions(im,row["id"],condition)[0],device)
            for cls in range(4):
                tables[i,cls]+=confusion(mask[cls],p[cls]>=.5)
    values=[scores(line)["dice"] for line in tables[0]]
    if any(value is None for value in values):
        raise ValueError("Clean validation requires support for all classes")
    return float(np.mean(values)),scores(tables[1].sum(0))["dice"]


def fit(model,raw,labels,training,val,settings,epochs,budget,seed,device,out,protocol,stop_after=None, tile=TILE,overlap=64):
    out.mkdir(parents=True,exist_ok=True)
    freeze(out/"fit_protocol.json",protocol)
    sampler=Crops(raw,labels,training,settings["improved"],budget,seed,tile,overlap)
    print(json.dumps({"rows":len(training),"patch_pool_sizes":{k:len(v) for k,v in sampler.pools.items()}}),flush=True)
    groups=[dict(params=model.base.encoder.parameters(),lr=3e-6),
            dict(params=list(model.base.decoder.parameters())+list(model.base.segmentation_head.parameters()),lr=5e-5)]
    if model.gate is not None:
        groups.append(dict(params=model.gate.parameters(),lr=2e-4))
    optimizer=torch.optim.AdamW(groups,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",patience=2,factor=.5)
    amp=device.type=="cuda"
    scaler=torch.amp.GradScaler(device.type,enabled=amp)
    last,best=out/"last.pt",out/"best.pt"
    start,stale,history=0,0,[]
    if last.exists():
        state=torch.load(last,map_location="cpu",weights_only=True)
        if state["protocol"]!=protocol:
            raise ValueError("Checkpoint protocol mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.random.set_rng_state(state["rng"])
        if amp and state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        start=state["epoch"]
        best_value,stale,history=state["best_value"],state["stale"],state["history"]
        if state["improved"]:
            atomic(best,lambda temp:torch.save(dict(model=state["model"],epoch=start,settings=settings,protocol=protocol),temp))
    else:
        best_value,glare=validation(model,raw,labels,val,device)
        write(out/"epoch_zero.json",dict(clean_dice=best_value,glare_preview_dice=glare))
        atomic(best,lambda temp:torch.save(dict(model=model.state_dict(),epoch=0,settings=settings,protocol=protocol),temp))
    for epoch in range(start,min(epochs,stop_after or epochs)):
        if epoch>=5 and stale>=4:
            break
        torch.manual_seed(seed+epoch)
        draws=sampler.set_epoch(epoch)
        loader=DataLoader(sampler,batch_size=2,num_workers=2 if amp else 0,pin_memory=amp,
                          generator=torch.Generator().manual_seed(seed+epoch))
        stage(model,epoch)
        clock=perf_counter()
        observed=torch.zeros(4,device=device)
        total_steps=(len(loader)+3)//4
        seen=0
        tracked={}
        gradient=0.
        if amp:
            torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        for step,batch in enumerate(loader,1):
            batch=tuple(t.to(device,non_blocking=amp) for t in batch)
            observed+=batch[2].flatten(2).any(2).sum(0)
            accumulation=min(4,len(loader)-(step-1)//4*4)
            with torch.autocast(device.type,enabled=amp):
                loss,parts=loss_terms(model,batch,settings["improved"],settings["paired"],settings["supervised_mode"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite objective at epoch {epoch+1}, batch {step}")
            scaler.scale(loss/accumulation).backward()
            tracked={key:tracked.get(key,0)+float(value.detach()) for key,value in dict(parts,objective=loss).items()}
            if step%4==0 or step==len(loader):
                scaler.unscale_(optimizer)
                if model.gate is not None:
                    gradient+=float(model.gate.strength.weight.grad.norm())
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                seen+=1
                if seen%16==0 or seen==total_steps:
                    estimate=(perf_counter()-clock)/seen*(total_steps-seen)
                    print(f"Epoch {epoch+1} updates {seen}/{total_steps}, training ETA {estimate:.0f}s",flush=True)
        actual=observed.int().tolist()
        if settings["improved"] and not min(actual):
            raise ValueError("A required class has no sampled post-augmentation patches")
        value,glare=validation(model,raw,labels,val,device)
        improved=value>best_value
        best_value=max(value,best_value)
        stale=0 if improved else stale+1
        scheduler.step(value)
        history.append(dict(epoch=epoch+1,seconds=perf_counter()-clock,draws=draws,positive_patches=actual,
                            val_macro_dice=value,glare_preview_micro_dice=glare,optimizer_steps=seen,
                            gates_grad_norm=gradient/seen if model.gate is not None else None,
                            peak_gpu_bytes=torch.cuda.max_memory_allocated() if amp else None,
                            **{key:val/len(loader) for key,val in tracked.items()}))
        def state(temp):
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                            scaler=scaler.state_dict(),epoch=epoch+1,best_value=best_value,stale=stale,history=history,
                            improved=improved,protocol=protocol,rng=torch.random.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state_all() if amp else []),temp)
        atomic(last,state)
        if improved:
            atomic(best,lambda temp:torch.save(dict(model=model.state_dict(),epoch=epoch+1,settings=settings,protocol=protocol),temp))
        write(out/"history.json",history)
        print(json.dumps(history[-1]),flush=True)
    return best


def decision(evaluations,seed):
    baseline,control,joint=(evaluations[arm] for arm in ("C_balanced","C_standard","DPGS_C"))
    def select(evaluation,table="summary"):
        df=pd.read_csv(evaluation/f"{table}.csv")
        return df[df.threshold_mode=="fixed"]
    clean=lambda path: float(select(path).set_index("condition").loc["clean","dice"])
    data_c,data_j=select(control).set_index("condition"),select(joint).set_index("condition")
    distorted=float((data_j.dice-data_c.dice).drop("clean").mean())
    base_class=select(baseline,"per_class").set_index(["condition","label"])
    joint_class=select(joint,"per_class").set_index(["condition","label"])
    micro=joint_class.small_recall-base_class.small_recall
    micro_drop=float(micro.min(skipna=False))
    before,after=[pd.read_csv(path/"paired.csv").query("condition == 'glare' and label <= 2") for path in (baseline,joint)]
    interval=paired_ci(before,after,seed)
    rate_before=read(control/"metrics.json")["latency_ms_median"]
    rate_after=read(joint/"metrics.json")["latency_ms_median"]
    overhead=rate_after/rate_before-1 if rate_before and rate_after is not None else None
    clean_base,clean_control=clean(joint)-clean(baseline),clean(joint)-clean(control)
    checks=dict(practical_reduction=interval is not None and interval["relative"]<=-.10 and interval["relative_ci"][1]<0,
                total_glare_fp_reduced=int(after.total_fp.sum())<int(before.total_fp.sum()),
                clean_noninferiority=clean_base>=-.005 and clean_control>=-.005,
                micro_noninferiority=np.isfinite(micro_drop) and micro_drop>=-.03,
                distorted_gain=distorted>=.005,overhead=overhead is not None and overhead<=.25)
    estimable=interval is not None and np.isfinite([micro_drop, clean_base, clean_control,distorted]).all() and overhead is not None
    return dict(passed=bool(estimable and all(checks.values())),estimable=bool(estimable),acceptance={k:bool(v) for k,v in checks.items()},
                paired_glare=interval,clean_dice_vs_control=clean_control,clean_dice_vs_base=clean_base,
                worst_small_recall_delta=micro_drop if np.isfinite(micro_drop) else None,
                mean_distorted_dice_vs_control=distorted,latency_overhead=overhead,
                note="Validation only. Promotion also requires explicit approval.")


def guarded_pilot(study,base,approved):
    if not approved:
        raise ValueError("Final mode requires explicit approval after a passing reviewed pilot")
    record=read(study/"pilot"/"decision.json")
    if not record["passed"] or not record["estimable"] or record["base"]!=base:
        raise ValueError("Final mode requires an estimable, matching and passing pilot")
    return sha(study/"pilot"/"decision.json")


def run(args):
    if args.mode=="results":
        from .report import summarize
        print(summarize(args.study/args.results))
        return
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select a GPU runtime.")
    device=torch.device(args.device)
    source=sha(args.dataset)
    raw=args.cache/f"severstal-{source[:16]}"
    extract_dataset(args.dataset,raw)
    paths=locate_weights(args.weights)
    args.study.mkdir(parents=True,exist_ok=True)
    with FileLock(str(args.study/"active.lock"),timeout=0):
        freeze(args.study/"assets.json",dict(dataset=source,source_map=sha(args.source_map) if args.source_map else None,
                                              seed=args.seed,version=VERSION,source_release=args.release_id,
                                              checkpoints={k:v[1] for k,v in WEIGHTS.items()}))
        manifest=args.study/"data"/"manifest.json"
        if not manifest.exists():
            audit(raw,manifest.parent,args.seed,args.source_map)
        info=read(manifest)
        if sha(raw/"train.csv")!=info["annotation_sha256"]:
            raise ValueError("Annotation identity changed")
        print(json.dumps({k:v for k,v in info.items() if k!="rows"},indent=2),flush=True)
        rows=info["rows"]
        labels=read_labels(raw)
        full_train=[r for r in rows if r["split"]=="train"]
        full_val=[r for r in rows if r["split"]=="val"]
        base=dict(manifest=sha(manifest),assets=sha(args.study/"assets.json"),seed=args.seed,version=VERSION)
        if not (args.study/"verification.json").exists():
            verified=preflight(raw,labels,full_train,paths,device,args.seed)
            write(args.study/"verification.json",dict(verified,base=base))
        verified=read(args.study/"verification.json")
        if verified["base"]!=base or verified["device"]!=str(device):
            raise ValueError("Preflight belongs to another study or compute device.")
        print(json.dumps(verified,indent=2),flush=True)
        if args.mode=="verify":
            return
        approval=guarded_pilot(args.study,base,args.approve) if args.mode=="final" else None
        phase=args.study/args.mode
        phase.mkdir(exist_ok=True)
        if args.mode=="pilot":
            train,validation_rows=choose_pilot(rows,args.seed,args.train_cap)
            scoring=validation_rows
            arms=(ARMS+(("ImageNet_control",) if args.imagenet_control else ())
                  +(("C_focal","C_dice") if args.loss_controls else ()))
        else:
            train,validation_rows=full_train,full_val
            scoring=[r for r in rows if r["split"]=="test"]
            arms=("DPGS_C",)
        freeze(phase/"cohorts.json",dict(train=[r["id"] for r in train],val=[r["id"] for r in validation_rows],
                                        evaluation=[r["id"] for r in scoring],train_support=support(train),
                                        validation_support=support(validation_rows)))
        protocol=dict(base=base,mode=args.mode,arms=list(arms),epochs=args.epochs,budget=args.budget,
                      device=str(device),cohorts=sha(phase/"cohorts.json"),approval=approval,conditions=list(LIGHTS))
        freeze(phase/"protocol.json",protocol)
        evaluated={}
        for arm in arms:
            out=phase/arm
            out.mkdir(exist_ok=True)
            settings=arm_settings(arm)
            identity=dict(protocol,arm=arm,settings=settings)
            # Baseline and trained evaluations share identical frozen inputs.
            done=out/"evaluation"/"complete.json"
            best=out/"best.pt"
            selected=out/"selected.json"
            print(arm,flush=True)
            if not selected.exists():
                model=build(settings,paths,device)
                if settings["frozen"]:
                    atomic(best,lambda tmp:torch.save(dict(model=model.state_dict(),epoch=0,settings=settings,protocol=identity),tmp))
                else:
                    fit(model,raw,labels,train,validation_rows,settings,args.epochs,args.budget,args.seed,device,out,identity)
                state=torch.load(best,map_location="cpu",weights_only=True)
                model.load_state_dict(state["model"],strict=True)
                freeze(selected,dict(checkpoint=sha(best),thresholds=calibrate(model,raw,labels,validation_rows,device),
                                     identity=digest(identity),selected_epoch=state["epoch"]))
            chosen=read(selected)
            if chosen["checkpoint"]!=sha(best) or chosen["identity"]!=digest(identity):
                raise ValueError(f"Selected checkpoint integrity failure for {arm}")
            if args.mode=="final":
                freeze(phase/"test_lock.json",dict(chosen,phase=sha(phase/"protocol.json")))
            if not done.exists():
                model=Segmenter(settings["member"],settings["gate"]).to(device)
                model.load_state_dict(torch.load(best,map_location="cpu",weights_only=True)["model"],strict=True)
                with tempfile.TemporaryDirectory(dir=out) as tmp:
                    pending=Path(tmp)/"evaluation"
                    pending.mkdir()
                    evaluate(model,raw,labels,scoring,device,LIGHTS,chosen["thresholds"],pending)
                    write(pending/"complete.json",chosen)
                    pending.rename(done.parent)
            if read(done)!=chosen:
                raise ValueError("Cached evaluation does not match selected checkpoint")
            evaluated[arm]=done.parent
        if args.mode=="pilot":
            verdict=decision(evaluated,args.seed)
            write(phase/"decision.json",dict(verdict,base=base))
            print(json.dumps(verdict,indent=2),flush=True)
        from .report import summarize
        print(summarize(phase))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("verify","pilot","final","results"),default="pilot")
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--dataset",type=Path)
    parser.add_argument("--cache",type=Path,default=Path("/content/dpgs-cache"))
    parser.add_argument("--weights",type=Path,action="append",default=[])
    parser.add_argument("--source-map",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--epochs",type=int,default=5)
    parser.add_argument("--budget",type=int,default=768)
    parser.add_argument("--train-cap",type=int,default=640)
    parser.add_argument("--release-id",default=VERSION)
    parser.add_argument("--results",choices=("pilot","final"),default="pilot")
    parser.add_argument("--approve",action="store_true")
    parser.add_argument("--imagenet-control",action="store_true")
    parser.add_argument("--loss-controls",action="store_true")
    args=parser.parse_args()
    if args.mode!="results" and (args.dataset is None or not args.weights):
        parser.error("Provide --dataset and at least one --weights directory")
    if args.mode=="pilot" and not 5<=args.epochs<=10 or args.mode=="final" and args.epochs<5:
        parser.error("Use 5–10 pilot epochs and at least 5 final epochs")
    if args.mode=="final" and not args.approve:
        parser.error("Final mode requires --approve after reviewing the passing pilot")
    run(args)


if __name__=="__main__":
    main()
