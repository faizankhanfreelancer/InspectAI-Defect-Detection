"""Four-channel ImageNet-normalized EfficientNet-B3 U-Net with identity-start DPGS."""
import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch import nn
from torch.nn import functional as F

from .core import MEAN, STD, WEIGHTS, TILE, OVERLAP
from .data import points, crop, tensor


class GlareGate(nn.Module):
    cap = .75

    def __init__(self):
        super().__init__()
        self.strength=nn.Conv2d(7,4,1)
        nn.init.zeros_(self.strength.weight)
        nn.init.zeros_(self.strength.bias)

    def correction(self,logits,rgb):
        l=(rgb.float() * rgb.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
        near=F.avg_pool2d(l,3,1,1,count_include_pad=False)
        broad=F.avg_pool2d(l,(1,17),1,(0,8),count_include_pad=False)
        broad=F.avg_pool2d(broad,(17,1),1,(8,0),count_include_pad=False)
        detail=F.max_pool2d((l-near).abs(),5,1,2)
        support=((broad-.55)/.35).clamp(0,1)
        protection=(detail/.04).clamp(0,1)
        features=torch.cat((logits.float().clamp(-8,8),l,broad,protection),dim=1)
        return self.cap*support*(1-protection)*self.strength(features).float().clamp(0,1)


class Segmenter(nn.Module):
    def __init__(self, member="C", gate=False, imagenet=False):
        super().__init__()
        self.base=smp.Unet(WEIGHTS[member][0],encoder_weights="imagenet" if imagenet else None,
                           classes=4,decoder_channels=(256,128,64,32,16))
        self.gate=GlareGate() if gate else None
        self.register_buffer("mean",torch.tensor(MEAN)[None,:,None,None],persistent=False)
        self.register_buffer("std",torch.tensor(STD)[None,:,None,None],persistent=False)

    def forward(self,x,return_correction=False):
        logits=self.base(x)
        correction=self.gate.correction(logits,(x*self.std+self.mean).clamp(0,1)) if self.gate is not None else None
        if correction is not None:
            logits=logits-correction
        return (logits,correction) if return_correction else logits

    def load_original(self,path):
        self.base.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)


def stage(model,epoch):
    model.train()
    model.base.eval()
    model.base.encoder.requires_grad_(False)
    model.base.decoder.requires_grad_(False)
    if epoch>=1:
        model.base.decoder.blocks[-1].requires_grad_(True)
    if epoch>=2:
        model.base.encoder._blocks[-2:].requires_grad_(True)
    if epoch>=3:
        model.base.decoder.blocks[-2].requires_grad_(True)
    if epoch>=4:
        model.base.encoder._blocks[-8:-2].requires_grad_(True)


def soft_dice(logits,target,valid):
    p=logits.float().sigmoid()*valid
    target=target*valid
    intersection=(p*target).sum((0,2,3))
    return 1-((2*intersection+1)/(p.sum((0,2,3))+target.sum((0,2,3))+1)).mean()


def loss_terms(model,batch,improved,paired,supervised_mode="bce_dice"):
    clean,distorted,y,valid,visible,lift=batch
    a,b=model(clean),model(distorted)
    def supervision(z,mask):
        weights=z.new_tensor([1.5,2,1,1])[None,:,None,None] if improved else None
        bce=F.binary_cross_entropy_with_logits(z.float(),y,reduction="none",pos_weight=weights)
        if supervised_mode=="focal_dice":
            correct=(z.float()*(2*y-1)).sigmoid()
            bce=bce*(1-correct).square()
        supervised=(bce*mask).sum()/mask.expand_as(bce).sum().clamp_min(1)
        return supervised,soft_dice(z,y,mask)
    left=supervision(a,valid)
    right=supervision(b,visible)
    bce,dice=(x*.5+y*.5 for x,y in zip(left,right))
    ac,bc=a.float().sigmoid(),b.float().sigmoid()
    consistency=((ac-bc).square()*visible).sum()/visible.expand_as(ac).sum().clamp_min(1)
    allowed=visible & lift & ~y.bool().any(dim=1,keepdim=True)
    errors=((bc-ac.detach()-.005).relu()*bc.detach()*allowed*bc.new_tensor([2,2,1,1])[None,:,None,None])
    errors=errors.transpose(0,1).flatten(1)
    top=errors.topk(max(1,errors.shape[1]//50),dim=1,sorted=False).values
    overshoot=top.sum()/(top>0).sum().clamp_min(1)
    harder=(F.softplus(b[:,:2].float())*visible*(~y[:,:2].bool())).flatten()
    hard=harder.topk(max(1,harder.numel()//50),sorted=False).values.mean()
    objective=(0 if supervised_mode=="dice" else bce)+dice+(.025*hard if improved else 0)+(.05*consistency+.15*overshoot if paired else 0)
    return objective,dict(bce=bce,dice=dice,consistency=consistency,overshoot=overshoot,hard=hard)


@torch.inference_mode()
def predict(model,image,device,tile=TILE,overlap=OVERLAP,batch=4,with_gate=False):
    model.eval()
    h,w=image.shape[:2]
    probabilities=np.zeros((4,h,w),np.float32)
    correction=np.zeros((h,w),np.float32) if with_gate and model.gate is not None else None
    total=np.zeros((h,w),np.float32)
    window=np.maximum(np.hanning(tile[0]),.1)[:,None]*np.maximum(np.hanning(tile[1]),.1)[None,:]
    coords=points(h,w,tile,overlap)
    for j in range(0,len(coords),batch):
        subset=coords[j:j+batch]
        x=torch.stack([tensor(crop(image,p,tile)) for p in subset]).to(device)
        with torch.autocast(device.type,enabled=device.type=="cuda"):
            logits,delta=model(x,return_correction=True)
        probs=logits.float().sigmoid().cpu().numpy()
        if correction is not None:
            offsets=delta.amax(1).cpu().numpy()
        for index,(y,x) in enumerate(subset):
            th=min(tile[0],h-y)
            tw=min(tile[1],w-x)
            weight=window[:th,:tw]
            area=np.s_[y:y+th,x:x+tw]
            probabilities[:,area[0],area[1]]+=probs[index,:,:th,:tw]*weight
            total[area]+=weight
            if correction is not None:
                correction[area]+=offsets[index,:th,:tw]*weight
    return probabilities/total, correction/total if correction is not None else None
