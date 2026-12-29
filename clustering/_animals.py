"""Protect coherent existing animal groups when the detected boxes agree."""
import cv2
import numpy as np
from ._settings import SETTINGS
from ._geometry import ANIMALS, inner_mask, scene, words
from ._masks import box_iou


def components(mask):
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=4)
    assert count>=2
    k=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    return labels==k,int(stats[k,cv2.CC_STAT_AREA])/int(mask.sum())


def animals(kept,scene_result=None):
    s=SETTINGS["G2"]
    veto=sorted({v for box in kept for v in words(box) if v in s["negative_words"]})
    _,clouds=scene(kept) if scene_result is None else scene_result
    found=[b for b in kept if words(b)&ANIMALS or b.get("role")=="animal"]
    confidence=[b["ordinal"] for b in found if b["score"]<s["confidence"]]
    return found,{"eligible":bool(found and not veto and not clouds and not confidence),"veto":veto,
                  "large_cloud":clouds,"animals":[b["ordinal"] for b in found],"low_confidence":confidence}


def box_gate(original,kept,faces=False,semantic=None):
    found,base=animals(kept) if semantic is None else semantic
    audit=base.copy()
    audit.update(skip=False,haar_veto=bool(faces),pairing=[],tested=[])
    if not audit["eligible"] or faces:
        return audit
    s=SETTINGS["G2"]
    groups=[]
    for label in np.unique(original):
        mask=original==label
        _,frac=components(mask)
        y,x=np.where(mask)
        groups.append((int(label),mask,frac,(int(x.min()*8),int(y.min()*8),int((x.max()+1)*8),int((y.max()+1)*8))))
    adj={}
    for b in found:
        present=inner_mask(b["box"])
        k=b["ordinal"]
        adj[k]=[]
        for label,mask,connected,bbox in groups:
            hit=int((present&mask).sum())
            iou=box_iou(bbox,b["box"])
            inside=hit/int(mask.sum())
            occupancy=hit/max(1,int(present.sum()))
            passed=iou>=s["bbox_iou"] and inside>=s["group_inside"] and occupancy>=s["box_filled"] and connected>=s["component_fraction"]
            audit["tested"].append({"box":k,"group":label,"bbox_iou":iou,"group_inside":inside,"box_filled":occupancy,
                                    "connected":connected,"passes":passed})
            if passed:
                adj[k].append(label)
    used={}
    def assign(box,seen):
        for group in adj[box]:
            if group in seen:
                continue
            seen.add(group)
            if group not in used or assign(used[group],seen):
                used[group]=box
                return True
        return False
    paired=all(assign(b["ordinal"],set()) for b in found)
    audit["pairing"]=sorted([box,group] for group,box in used.items())
    audit["skip"]=paired
    return audit
