"""Consolidate windows belonging to one building while retaining separate roof and wall groups."""
from collections import defaultdict
import numpy as np
from ._settings import RULES
from ._geometry import collect_windows, plan, rank, roof_ok, scene, select
from ._masks import adjudicate, compare


def with_large(masks,rec,box_by_prompt,linked,parents):
    unions,audit=collect_windows(masks,rec,box_by_prompt,linked,parents)
    trials={}
    groups=defaultdict(list)
    for v in audit.values():
        if v["best"] is not None and v["reason"]!="window_duplicate":
            groups[v["parent"]].append(v["best"])
    areas=masks.sum(axis=(1,2))
    changed={}
    for parent,indices in groups.items():
        ordered=sorted(indices,key=lambda i:rank(i,masks,rec))
        median=float(np.median(areas[ordered]))
        ordinary=[i for i in ordered if median/3<=areas[i]<=3*median]
        if len(ordinary)<2:
            continue
        appended=[]
        for i in ordered:
            if areas[i]<=3*median:
                continue
            coverage=float((masks[i]&parents[parent]).sum()/areas[i])
            parent_fraction=float(areas[i]/parents[parent].sum())
            collision=max(float((masks[i]&masks[j]).sum()/min(areas[i],areas[j])) for j in ordinary)
            good=coverage>=.90 and parent_fraction<=.20 and collision<=.20
            trials[i]={"parent":parent,"area":int(areas[i]),"median":median,"inside_parent":coverage,
                       "parent_fraction":parent_fraction,"max_ordinary_overlap":collision,"accepted":good}
            if good:
                appended.append(i)
        if not appended:
            continue
        members=ordinary+appended
        merged=np.any(masks[members],axis=0)
        if merged.sum()>=RULES["min_area"] and (merged&parents[parent]).sum()/merged.sum()>=.90:
            changed[parent]=(merged,members,parent)
            for i in appended:
                audit[rec[i][2]]["reason"]="large_window_accepted"
    combined=[changed.pop(p,(m,members,p)) for m,members,p in unions]
    return combined+list(changed.values()),audit,trials


def duplicate_pool(synthetic,linked,masks,rec):
    blocked={}
    areas=masks.sum(axis=(1,2))
    for union,info in synthetic.items():
        members=info["members"]
        parent=info["parent"]
        rows={}
        for i in members:
            rows[i]={"candidate":i,"member":i,"prompt":rec[i][2],"member_prompt":rec[i][2],"iou":1.,"reason":"union_member"}
        for i,(_,_,prompt,_) in enumerate(rec):
            if i in rows or linked.get(prompt)!=parent:
                continue
            for j in members:
                overlap=float(compare(masks[i],masks[j],areas[i],areas[j]))
                if prompt==rec[j][2] or overlap>=.85:
                    rows[i]={"candidate":i,"member":j,"prompt":prompt,"member_prompt":rec[j][2],"iou":overlap,
                             "reason":"same_prompt" if prompt==rec[j][2] else "same_window_iou"}
                    break
        blocked[union]=rows
    return blocked


def branch(original,boxes,kept,raw,recipes,request):
    pure,clouds=scene(kept)
    info={"scene":pure,"big_cloud_ordinals":clouds,"early_skip":False,"selected":[],"extras":[],"window_unions":{},
          "window_exclusions":{},"union_rejections":{},"protection":[]}
    if pure and not clouds:
        return original.copy(),info|{"early_skip":True}
    _,_,stock=adjudicate(original,raw,recipes,RULES)
    if pure:
        prompts={i for i,b in enumerate(kept) if b["ordinal"] in clouds}
        group,audit=select(original,raw,recipes,[i for i in stock["quality"] if recipes[i][2] in prompts])
        return group,info|audit

    parent_masks,window_map,roof_map,extra_requests=plan(boxes,kept,raw,recipes,stock)
    masks=list(raw)
    rec=list(recipes)
    box_by_prompt=dict(enumerate(kept))
    for extra in extra_requests:
        prompt=len(box_by_prompt)
        box=extra["box"]
        box_by_prompt[prompt]=box
        extra_masks,r=request(box["box"],extra["points"],prompt)
        indices=list(range(len(masks),len(masks)+len(extra_masks)))
        masks.extend(extra_masks)
        rec.extend(r)
        window_map[prompt]=extra["parent"]
        info["extras"].append(extra|{"prompt":prompt,"indices":indices})
    arr=np.array(masks,bool).reshape(-1,64,64)
    viable=[]
    roof_notes={}
    for prompt,parent in roof_map.items():
        scoped=[i for i,v in enumerate(rec) if v[2]==prompt]
        valid=[i for i in scoped if roof_ok(arr[i],rec[i],parent_masks[parent],.85)]
        viable.extend(valid)
        roof_notes[prompt]={"parent":parent,"tested":scoped,"qualified":valid}
    roofs=[min(viable,key=lambda i:rank(i,arr,rec))] if viable else []
    unions,windows,large=with_large(arr,rec,box_by_prompt,window_map,parent_masks)
    synthetic={}
    union_masks=[]
    for mask,members,building in unions:
        worst=min((rec[i] for i in members),key=lambda r:((r[0]+r[1])/2,r[2],r[3]))
        j=len(arr)+len(union_masks)
        synthetic[j]={"parent":building,"members":members}
        union_masks.append(mask)
        rec.append((worst[0],worst[1],len(box_by_prompt)+j,0))
    if union_masks:
        arr=np.concatenate((arr,np.array(union_masks)))
    quality=set(stock["quality"])
    if roofs:
        quality.difference_update(i for i in stock["quality"] if recipes[i][2] in roof_map)
    quality.update(roofs)
    excluded=duplicate_pool(synthetic,window_map,arr,rec)
    active=set(synthetic)
    while True:
        replaced={i for k in active for i in excluded[k]}
        pool=sorted((quality|active)-replaced)
        output,audit=select(original,arr,rec,pool)
        removed=active-set(audit["selected"])
        if not removed:
            break
        for k in sorted(removed):
            info["union_rejections"][k]=next((audit[name][k] for name in ("duplicates","protected","rejected") if k in audit[name]),"not_selected")
        active-=removed
    return output,info|audit
