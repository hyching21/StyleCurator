"""Filter overlapping SAM proposals and write accepted regions into a new group map."""
from time import perf_counter
import numpy as np
from ._settings import canonical


def box_iou(a,b):
    l,t,r,g = max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])
    hit = max(0,r-l)*max(0,g-t)
    return hit/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-hit)


def reduce_boxes(raw,rules):
    kept=[]
    for row in sorted(raw,key=lambda q:(-q["score"],q["ordinal"])):
        box=row["box"]
        if box is None or box[0]>=box[2] or box[1]>=box[3]:
            row["rejection"]="invalid_box"
        elif any(box_iou(box,x["box"])>=rules["box_dedup"] for x in kept):
            row["rejection"]="duplicate_box"
        elif len(kept)>=rules["max_boxes"]:
            row["rejection"]="box_limit"
        else:
            row["rejection"]=None
            kept.append(row)
    return kept


def compare(mask, prior, area, prior_area):
    hit=int((mask&prior).sum())
    return hit/(area+prior_area-hit)


def qualify(raw, recipes, rule):
    areas=raw.sum(axis=(1,2))
    notes=[{"index":i,"area":int(areas[i]),"predicted_iou":p[0],"stability":p[1],"prompt":p[2],"slot":p[3],
            "rank_score":(p[0]+p[1])/2,"failures":[]} for i,p in enumerate(recipes)]
    survivors=[]
    for info in notes:
        fail=info["failures"]
        if info["predicted_iou"]<rule["sam_iou"]:
            fail.append("predicted_iou")
        if info["stability"]<rule["stability"]:
            fail.append("stability")
        if not rule["min_area"]<=info["area"]<=rule["max_area"]:
            fail.append("mask_area")
        if not fail:
            survivors.append(info)
    survivors.sort(key=lambda q:(-q["rank_score"],-q["area"],q["prompt"],q["slot"]))
    unique=[]
    quality=[q["index"] for q in survivors]
    for q in survivors:
        k=q["index"]
        if any(compare(raw[k],raw[j],areas[k],areas[j])>=rule["mask_dedup"] for j in unique):
            q["failures"].append("mask_duplicate")
        else:
            unique.append(k)
    return notes,areas,quality,unique


def protect(raw,area,original,rule):
    previous=np.unique(original)
    counts=np.bincount(np.searchsorted(previous,original).ravel(),minlength=len(previous))
    covered=np.bincount(np.searchsorted(previous,original[raw]),minlength=len(previous))
    if (covered/(area+counts-covered)>=rule["original_equivalent"]).any():
        return "already_original"
    whole=(counts>=rule["original_large"])&(covered/counts>=rule["merge_original_cover"])
    partial=(covered>=rule["min_area"])&((counts-covered)>=rule["min_area"])
    if whole.sum()>=2 and not (partial&~whole).any():
        return "would_merge_original"
    return None


def ownership(indices,raw,parents):
    owner=np.full((64,64),-1,np.int32)
    for i in indices:
        replace=owner==-1
        for k in parents.get(i,()):
            replace|=owner==k
        owner[raw[i]&replace]=i
    return owner


def choose(indices,raw,areas,rule):
    chosen=[]
    trace={}
    parents={}
    for i in indices:
        if len(chosen)>=rule["max_selected"]:
            trace[i]="max_selected"
            continue
        prospective={k:set(v) for k,v in parents.items()}
        prospective[i]=set()
        conflict=False
        for j in chosen:
            smaller,larger=sorted((i,j),key=lambda n:(areas[n],n))
            intersection=int((raw[i]&raw[j]).sum())
            frac=intersection/areas[smaller]
            if frac>=rule["nested_overlap"] and areas[smaller]<=areas[larger]*rule["nested_max_ratio"]:
                prospective[smaller].add(larger)
            elif frac>rule["overlap"]:
                conflict=True
        if conflict:
            trace[i]="overlap"
            continue
        if any(prospective[parent] for p in prospective.values() for parent in p):
            trace[i]="third_nesting_level"
            continue
        tentative=chosen+[i]
        tile=ownership(tentative,raw,prospective)
        if any((tile==k).sum()<rule["min_area"] for k in tentative):
            trace[i]="insufficient_exclusive_area"
            continue
        chosen=tentative
        parents=prospective
    return chosen,ownership(chosen,raw,parents),trace


def write_partition(original,owner,selected):
    out=original.copy() if original is not None else np.full((64,64),-1,dtype=np.int32)
    start=int(original.max())+1 if original is not None else 0
    for offset,i in enumerate(selected):
        out[owner==i]=start+offset
    if original is not None:
        assert np.array_equal(out[owner==-1],original[owner==-1])
        prior=np.unique(original)
        cross={str(v):{str(j):int((out[original==v]==j).sum()) for j in np.unique(out[original==v])} for v in prior}
    else:
        cross={}
    return out,cross


def adjudicate(original,raw,recipes,rule):
    started=perf_counter()
    notes,areas,quality,unique=qualify(raw,recipes,rule)
    admissible=[]
    protected={}
    for i in unique:
        reject=protect(raw[i],areas[i],original,rule)
        if reject:
            protected[i]=reject
        else:
            admissible.append(i)
    final,owner,rejected=choose(admissible,raw,areas,rule)
    pure,pure_owner,pure_reject=choose(unique,raw,areas,rule)
    selected=perf_counter()
    labels,old_to_new=write_partition(original,owner,final)
    standalone,_=write_partition(None,pure_owner,pure)
    written=perf_counter()
    return labels,standalone,{"candidates":notes,"quality":quality,"unique":unique,"protected":protected,
                              "admissible":admissible,"selected":final,"rejected":rejected,"standalone_selected":pure,
                              "standalone_rejected":pure_reject,"old_to_new":old_to_new,
                              "phase_seconds":{"automatic_decision":selected-started,"writeback":written-selected},
                              "changed":not np.array_equal(canonical(labels),canonical(original))}
