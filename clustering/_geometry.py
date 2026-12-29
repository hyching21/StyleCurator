"""Image-space tests and grouping of windows, roofs and clouds."""
from collections import defaultdict
import re
import numpy as np
from ._settings import MODE, RULES
from ._masks import choose, compare, protect, write_partition


BUILDING={"building","house","skyscraper"}
PEOPLE={"person","face"}
ANIMALS={"dog","cat","bird","bear","elephant","horse","cow","deer","giraffe"}
X,Y=np.meshgrid(np.arange(64)*8+4,np.arange(64)*8+4)
EMPTY=np.empty((0,64,64),dtype=bool)


def words(box):
    if "semantic_tokens" in box:
        return set(box["semantic_tokens"])
    return set(re.findall(r"[a-z]+",box["term"].lower()))


def area(box):
    x,y,u,v=box
    return (u-x)*(v-y)


def inner_mask(box):
    x,y,u,v=box
    return (X>=x)&(X<u)&(Y>=y)&(Y<v)


def scene(boxes):
    if MODE.get()=="fixed":
        pure=any("sky" in words(b) for b in boxes) and not any(words(b)&(BUILDING|PEOPLE|ANIMALS) for b in boxes)
    else:
        # An open-set foreground (e.g. a sailboat) must not disappear under the sky shortcut.
        pure=any("sky" in words(b) for b in boxes) and all(words(b) <= {"sky", "cloud"} for b in boxes)
    clouds=[b["ordinal"] for b in boxes if "cloud" in words(b) and area(b["box"])>=.20*512**2]
    return pure,clouds


def geometrical_parent(child,parents):
    a,b,c,d=child["box"]
    ranked=[]
    for box in parents:
        x,y,u,v=box["box"]
        covered=max(0,min(c,u)-max(a,x))*max(0,min(d,v)-max(b,y))/area(child["box"])
        if x<=(a+c)/2<u and y<=(b+d)/2<v and covered>=.80:
            ranked.append((covered,box["score"],-box["ordinal"],box))
    return max(ranked,key=lambda t:t[:3])[-1] if ranked else None


def rank(i,masks,recipes):
    p,s,k,j=recipes[i]
    return (-(p+s)/2,-int(masks[i].sum()),k,j,i)


def roof_ok(mask,recipe,parent,stability):
    p,s,_,_=recipe
    n=int(mask.sum())
    parent_n=int(parent.sum())
    if p<.85 or s<stability or not RULES["min_area"]<=n<=RULES["max_area"] or not .08<=n/parent_n<=.65:
        return False
    if (mask&parent).sum()/n<.90:
        return False
    ys=np.nonzero(parent)[0]
    return bool(np.nonzero(mask)[0].mean()<=ys.min()+.60*(ys.max()-ys.min()+1))


def plan(boxes,kept,raw,recipes,stock):
    quality=stock["quality"]
    by_prompt=defaultdict(list)
    for i in quality:
        by_prompt[recipes[i][2]].append(i)
    parents=[box for ip,box in enumerate(kept) if words(box)&BUILDING and by_prompt[ip]]
    parent_masks={b["ordinal"]:raw[by_prompt[kept.index(b)][0]] for b in parents}
    selected_prompts={recipes[q][2] for q in stock["selected"]}
    window_parents={}
    roof_parents={}
    for i,box in enumerate(kept):
        tokens=words(box)
        if not tokens&{"window","roof"}:
            continue
        p=geometrical_parent(box,parents)
        if p and "window" in tokens:
            window_parents[i]=p["ordinal"]
        if p and "roof" in tokens and i not in selected_prompts:
            roof_parents[i]=p["ordinal"]
    extras=[]
    for box in sorted(boxes,key=lambda x:(-x["score"],x["ordinal"])):
        if box.get("rejection")!="box_limit" or "window" not in words(box):
            continue
        p=geometrical_parent(box,parents)
        if p:
            extras.append({"type":"window","box":box,"parent":p["ordinal"],"points":None})
        if len(extras)==3:
            break
    return parent_masks,window_parents,roof_parents,extras


def collect_windows(masks,recipes,box_by_prompt,linked,parents):
    groups=defaultdict(list)
    audit={}
    for prompt,building in linked.items():
        inside=inner_mask(box_by_prompt[prompt]["box"])
        viable=[i for i,(p,s,k,_) in enumerate(recipes) if k==prompt and p>=.80 and s>=.90
                and masks[i].sum()>=4 and (inside&masks[i]).sum()/masks[i].sum()>=.75]
        audit[prompt]={"parent":building,"best":None,"reason":"no_qualified_in_box"}
        if viable:
            best=min(viable,key=lambda i:rank(i,masks,recipes))
            groups[building].append(best)
            audit[prompt].update(best=best,reason="candidate")
    unions=[]
    for building,items in groups.items():
        unique=[]
        for i in sorted(items,key=lambda i:rank(i,masks,recipes)):
            if any(compare(masks[i],masks[j],int(masks[i].sum()),int(masks[j].sum()))>=.85 for j in unique):
                audit[recipes[i][2]]["reason"]="window_duplicate"
            else:
                unique.append(i)
        median=np.median([masks[i].sum() for i in unique])
        members=[i for i in unique if median/3<=masks[i].sum()<=3*median]
        for i in set(unique)-set(members):
            audit[recipes[i][2]]["reason"]="area_outlier"
        if len(members)<2:
            continue
        union=np.any(masks[members],axis=0)
        if union.sum()<RULES["min_area"] or (union&parents[building]).sum()/union.sum()<.90:
            for i in members:
                audit[recipes[i][2]]["reason"]="union_area_or_parent"
            continue
        unions.append((union,members,building))
    return unions,audit


def select(original,masks,recipes,quality):
    areas=masks.sum(axis=(1,2))
    unique=[]
    duplicates={}
    for i in sorted(set(quality),key=lambda i:rank(i,masks,recipes)):
        same=next((j for j in unique if compare(masks[i],masks[j],areas[i],areas[j])>=.85),None)
        if same is None:
            unique.append(i)
        else:
            duplicates[i]=same
    protected={i:r for i in unique if (r:=protect(masks[i],areas[i],original,RULES))}
    selected,owner,rejected=choose([i for i in unique if i not in protected],masks,areas,RULES)
    labels,_=write_partition(original,owner,selected)
    assert np.array_equal(original[owner==-1],labels[owner==-1])
    return labels,{"quality":list(quality),"unique":unique,"selected":selected,"duplicates":duplicates,
                   "protected":protected,"rejected":rejected}
