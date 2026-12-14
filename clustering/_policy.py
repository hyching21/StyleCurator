"""Choose at most one follow-up search. Keep verified groups unchanged."""
from dataclasses import dataclass
import numpy as np
from ._settings import RULES, POLICY, canonical
from ._animals import box_gate
from ._masks import protect, write_partition
from ._geometry import Y, inner_mask
from ._vocabulary import terms


BODY={"face","hair","garment","animal"}
BUILD={"building","house","skyscraper"}


@dataclass
class View:
    audit: dict
    masks: np.ndarray

    def boxes(self):
        bank={b["ordinal"]:b for b in self.audit["raw_boxes"]}
        return [bank[k] for k in self.audit["kept"]]

    def candidates(self,role=None):
        box={b["ordinal"]:b for b in self.boxes()}
        for index,(m,row) in enumerate(zip(self.masks,self.audit["masks"],strict=True)):
            b=box.get(row["box"])
            if b is None:
                continue
            if role is None or kind(b)==role:
                yield m,row,b,index


def kind(box):
    t=terms(box["term"])
    if t&BUILD and not (t&{"sky","person","face","balcony"}):
        return "building"
    if t=={"sky"}:
        return "sky"
    return box["role"]


def overlap(a,b):
    return int((a&b).sum())/max(1,int(a.sum()))


def priority(row):
    mask,r,_,idx=row
    return (-(r["iou"]+r["stability"]),-int(mask.sum()),idx)


def sized(mask,cfg):
    lo,hi=cfg["area_cells"]
    return lo<=int(mask.sum())<=hi


class Control:
    def __init__(self,a,b,v0,cfg):
        self.a=a
        self.b=b
        self.v0=v0
        self.cfg=cfg
        boxes=v0.boxes()
        people=[q for q in boxes if q["role"]=="person"]
        def area(box):
            l,t,r,g=box["box"]
            return (r-l)*(g-t)/(512*512)
        self.main=[q for q in people if area(q)>=cfg["person_area_min"]]
        self.parent=inner_mask(self.main[0]["box"]) if len(self.main)==1 else None
        verified={}
        group_ids=set()
        for m,meta,box,_ in v0.candidates():
            role=kind(box)
            if not meta["quality"] or role not in BODY|{"sky"}:
                continue
            matching=[j for j in np.unique(b) if overlap(b==j,m)>=.80 and overlap(m,b==j)>=.60]
            if matching:
                group_ids.update(int(j) for j in matching)
                verified.setdefault(role,[]).append(m)
        self.protected_groups=sorted(group_ids)
        self.block=np.isin(b,self.protected_groups)
        self.face=self.combined(verified.get("face",[]))
        self.verified_clothing=bool(verified.get("garment"))
        self.animal_maps=[inner_mask(q["box"]) for q in boxes if kind(q)=="animal"]
        self.isolated=any(q["role"]=="face" and not any(
            overlap(inner_mask(q["box"]),inner_mask(p["box"]))>=cfg["parent_coverage_min"] for p in people)
                          for q in boxes)
        self.restore=bool(not np.array_equal(canonical(a),canonical(b)) and not self.main and
                          not (self.face.any() and self.verified_clothing) and
                          (self.isolated or any(kind(q)=="animal" for q in boxes)))
        self.need=None
        if self.parent is not None:
            if not any(r["quality"] and self.belongs(m) for m,r,_,_ in v0.candidates("garment")):
                self.need="garment"
        elif not self.main and any(kind(x)=="sky" for x in boxes) and not any(kind(x)=="building" for x in boxes):
            self.need="building"

    @staticmethod
    def combined(items):
        return np.any(items,axis=0) if items else np.zeros((64,64),bool)

    def belongs(self,mask,animals=None):
        if self.parent is None or not mask.any() or overlap(mask,self.parent)<self.cfg["parent_coverage_min"]:
            return False
        if any(overlap(mask,a)>=self.cfg["parent_coverage_min"] for a in (self.animal_maps if animals is None else animals)):
            return False
        _,y,_,v=self.main[0]["box"]
        high=Y[mask].mean()<=y+(v-y)*2/3
        below=self.face.any() and Y[mask].mean()>=Y[self.face].max()
        return bool(high or below)

    def add(self,items,role,animal):
        records=[]
        found=False
        for mask,meta,box,i in sorted(items,key=priority):
            found=True
            status="accepted"
            intersect=overlap(mask,self.block)
            cleaned=mask&~self.block
            if not meta["quality"]:
                status="mask_quality"
            elif role=="garment" and not self.belongs(mask,animal):
                status="garment_parent"
            elif intersect>self.cfg["contamination_max"]:
                status="protected_overlap"
            elif not sized(cleaned,self.cfg):
                status="small_after_guard"
            elif reason:=protect(cleaned,int(cleaned.sum()),self.b,RULES):
                status=reason
            records.append(dict(candidate=i,box=box["term"],score=meta["iou"],stability=meta["stability"],
                                protected_fraction=intersect,status=status))
            if status=="accepted":
                owner=np.full((64,64),-1,np.int32)
                owner[cleaned]=0
                result,_=write_partition(self.b,owner,[0])
                if any(not np.array_equal(result==g,self.b==g) for g in self.protected_groups):
                    records[-1]["status"]="writeback_failed"
                    return self.b,dict(reason="writeback_failed",candidates=records,changed=False)
                return result,dict(reason="added_"+role,candidates=records,changed=True)
        return self.b,dict(reason="candidates_rejected" if found else "no_"+role+"_box_or_mask",candidates=records,changed=False)

    def rescue(self,v2):
        boxes=v2.boxes()
        judgment=box_gate(self.a,boxes)
        if judgment["skip"]:
            return self.a,dict(reason="animal_restored",changed=True,animal_gate=judgment)
        return self.b,dict(reason="animal_check_failed",changed=False,animal_gate=judgment)


def decide(original, base, first, fetch):
    control = Control(original, base, first, POLICY)
    if control.restore:
        labels, info = control.rescue(fetch("V2", "animal"))
        return labels, info["reason"], "V2"
    if control.need:
        added = fetch("V1", control.need)
        animals = control.animal_maps + [
            inner_mask(b["box"]) for b in added.boxes() if kind(b) == "animal"
        ]
        labels, info = control.add(added.candidates(control.need), control.need, animals)
        return labels, info["reason"], "V1"
    return base, "no_trigger", None
