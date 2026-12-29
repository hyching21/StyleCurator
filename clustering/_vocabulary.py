"""Interpret full phrases before individual detector tokens."""
import re
from . import _geometry as geometry
from ._settings import MODE

GARMENTS={"shirt","jacket","coat","suit"}
AUXILIARY={"skin_candidate","garment_guard","building_part","ambiguous"}
BACKGROUND={"sky","cloud","mountain","grass","water","sea","lake","building","wall"}
ALIASES = {
    "man": "person", "woman": "person", "girl": "person", "boy": "person", "child": "person",
    "people": "person", "men": "person", "women": "person", "human": "person",
    "clothing": "shirt", "clothes": "shirt", "dress": "shirt", "rooftop": "roof",
}
KNOWN = GARMENTS | geometry.ANIMALS | BACKGROUND | {"person","face","window","house","roof","skyscraper"}


def terms(text):
    if MODE.get()=="fixed":
        return set(re.findall(r"[a-z]+",text.lower()))
    # Map only tokens consumed by existing rules. Keep the detector's actual text unchanged.
    out=set()
    for word in re.findall(r"[a-z]+",text.lower()):
        if word.endswith("s") and word[:-1] in KNOWN:
            word=word[:-1]
        out.add(ALIASES.get(word, word))
    return out


def semantics(raw,roles):
    label=re.sub(r"\s*-\s*","-"," ".join(raw.lower().split()))
    singles=terms(label)
    rem=label
    found=[]
    for short,role in sorted(roles.items(),key=lambda r:-len(r[0])):
        rem,count=re.subn(r"(?<![a-z])"+re.escape(short)+r"(?![a-z])"," ",rem)
        if count:
            found.append(role)
    atoms=terms(rem)
    # Whole-building and water names in the expanded vocabulary can be
    # emitted alongside their legacy synonyms. They are one semantic role.
    if "building" in found:
        atoms-={"building","house"}
    if "water" in found:
        atoms.discard("water")
    for predicate,role in ((atoms&GARMENTS,"garment"),("person" in atoms,"person"),("face" in atoms,"face"),
                           ("hair" in atoms,"hair"),(atoms&geometry.ANIMALS,"animal"),(atoms&BACKGROUND,"background")):
        if predicate:
            found.append(role)
    roles_present=set(found)
    kind=next(iter(roles_present)) if len(roles_present)==1 else "ambiguous" if roles_present else "other"
    # Keep old literal words for original concepts. Recognized new full terms
    # supply aliases for the pre-existing route, including its person veto.
    if kind in ("skin_candidate","garment_guard","garment") and roles.get(label):
        singles={"person"} if kind=="skin_candidate" else {"shirt"}
    if kind=="building":
        if MODE.get()!="fixed":
            singles.add("building")
        elif "skyscraper" in singles:
            singles={"building"}
    if kind=="water" and singles&{"sea","lake"}:
        singles={"water"}
    if roles_present&{"skin_candidate","garment_guard"}:
        singles.add("person")
    return kind,sorted(singles)
