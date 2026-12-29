"""Detection from VLM phrases or the fixed 41 terms, with at most one targeted follow-up."""
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from ._settings import MODE, RULES, SETTINGS, ROLE_ALIASES, VOCAB
from ._prompts import vocabulary
from ._animals import box_gate
from ._buildings import branch
from ._geometry import EMPTY, scene
from ._masks import reduce_boxes
from ._policy import View, decide, kind
from ._vocabulary import AUXILIARY, semantics, terms


class Engine:
    def __init__(self, dino, sam, device):
        processor = AutoProcessor.from_pretrained(str(dino), local_files_only=True)
        detector, info = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(dino), local_files_only=True, use_safetensors=True, output_loading_info=True
        )
        if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
            raise ValueError(f"Incomplete Grounding DINO checkpoint: {info}")
        self.dino = detector.to(device=device, dtype=torch.float32).eval()
        processor.image_processor.size = dict(processor.image_processor.size, shortest_edge=800)
        self.processors = {800: processor}
        segmenter = sam_model_registry["vit_b"]()
        segmenter.load_state_dict(torch.load(sam, map_location="cpu", weights_only=True))
        self.sam = {1024: SamPredictor(segmenter.to(device=device, dtype=torch.float32).eval())}
        self.roles = {word: role for role, values in ROLE_ALIASES.items() for word in values}

    @torch.inference_mode()
    def encode(self,image,size):
        model=self.sam[size]
        model.set_image(np.asarray(image))
        assert model.input_size==(size,size) and model.original_size==(512,512)
        assert tuple(model.features.shape[-2:])==(size//16,)*2,model.features.shape
        return model.features,model.input_size,model.original_size

    @torch.inference_mode()
    def _sam_decode(self,state,size,entries):
        from segment_anything.utils.amg import calculate_stability_score

        model=self.sam[size]
        model.features,model.input_size,model.original_size=state
        model.is_image_set=True
        boxes=np.array([r[1] for r in entries],np.float32)
        rescaled=model.transform.apply_boxes(boxes,model.original_size)
        assert np.allclose(rescaled,boxes*size/512.,atol=.0001)
        prompt_points=entries[0][2]
        coords=labels=None
        if prompt_points is not None:
            assert len(entries)==1
            coords=torch.from_numpy(model.transform.apply_coords(np.array([prompt_points],np.float32),model.original_size))
            assert np.allclose(coords.numpy(),np.array([prompt_points])*size/512.,atol=.0001)
            coords=coords.to(model.device)
            labels=torch.tensor([[1,0]],dtype=torch.int,device=model.device)
        logit,scores,coarse=model.predict_torch(coords,labels,boxes=torch.from_numpy(rescaled).to(model.device),
                                               multimask_output=True,return_logits=True)
        assert logit.shape==(len(entries),3,512,512)
        assert coarse.shape==(len(entries),3,size//4,size//4),coarse.shape
        stable=calculate_stability_score(logit,model.model.mask_threshold,RULES["stability_offset"]).nan_to_num(0)
        binary=(logit>model.model.mask_threshold).cpu().numpy().reshape(-1,512,512)
        # Preserve the original decoder's native binary packing before cell-center sampling.
        bits=np.packbits(binary.reshape(-1,512*512),axis=1)
        rows=binary[:,4::8,4::8].copy()
        recipes=[(float(p),float(s),i,j) for (i,_,_),ps,ss in zip(entries,scores.tolist(),stable.tolist())
                 for j,(p,s) in enumerate(zip(ps,ss))]
        return rows,recipes,bits

    def batches(self,words):
        tokenizer=self.processors[800].tokenizer
        limit=self.dino.config.max_text_len
        grouped=[]
        batch=[]
        for term in words:
            full=". ".join([*batch,term])+"."
            if len(tokenizer(full)["input_ids"])>limit:
                if not batch:
                    raise ValueError(f"Single phrase too long: {term}")
                grouped.append(". ".join(batch)+".")
                batch=[]
            batch.append(term)
        if batch:
            grouped.append(". ".join(batch)+".")
        assert all(len(tokenizer(p)["input_ids"])<=limit for p in grouped)
        return grouped

    @torch.inference_mode()
    def detect(self,image,size,prompts):
        processor=self.processors[size]
        boxes=[]
        for batch,prompt in enumerate(prompts):
            tensor=processor(images=image,text=prompt,return_tensors="pt").to(self.dino.device)
            shape=list(tensor["pixel_values"].shape)
            tokens=int(tensor["input_ids"].shape[-1])
            assert shape==[1,3,size,size] and tokens<=self.dino.config.max_text_len
            before=perf_counter()
            results=processor.post_process_grounded_object_detection(
                self.dino(**tensor),input_ids=tensor["input_ids"],threshold=RULES["grounding_box_threshold"],
                text_threshold=RULES["grounding_text_threshold"],target_sizes=[image.size[::-1]])[0]
            for raw,b,s in zip(results["text_labels"],results["boxes"].tolist(),results["scores"].tolist()):
                # A targeted question is not evidence of the returned object's role.
                # For example, a building follow-up on a landscape may return "tree".
                # The first fixed-term pass reads the 41 terms literally, without the aliases.
                literal=MODE.get()=="fixed" and self.vocab_key=="V0"
                kind,aliases=semantics(raw,{} if literal else self.roles)
                if literal:
                    aliases=sorted(terms(raw))
                valid=bool(np.isfinite(b).all())
                boxes.append(dict(ordinal=len(boxes),term=raw,role=kind,semantic_tokens=aliases,
                                  score=float(s),raw_box=b if valid else None,box=np.clip(b,0,512).tolist() if valid else None,
                                  prompt_batch=batch))
            self.prompt_log.append(dict(text=prompt,tokens=tokens,tensor_shape=shape,forward_and_decode_seconds=perf_counter()-before))
        kept=reduce_boxes(boxes,RULES)
        return boxes,kept,[1,3,size,size]

    def locate(self,image,size,words):
        boxes,kept,shape=self.detect(image,size,self.batches(words))
        self.boxes,self.kept=boxes,kept
        return boxes,kept,shape

    def decode(self,state,size,entries):
        rows,recipes,bits=self._sam_decode(state,size,entries)
        writeable=rows.copy()
        for i,(row,(iou,stability,prompt,variant)) in enumerate(zip(rows,recipes)):
            if prompt>=len(self.kept):
                continue
            box=self.kept[prompt]
            n=int(row.sum())
            quality=iou>=RULES["sam_iou"] and stability>=RULES["stability"] and RULES["min_area"]<=n<=RULES["max_area"]
            evidence_only=self.vocab_key!="V0" and box["role"] in AUXILIARY
            self.mask_log.append((row,dict(box=box["ordinal"],prompt=prompt,multimask=variant,role=box["role"],
                                          iou=iou,stability=stability,area=n,quality=quality,evidence_only=evidence_only)))
            if evidence_only:
                writeable[i]=False
        return writeable,recipes,bits

    def reset(self,key):
        self.vocab_key=key
        self.prompt_log=[]
        self.mask_log=[]
        self.sam[1024].reset_image()

    def outcome(self):
        grids=np.asarray([a for a,_ in self.mask_log],dtype=bool).reshape(-1,64,64)
        return grids,dict(vocab=self.vocab_key,prompt_batches=self.prompt_log,raw_boxes=self.boxes,
                          kept=[b["ordinal"] for b in self.kept],masks=[r for _,r in self.mask_log])

    def _view(self):
        masks, audit = self.outcome()
        return View(audit, masks)

    def _additional(self, tile, version, words):
        self.reset(version)
        self.locate(tile, 800, words)
        # The animal check uses boxes only. No new mask can overwrite the original animal.
        if version == "V1":
            prompts = [(i, b["box"], None) for i, b in enumerate(self.kept)
                       if kind(b) in ("garment", "building") or b["role"] == "skin_candidate"]
            if prompts:
                state = self.encode(tile, 1024)
                for i in range(0, len(prompts), 4):
                    self.decode(state, 1024, prompts[i:i+4])
        return self._view()

    def _base(self, tile, original, words):
        self.reset("V0")
        boxes, kept, _ = self.locate(tile, 800, words)
        if not kept and MODE.get() != "fixed":
            return original.copy(), "no_boxes" if words else "empty_vocabulary"
        pure, clouds = scene(kept)
        if pure and not clouds:
            return original.copy(), "sky"
        if box_gate(original, kept)["skip"]:
            return original.copy(), "animal"

        state = None

        def decode(entries):
            nonlocal state
            if state is None:
                state = self.encode(tile, 1024)
            masks, recipes, _ = self.decode(state, 1024, entries)
            return masks, recipes

        def request(box, points, index):
            return decode([(index, box, points)])

        items = [(i, b["box"], None) for i, b in enumerate(kept)
                 if not pure or b["ordinal"] in clouds]
        stride = SETTINGS["C3"]["batch_size"]
        chunks = [decode(items[i:i+stride]) for i in range(0, len(items), stride)]
        masks = np.concatenate([x for x, _ in chunks]) if chunks else EMPTY
        recipes = [r for _, group in chunks for r in group]
        labels, _ = branch(original, boxes, kept, masks, recipes, request)
        return labels, "normal"

    @torch.inference_mode()
    def run(self, image, original, mode="vlm"):
        tile = image.resize((512, 512), Image.Resampling.BICUBIC)
        token = MODE.set(mode)
        try:
            if mode == "fixed":
                base, route = self._base(tile, original, VOCAB["V0"])
                labels, reason, lookup = decide(original, base, self._view(),
                                                lambda version, target: self._additional(tile, version, VOCAB[version]))
                return labels, dict(first_pass=route, extra_search=lookup, decision=reason, vocabulary=[])
            with vocabulary(self.dino.device) as vlm:
                words = vlm.generate(image, "content")
                base, route = self._base(tile, original, words)
                first = self._view()
                searches = [self._report(first)]

                def follow_up(version, target):
                    extra = vlm.generate(image, target)
                    # Only the image's own phrases can enter either search.
                    combined = list(dict.fromkeys(words + extra))
                    if not extra:
                        return View({"raw_boxes": [], "kept": [], "masks": []}, EMPTY)
                    view = self._additional(tile, version, combined)
                    searches.append(self._report(view))
                    return view

                labels, reason, lookup = decide(original, base, first, follow_up)
                return labels, dict(first_pass=route, extra_search=lookup, decision=reason,
                                    vocabulary=vlm.history, qwen_load_seconds=vlm.load_seconds,
                                    searches=searches)
        finally:
            MODE.reset(token)
            self.sam[1024].reset_image()
            self.mask_log = []

    @staticmethod
    def _report(view):
        return dict(prompts=view.audit["prompt_batches"],
                    kept=[dict(term=b["term"], role=b["role"], score=b["score"], box=b["box"])
                          for b in view.boxes()],
                    masks=view.audit["masks"])
