"""Fixed inference parameters. No image names or evaluation targets."""
from contextvars import ContextVar

import numpy as np

# "vlm": Qwen3-VL names the image content. "fixed": the 41-term list below, extended for the follow-up search.
# Engine.run sets it for one image. The rules that differ between the two modes read it.
MODE = ContextVar("clustering_mode", default="vlm")

RULES = {"threads":8,"seed":42,"inversion_steps":15,"grid":64,"resolution":512,"point_grid":16,
         "point_batch":16,"grounding_box_threshold":.35,"grounding_text_threshold":.25,"box_dedup":.85,
         "max_boxes":12,"sam_iou":.8,"stability":.9,"stability_offset":1.,"min_area":12,"max_area":3481,
         "mask_dedup":.85,"original_equivalent":.9,"original_large":32,"merge_original_cover":.9,
         "max_selected":6,"nested_overlap":.9,"nested_max_ratio":.8,"overlap":.2,
         "foreground_iou":.6,"face_iou":.8,"coat_iou":.6,"regression_drop":.05,"background_drop":.1,
         "locator_recall":.7,"locator_area":3.}

SETTINGS = {'C3': {'batch_size': 4},
 'G2': {'bbox_iou': 0.8,
        'box_filled': 0.35,
        'component_fraction': 0.9,
        'confidence': 0.45,
        'group_inside': 0.95,
        'negative_words': ['person',
                           'face',
                           'hair',
                           'shirt',
                           'jacket',
                           'coat',
                           'suit',
                           'building',
                           'house',
                           'wall',
                           'roof',
                           'window']}}

POLICY = {'area_cells': [12, 3481],
 'contamination_max': 0.05,
 'parent_coverage_min': 0.8,
 'person_area_min': 0.1}

# Recognition aliases for detector output only. Never appended to a prompt.
ROLE_ALIASES = {'animal': ['giraffe'],
 'building': ['skyscraper'],
 'building_part': ['balcony'],
 'garment': ['tank top',
             'camisole',
             'sleeveless top',
             't-shirt',
             'blouse',
             'sweater',
             'blazer',
             'hoodie'],
 'garment_guard': ['sleeve'],
 'object': ['vase', 'boat', 'ship'],
 'skin_candidate': ['neck',
                    'ear',
                    'bare shoulder',
                    'upper arm',
                    'forearm',
                    'hand',
                    'exposed skin'],
 'water': ['sea', 'lake']}


# Fixed-term mode only: V0 is the first pass, V1 the clothing/building follow-up, V2 the animal check.
WORDS = ("person. face. hair. shirt. jacket. coat. suit. dog. cat. bird. bear. elephant. horse. cow. deer. "
         "fruit. apple. bottle. kettle. cup. bowl. backpack. umbrella. chair. potted plant. plant. flower. "
         "tree. bush. building. house. bridge. roof. wall. window. sky. cloud. mountain. water. grass. shadow.")
PORTRAIT = ['neck', 'ear', 'bare shoulder', 'upper arm', 'forearm', 'hand', 'exposed skin', 'tank top',
 'camisole', 'sleeveless top', 't-shirt', 'blouse', 'sweater', 'blazer', 'hoodie', 'sleeve']
GENERAL = ['giraffe', 'vase', 'boat', 'ship', 'sea', 'lake', 'skyscraper', 'balcony']
BASE = WORDS.rstrip(".").split(". ")
VOCAB = {"V0": BASE, "V1": BASE + PORTRAIT, "V2": BASE + PORTRAIT + GENERAL}


def canonical(labels):
    _,first,inv=np.unique(labels,return_index=True,return_inverse=True)
    return np.argsort(np.argsort(first))[inv].reshape(labels.shape)
