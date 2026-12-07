# Painterly harmonization — quantitative summary

## Metrics

| metric | definition | better |
|---|---|---|
| **match** | similarity of the object cluster to its best style region (0.25·Transformer cos + 1.0·DINOv2 cos + 0.125·circle IoU); background clusters self-match their own painting (> 1) | higher = the gallery has a real counterpart |
| **obj_lpips** | LPIPS-VGG between the harmonized image and the input composite, averaged inside the object mask | **lower** = object identity / shape kept (0 = untouched) |
| **obj_gram** | VGG16 Gram-matrix distance (relu1–4) between the object region and the whole background painting | **lower** = object rendered in the painting's style (composite value = how photographic it started) |

The two pull against each other: doing nothing gives obj_lpips 0 but a high obj_gram; erasing the object into the background gives a low obj_gram but a high obj_lpips. A good variant lowers obj_gram a lot while keeping obj_lpips moderate (~0.2–0.35).

Variants: `c0.26` original method (content weight 0.26 everywhere) · `c0.18` weaker content weight everywhere · `obj0.30` / `obj0.40` content weight 0.30 / 0.40 inside the object mask, 0.18 elsewhere · `FB` = + fallback: clusters with match < 0.35 use the whole-gallery (global) style loss instead of the matched region.

## Table 1 — per composite (obj_lpips ↓ / obj_gram ↓)

| composite | object → matched region | match | composite gram | c0.26 | c0.18 | obj0.30 | obj0.40 |
|---|---|---|---|---|---|---|---|
| apple_VG003 | VanGogh012 | 0.74 | 24.3 | 0.16 / 19.6 | 0.26 / 16.3 | 0.16 / 18.9 | 0.14 / 21.1 |
| plant_MO005 | Monet002 | 0.73 | 20.2 | 0.36 / 5.9 | 0.54 / 3.2 | 0.36 / 6.3 | 0.26 / 8.3 |
| apple_PR004 | P004 | 0.65 | 33.0 | 0.60 / 18.0 | 0.70 / 18.5 | 0.27 / 21.8 | 0.15 / 26.9 |
| plant_FV002 | F002 | 0.65 | 11.8 | 0.33 / 4.6 | 0.43 / 3.6 | 0.32 / 4.2 | 0.21 / 6.9 |
| kettle_CB004 | C004 | 0.60 | 16.3 | 0.39 / 6.3 | 0.59 / 6.2 | 0.35 / 6.9 | 0.21 / 8.3 |
| plant_WC004 | WC004 | 0.52 | 10.5 | 0.21 / 4.1 | 0.38 / 1.8 | 0.21 / 4.1 | 0.17 / 6.2 |
| chicken_INK003 | IWP005 | 0.47 | 11.2 | 0.31 / 4.0 | 0.45 / 2.7 | 0.33 / 3.6 | 0.25 / 4.7 |
| chicken_CN007 | CN010 | 0.44 | 11.0 | 0.31 / 5.2 | 0.48 / 3.5 | 0.32 / 4.7 | 0.25 / 6.3 |
| apple_EM001 | E001 | 0.36 | 10.0 | 0.39 / 3.4 | 0.53 / 2.1 | 0.40 / 3.3 | 0.21 / 5.5 |
| kettle_SA003 | SA003 | 0.33 | 9.5 | 0.44 / 3.2 | 0.56 / 3.7 | 0.47 / 3.3 | 0.29 / 4.1 |
| chicken_OP008 | OP008 | 0.33 | 10.6 | 0.44 / 9.4 | 0.74 / 13.0 | 0.49 / 10.7 | 0.29 / 8.6 |
| chicken_MO011 | Monet011 | 0.32 | 12.7 | 0.64 / 2.7 | 0.78 / 1.8 | 0.75 / 2.4 | 0.28 / 6.1 |
| kettle_R004 | Romanticism004 | 0.31 | 22.0 | 0.54 / 2.4 | 0.65 / 3.1 | 0.49 / 3.7 | 0.36 / 5.1 |
| chicken_AS009 | AS009 | 0.31 | 22.9 | 0.22 / 13.5 | 0.58 / 7.8 | 0.24 / 13.3 | 0.21 / 14.0 |
| kettle_SK008 | S008 | 0.25 | 10.4 | 0.30 / 2.7 | 0.48 / 2.3 | 0.33 / 2.2 | 0.23 / 2.6 |

## Table 2 — mean by match score (obj_lpips ↓ / obj_gram ↓)

| group | n | c0.26 | c0.18 | obj0.30 | obj0.40 |
|---|---|---|---|---|---|
| match ≥ 0.44 (real counterpart) | 8 | 0.335 / 8.48 | 0.477 / 6.95 | 0.290 / 8.81 | 0.205 / 11.09 |
| match < 0.37 (forced match) | 7 | 0.424 / 5.34 | 0.615 / 4.83 | 0.452 / 5.56 | 0.266 / 6.57 |
| all | 15 | 0.376 / 7.02 | 0.542 / 5.96 | 0.366 / 7.29 | 0.234 / 8.98 |

## Table 3 — fallback off vs on (only the 6 composites where a cluster scored < 0.35)

| composite | match | c0.26 → FB c0.26 | obj0.30 → FB obj0.30 | obj0.40 → FB obj0.40 |
|---|---|---|---|---|
| kettle_SA003 | 0.33 | 0.44→0.25 / 3.2→4.5 | 0.47→0.30 / 3.3→3.7 | 0.29→0.21 / 4.1→4.5 |
| chicken_OP008 | 0.33 | 0.44→0.28 / 9.4→7.0 | 0.49→0.31 / 10.7→7.6 | 0.29→0.26 / 8.6→8.2 |
| chicken_MO011 | 0.32 | 0.64→0.27 / 2.7→7.5 | 0.75→0.30 / 2.4→6.7 | 0.28→0.28 / 6.1→7.3 |
| kettle_R004 | 0.31 | 0.54→0.84 / 2.4→3.0 | 0.49→0.42 / 3.7→4.5 | 0.36→0.35 / 5.1→5.1 |
| chicken_AS009 | 0.31 | 0.22→0.21 / 13.5→14.8 | 0.24→0.22 / 13.3→13.9 | 0.21→0.20 / 14.0→16.3 |
| kettle_SK008 | 0.25 | 0.30→0.28 / 2.7→2.7 | 0.33→0.29 / 2.2→2.4 | 0.23→0.21 / 2.6→2.8 |
| **mean Δ (FB − no FB)** | | Δ -0.074 / +0.94  (lpips↓ 5/6, gram↓ 1/6) | Δ -0.155 / +0.53  (lpips↓ 6/6, gram↓ 1/6) | Δ -0.024 / +0.62  (lpips↓ 6/6, gram↓ 1/6) |

Δ < 0 is better for both numbers. Run-to-run noise (same settings, different run) was about ±0.05 obj_lpips.

