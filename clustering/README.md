# Semantic Clustering：content 語意分群修正（選用）

StyleGallery 原本依特徵分群，同一群可能混合臉、頭髮和衣服。Semantic Clustering 在配對前修正 content 的 64 × 64 群圖，讓各群更接近實際物件。
只改 content 的分群；gallery 的分群、matching score、attention 和風格轉換都不變。

**預設關閉**，設定環境變數 `SEMANTIC_CLUSTERING=1` 才會啟用。關閉時不會載入額外的模型，行為與原本相同。

## 方法

1. 保留原版分群作為起點。
2. 用 Grounding DINO 依 41 個常見詞（人、臉、頭髮、衣服、動物、建物、天空等）找出物件框。
3. 用 SAM（ViT-B）切出各框的區域，濾掉品質差、重複或互相衝突的結果，再寫回群圖成為新的群。
4. 有主要人物卻沒有衣物，或有天空卻沒有建物時，用擴充詞彙補查一次。
5. 原分群已完整保留動物，或畫面是單純天空時，維持原分群。

| 檔案 | 內容 |
|---|---|
| `__init__.py` | 公開介面：`refine_content`、`refine_mask`、`release_models` |
| `weights.py`、`checkpoints.json` | 下載權重並核對 SHA-256 |
| `_engine.py` | 偵測、分割與整體流程 |
| `_policy.py`、`_animals.py`、`_buildings.py`、`_geometry.py`、`_masks.py` | 篩選與寫回規則 |
| `_settings.py`、`_vocabulary.py` | 固定參數與詞彙 |
| `requirements.txt` | 官方 Segment Anything（固定 commit） |

## 安裝

只有啟用時才需要以下安裝；維持預設關閉時，依[主 README](../README.md) 安裝即可。權重約 1.06 GB，在 repo 根目錄執行：

```bash
pip install -r clustering/requirements.txt  # 官方 Segment Anything
python -m clustering.weights          # 下載並核對
python -m clustering.weights --check  # 只核對
```

| 模型 | 來源 |
|---|---|
| Grounding DINO Tiny | [IDEA-Research/grounding-dino-tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) |
| SAM ViT-B | [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything) |

權重存放在 `pretrained_models/clustering/`（不進 Git）。已有權重時，可用 `STYLEGALLERY_DINO`（資料夾）和 `STYLEGALLERY_SAM`（`.pth` 檔）指定位置。推論時不會連網。

## 使用

在原本的指令前加上 `SEMANTIC_CLUSTERING=1`，其他參數不變。log 出現 `[Semantic Clustering] groups ...` 代表已啟用。

```bash
# 原版 StyleGallery
SEMANTIC_CLUSTERING=1 python experiments/run_match_test.py \
  --content_image content/0013.png --style_images style/VanGogh/VanGogh00[1-3].png --output_folder outputs/clustering_sg

# Global Fallback
SEMANTIC_CLUSTERING=1 python experiments/run_match_test.py \
  --content_image content/0013.png --style_images style/VanGogh/VanGogh00[1-3].png --output_folder outputs/clustering_fb \
  --fb_tau 0.35 --fb_mode global
```

在自己的程式中使用時，於配對前呼叫：

```python
from clustering import refine_content
content_dict = refine_content(content_dict, content_image_path, device=self.device)
```

## 注意事項

- 使用 `--content_mask_path` 或原版 `use_sam` 時，即使設為 1 也會略過此步驟，避免覆寫指定的遮罩。
- `processed_data/` 快取的是原版分群，修正後的分群每次在記憶體中重新計算，所以切換開關時不必清快取。
- 群變小後配對分數會改變，觸發 Fallback 的區域也可能不同。效果因圖而異，不保證都比原版好。
- 兩個模型常駐約 1 GB VRAM。群數變多也會拉長風格轉換時間。
- 不同 GPU 或套件版本下，邊界可能有極小差異。
