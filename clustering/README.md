# Semantic Clustering｜content 語意分群修正

StyleGallery 原本依特徵分群，同一群可能混合臉、頭髮和衣服。Semantic Clustering 在配對前修正 content 的 64 × 64 群圖，讓各群更接近實際物件。
只修正 content 的分群，沿用原本的 gallery 分群、配對與風格轉換流程。

**預設關閉**，由環境變數 `SEMANTIC_CLUSTERING` 選擇版本。關閉時不會載入額外的模型，行為與原本相同。

| 設定 | 版本 | 偵測詞來源 | 額外權重 |
|---|---|---|---|
| 不設或 `0` | 關閉 | — | — |
| `1` 或 `vlm` | VLM 版（主方法） | Qwen3-VL 依每張內容圖產生 | 約 5.33 GB |
| `fixed` | 固定詞表版（比較用） | 41 個常見詞，補查時擴充為 57 或 65 個 | 約 1.06 GB |

兩版共用偵測、分割、篩選和寫回的程式，都包含至多一次的補查。

## 方法

以下為 VLM 版。固定詞表版的差異列在最後。

1. 保留原版分群作為起點。
2. 讓 Qwen3-VL-2B-Instruct 讀取整張原圖，列出可見的物件、部位及背景。清理格式並去重後，用句點分隔送給 Grounding DINO 找框。
3. 用 SAM（ViT-B）切出各框的區域，濾掉品質差、重複或互相衝突的結果，再寫回群圖成為新的群。
4. 沿用原本的觸發條件。缺衣物或建築時，讓同一個模型再看完整原圖，針對該類別補詞。需檢查動物保護時改問動物。每張至多補查一次，只合併該圖兩次動態產生的詞。空答不套用任何預設詞。
5. 將單複數和常見別名對應到原有的部位與動物判斷規則。新物件也可參與一般遮罩篩選。只有偵測到天空且沒有雲以外的其他物件時，才套用原本的天空處理。

推論設定與組內 [Generator 的 caption.py](../generator/caption.py) 一致，使用相同模型、BF16、chat template、greedy decoding 及 32 個新 token 上限。本模組可獨立執行，直接讀取整張內容圖。提示詞截斷時捨棄最後一個可能不完整的詞。無有效提示或無偵測框時保留原群圖。

**固定詞表版**：第 2 步直接使用 `_settings.py` 的 41 個詞，不載入 Qwen。第 4 步缺衣物或建築時加入部位與衣物詞（57 個），檢查動物時再加入其他詞（65 個）。不做第 5 步的單複數和別名對應；只要偵測到天空，且沒有建築、人或動物，就套用天空處理。

| 檔案 | 內容 |
|---|---|
| `__init__.py` | 公開介面：`refine_content`、`refine_mask`、`release_models`、`mode_from_env` |
| `weights.py`、`checkpoints.json` | 下載權重並核對 SHA-256 |
| `_engine.py` | 偵測、分割與整體流程 |
| `_policy.py`、`_animals.py`、`_buildings.py`、`_geometry.py`、`_masks.py` | 篩選與寫回規則 |
| `_prompts.py` | Qwen 產詞、補問與文字清理（VLM 版） |
| `_settings.py`、`_vocabulary.py` | 篩選參數、固定詞表，以及既有部位的別名判斷。VLM 版的別名只用來解讀框，不送入提示詞 |
| `requirements.txt` | 官方 Segment Anything（固定 commit） |

## 安裝

先依[主 README](../README.md) 安裝主程式。啟用分群時需另備約 5.33 GB 權重，在 repo 根目錄執行

```bash
pip install -r clustering/requirements.txt  # 官方 Segment Anything
python -m clustering.weights          # 下載並核對
python -m clustering.weights --check  # 只核對
python -m clustering.weights --fixed  # 只用固定詞表版時，略過 Qwen
```

| 模型 | 來源 |
|---|---|
| Qwen3-VL-2B-Instruct | [Qwen 官方快照](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) |
| Grounding DINO Tiny | [IDEA-Research/grounding-dino-tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) |
| SAM ViT-B | [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything) |

Qwen 使用 Hugging Face 本機快取，其餘權重預設放在 `pretrained_models/clustering/`。已有權重可用 `STYLEGALLERY_QWEN`（完整快照目錄）、`STYLEGALLERY_DINO`（資料夾）和 `STYLEGALLERY_SAM`（`.pth` 檔）指定。推論全程離線。

## 使用

在原本的指令前加上 `SEMANTIC_CLUSTERING=1`，其他參數不變。要用固定詞表版則改成 `SEMANTIC_CLUSTERING=fixed`。log 出現 `[Semantic Clustering] groups ...` 代表已啟用。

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

只看分群時，可直接傳入原圖路徑和原始分群結果 `original_mask`（64 × 64 的整數 NumPy 陣列或 PyTorch 張量）。直接呼叫 `refine_mask` 或 `refine_content` 不會讀環境變數，預設為 VLM 版，傳入 `mode="fixed"` 則用固定詞表版。

```python
from clustering import refine_mask

mask, info = refine_mask("content/0013.png", original_mask, return_info=True)
for item in info["vocabulary"]:
    print(item["target"], item["words"])
print(info["groups_before"], info["groups_after"], info["decision"])
```

## 注意事項

- 使用 `--content_mask_path` 或原版 `use_sam` 時，即使啟用也會略過此步驟，避免覆寫指定的遮罩。
- `processed_data/` 快取的是原版分群，修正後的分群每次在記憶體中重新計算，所以切換開關時不必清快取。
- 群變小後配對分數會改變，觸發 Fallback 的區域也可能不同。效果因圖而異，不保證都比原版好。
- Grounding DINO 與 SAM 可重用。Qwen 每張載入一次，補問時重用，分群結束即釋放。BF16 權重約 4.26 GB，實際記憶體需求另含模型中間結果。
- 產生的詞有機會包含顏色、重複概念或誤認的物件。請對照 `details.json` 中的原文、實際提示及保留框。新物件可以通過一般遮罩篩選，但只有能判定角色的框才會觸發既有部位專屬規則。
- 不同裝置或套件版本可能產生不同提示詞，進而改變分群結果。
