# StyleCurator: Filling Missing References in Semantic Style Transfer

## 簡介

StyleGallery 會把內容圖分成幾個區域，再從一組風格圖（風格庫）中，替每個區域找最像的參考。
但分群可能把臉和西裝混在一起；風格庫裡沒有合適的參考時，它也一定會選一個，例如把臉畫成樹葉的紋理。
StyleCurator 改善分群、找出缺少參考的區域，再替它們補上參考，全程不需要訓練。

## 方法

![StyleCurator 架構](docs/figures/stylecurator_overview.png)

1. **分群細化**：用 Qwen3-VL、Grounding DINO 和 SAM，把混在一起的物件分開。
2. **找出缺少的參考**：配對分數低於 0.35 的區域，視為風格庫裡沒有合適的參考。
3. **補上參考**：從 WikiArt 檢索一張畫，或用 SDXL 生成一張同風格的圖。補不到時改用整個風格庫的風格（Fallback）。

完整方法是**分群細化 + 生成**。

## 結果

![結果比較](docs/figures/stylecurator_results.jpg)

風格庫裡沒有臉或貓時，StyleGallery 會套用不相關的紋理或顏色，我們的方法能保留五官，並維持風格庫的色調。檢索和生成的結果都包含分群細化。

## 安裝

測試環境：Ubuntu、Python 3.10、PyTorch 2.6.0、RTX 3090 / 4090。以下指令都在 repo 根目錄執行。

```bash
conda create -n StyleGallery python=3.10
conda activate StyleGallery
pip install -r requirements_min.txt

# 基本模型（約 7 GB）
hf download stable-diffusion-v1-5/stable-diffusion-v1-5 \
  --local-dir pretrained_models/runwayml_stable-diffusion-v1-5 \
  --exclude "*.ckpt" "v1-5-*" "*.bin" "*fp16*" "*non_ema*"
hf download facebook/dinov2-base --local-dir pretrained_models/facebook/dinov2-base
git clone https://github.com/DepthAnything/Depth-Anything-V2 pretrained_models/dpv2
hf download depth-anything/Depth-Anything-V2-Large depth_anything_v2_vitl.pth \
  --local-dir pretrained_models/dpv2/ckpts
```

各模組需要的其他模型和資料，請見[分群細化](clustering/README.md)、[檢索](experiments/rag/README.md)和[生成](generator/README.md)的說明。

## 使用

```bash
export CUDA_VISIBLE_DEVICES=0

# 完整方法：分群細化 + 生成
SEMANTIC_CLUSTERING=1 python -m generator.run \
  --content_image content/0007.png --style_images style/WaterColor/*.png \
  --output_folder outputs/full

# 原版 StyleGallery
python experiments/run_match_test.py \
  --content_image content/0007.png --style_images style/WaterColor/*.png \
  --output_folder outputs/original

# 只用 Fallback
python experiments/run_match_test.py --fb_tau 0.35 --fb_mode global \
  --content_image content/0007.png --style_images style/WaterColor/*.png \
  --output_folder outputs/fallback

# 檢索：jobs.txt 每行是「名稱 內容圖 風格圖...」，最後的 0 是 GPU 編號
echo "man_watercolor content/0007.png style/WaterColor/*.png" > jobs.txt
bash experiments/run_rag.sh jobs.txt outputs/retrieval 0
```

- **分群細化**可以搭配以上任何一種方法：在指令前加 `SEMANTIC_CLUSTERING=1`。設成 `fixed` 則改用固定詞表，不加就是關閉。
- **輸出**：`result.png` 是結果圖，`matches.json` 記錄每個區域配到的參考和分數。檢索的結果在 `outputs/retrieval/rag/<名稱>/`。
- **內容與風格的比重**：用 `--c_ratio` 調整（預設 0.26），越大越接近原圖。檢索的腳本使用預設值。

## 程式結構

| 路徑 | 內容 |
|---|---|
| `pipeline.py`、`basic_module.py`、`utils.py` | StyleGallery 主程式 |
| `clustering/` | 分群細化 |
| `generator/` | 生成參考圖 |
| `experiments/run_rag.sh`、`experiments/rag/` | 檢索參考圖 |
| `experiments/run_match_test.py`、`experiments/fallback_pipeline.py` | 原版與 Fallback |
| `experiments/` 其他檔案 | 早期實驗與評估，包括把物件融入畫作的 harmonization（`run_harmony_all.sh`） |
| `content/`、`style/` | 內容圖與風格庫 |

## Credits

本專案改自 [StyleGallery](https://github.com/iiiiiiiword/StyleGallery)（CVPR 2026，MIT License），原作者的說明在 [docs/README_upstream.md](docs/README_upstream.md)。
使用的模型與資料：Stable Diffusion 1.5、DINOv2、Depth-Anything V2、Qwen3-VL、Grounding DINO、Segment Anything、CLIP、SDXL、IP-Adapter（InstantStyle）、ControlNet、WikiArt。
