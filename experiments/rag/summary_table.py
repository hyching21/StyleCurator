"""All RAG / colour variants in one table (group means from each root's rag_table.md, written by eval_rag.py).
Usage: python experiments/rag/summary_table.py [out.md]"""
import sys

COLS = [("原版", "outputs/rag/bench", "base"), ("fallback", "outputs/rag/bench", "fallback"),
        ("RAG", "outputs/rag/bench", "full"), ("RAG + 調色", "outputs/rag/bench_recolor", "full"),
        ("RAG 先篩風格", "outputs/rag/bench_stylefirst", "full"),
        ("RAG + 調色 + Gram 門檻", "outputs/rag/bench_recolor_gate", "full"),
        ("fallback + 顏色分離", "outputs/rag/bench_colorsep", "full"), ("oracle（4 組）", "outputs/rag/bench", "oracle")]
M = [("content_lpips", "整張圖跟內容圖差多少", "↓", 0), ("content_ssim", "整張圖結構保留多少", "↑", 1),
     ("reg_lpips", "低分區域的內容保留", "↓", 4), ("reg_src_dist", "低分區域跟錯誤來源差多遠（Lab 色彩距離）", "↑", 6),
     ("style_gram", "整張圖跟原圖庫的畫風距離", "↓", 2), ("reg_gram", "低分區域跟原圖庫的畫風距離", "↓", 5),
     ("palette_dist", "整張圖跟原圖庫的色調距離", "↓", 3)]


def rows(root, g):
    d = {}
    for l in open(f"{root}/rag_table.md"):
        x = [s.strip() for s in l.strip().strip("|").split("|")]
        if len(x) == 10 and x[0] == g:
            d[x[1]] = x[3:]
    return d


out = ["# RAG / 顏色處理：各方法平均\n",
       "- 調色：檢索到的畫先用 Lab 統計量調成原圖庫色調再加入",
       "- 先篩風格：先用 VGG 風格統計篩出風格在原圖庫範圍內的畫（最多 2000 張），再用文字語意排序（沒有調色）",
       "- Gram 門檻：調色後的畫，Gram 距離超出原圖庫自己成員的範圍就不加入（退回 fallback）",
       "- 顏色分離：fallback 結果的低分區域，紋理保留，顏色改成「物件原色對應到原圖庫色盤」（不用 RAG）",
       "- 每欄最好的值用粗體（oracle 不列入）\n"]
for g, n in [("A", 12), ("B", 7)]:
    cols = [c for c in COLS if g == "A" or c[2] != "oracle"]
    data = [rows(r, g).get(v) for _, r, v in cols]
    out += [f"\n## {g} 類（{n} 組）\n", "| 指標 | 意義 | 方向 | " + " | ".join(c[0] for c in cols) + " |",
            "|" + "---|" * (3 + len(cols))]
    for m, desc, dr, i in M:
        vals = [float(d[i]) if d else None for d in data]
        cand = [v for v, c in zip(vals, cols) if v is not None and c[2] != "oracle"]
        best = (min if dr == "↓" else max)(cand)
        cells = [("—" if v is None else (f"**{v:.3f}**" if v == best and c[2] != "oracle" else f"{v:.3f}"))
                 for v, c in zip(vals, cols)]
        out.append(f"| {m} | {desc} | {dr} | " + " | ".join(cells) + " |")
path = sys.argv[1] if len(sys.argv) > 1 else "outputs/rag/summary_all.md"
open(path, "w").write("\n".join(out) + "\n")
print("\n".join(out))
