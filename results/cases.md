# 中期实验代表性案例分析（`midterm-deepseek`）

本文件从 `results/midterm-deepseek/`（100 题、30 份 PDF、DeepSeek `deepseek-chat`）中筛选了 5 个典型案例，覆盖表格结构保留、封面/标题元数据检索、页面命中但缺邻接上下文、页码命中但表格跨行推理失败，以及评分尺度单位局限。所有文本与指标均来自真实运行记录。

---

## 案例 1：表格结构与表头保留（E3 胜出，E1/E2 失败）

- **题号 / 文档**：`q00312`｜`91521110100M_4K_UHD_Display_User_Manual_V1.1.pdf`（`Table`，参考页 `[29]`）
- **问题**：`In the table at page 28, which signal has the least frequency in the guidebook?`
- **参考答案**：`"3840 x 2160" at 30 Hz`
- **三组对比**：

| 实验 | Page Recall@5 | 检索页码 | 模型预测 | QA Score |
|---|---:|---|---|---:|
| E1 | 0.00 | `[21, 22, 23, 24, 35]` | `Not answerable` | 0.00 |
| E2 | 1.00 | `[22, 29]` | `Not answerable` | 0.00 |
| E3 | 1.00 | `[3, 22, 23, 29]` | `2560 x 1440 at 30 Hz` | **0.67** |

- **关键检索片段与原因分析**：
  - **E1**：滑窗切分打碎表格并丢失章节上下文，Top-2 命中第 21–23 页射频功率公式与电磁兼容说明，完全未召回第 29 页频率表。
  - **E2**：Top-1 虽命中第 29 页（score `0.6428`），但 Docling HybridChunker 将表格展平为 `| - | DP 1.2 = ✔. 720P, HDMI 1.4 = ✔. 720P...` 的键值对拼接，导致大模型难以纵向比较整表最低频率并拒答。
  - **E3**：Top-1 与 Top-2（score `0.6678` / `0.6662`）均保留了章节标题 `3.8 Frequency Table` 和规范管道符表头 `Signal name | Vertical Frequency (Hz) | DVI | VGA | SDI | DP 1.2 | HDMI 1.4 | HDMI 2.0`，使模型能定位到 `30 Hz` 信号行（但 `3840 x 2160` 位于表格更靠后分段，未全部进入 Top-5，得到部分分 `0.67`）。

---

## 案例 2：保留版面块与标题上下文（E3 / E2 精准定位并答对，E1 失配）

- **题号 / 文档**：`q00239`｜`698bba535087fa9a7f9009e172a7f763.pdf`（`Pure-text (Plain-text)`，参考页 `[3]`）
- **问题**：`What is the Email address in this document on the second cover page?`
- **参考答案**：`['combshj@unk.edu']`（`Str`）
- **三组对比**：

| 实验 | Page Recall@5 | 检索页码 | 模型预测 | QA Score |
|---|---:|---|---|---:|
| E1 | 0.00 | `[5, 7, 8, 9, 18, 19]` | `Not answerable` | 0.00 |
| E2 | 1.00 | `[3, 5, 7, 8, 12, 13]` | `combshj@unk.edu` | **0.79** |
| E3 | 1.00 | `[3, 5, 7, 8]` | `combshj@unk.edu` | **0.79** |

- **关键检索片段与原因分析**：
  - **E3 Top-1**（第 3 页，score `0.5057`）完整保留了副封面信息块：`The Nebraska State Historical Society / Prepared by: H. Jason Combs (PI) ... combshj@unk.edu / July 2009`，直接命中最核心证据。
  - **E1**：将封面、致谢与目录混合拼接进 320 Token 滑窗，主题被长正文稀释，Top-5 全部落在第 5–19 页而错过第 3 页。
  - （注：官方标注 `answer` 为带方括号字符串 `"['combshj@unk.edu']"` 且标注类型为 `Str`，按 ANLS 计算与 `combshj@unk.edu` 的相似度得 `0.79`。）

---

## 案例 3：页码命中但缺少同页邻接上下文（E3 检索对页却拒答，E1 反超）

- **题号 / 文档**：`q00913`｜`PWC_opportunity_of_lifetime.pdf`（`Pure-text (Plain-text)`，参考页 `[8]`）
- **问题**：`List the areas that PWC performs IA support across.`
- **参考答案**：`['IA Co-source', 'IA outsource', 'IA Tech Audit', 'IA Advisory']`
- **三组对比**：

| 实验 | Page Recall@5 | 检索页码 | 模型预测 | QA Score |
|---|---:|---|---|---:|
| E1 | 1.00 | `[7, 8, 9, 10, 13, 14, 15, 16, 17, 18]` | `["IA Co-source", "IA outsource", "IA Tech Audit", "IA Advisory"]` | **1.00** |
| E2 | 1.00 | `[4, 8, 9, 11, 13]` | `Not answerable` | 0.00 |
| E3 | 1.00 | `[4, 8, 9, 11, 13]` | `Not answerable` | 0.00 |

- **关键检索片段与原因分析**：
  - **E2 / E3**：Top-1 均以高相似度 `0.8168` 命中第 8 页的独立标题块 `We perform IA support across 4 areas:`，但后面的 4 个分项标题（`IA Co-source` 等）各自成为独立小标题/段落块，未全部落入 Top-5；因为中期实验禁用了检索后邻接扩展，模型只看到“across 4 areas:”却看不到下面 4 项内容，只能严谨拒答 `Not answerable`。
  - **E1**：固定 320 Token 滑窗把 `IA Co-source` 及其后多项要点合并进了 Top-2（pages `[8, 9]`），因而完整作答并得满分 `1.00`。
  - **方法启示**：这直接解释了为何正式实验中 E3 的 `Page Recall@5` 高于 E1（`68.65%` vs `63.18%`）但 `QA Score` 暂略低（`22.62%` vs `25.58%`），为后续 **E4/E5 层级上下文扩展（Hierarchical Context Expansion）** 提供了明确依据。

---

## 案例 4：检索页面 100% 覆盖但表格跨页/多行计算失败

- **题号 / 文档**：`q01007`｜`COSTCO_2021_10K.pdf`（`Table`，参考页 `[36, 40]`）
- **问题**：`what is EBITDA for costco in FY2021?`
- **参考答案**：`8489`
- **三组对比**：

| 实验 | Page Recall@5 | 检索页码 | 模型预测 | QA Score |
|---|---:|---|---|---:|
| E1 | 0.00 | `[33, 41, 47, 48, 62, 63, 67]` | `Not answerable` | 0.00 |
| E2 | 1.00 | `[2, 36, 37, 39, 40]` | `Not answerable` | 0.00 |
| E3 | 1.00 | `[2, 36, 37, 39, 40]` | `Not answerable` | 0.00 |

- **关键原因**：年报中未直接给出 `EBITDA` 单行，需从第 36 页利润表（Operating Income）和第 40 页现金流量表（Depreciation & Amortization）跨表相加；E3 虽以 `100%` 页面召回命中了第 36 与第 40 页，但受限于单表行级分段与 5 块上限，所需两个关键科目行未同时进入上下文。

---

## 案例 5：模型语义答对但受限于数值单位评分规则

- **题号 / 文档**：`q01018`｜`COSTCO_2021_10K.pdf`（`Pure-text (Plain-text)`，参考页 `[29]`，`answer_format = Float`）
- **问题**：`How much did COSTCO spend on repurchasing of common stock in FY2021? Answer in millions.`
- **参考答案**：`495.00`
- **三组对比**：
  - **E1 / E2 / E3**：三组均命中第 29 页（`Page Recall = 1.00`）且全部准确输出 `$495 million`（与 `495.00` 语义完全等价）；
  - 但由于 `src/qa_eval.py` 适配的 `_clean()` 只剥离前导 `$` 与末尾 `%`、未剥离 `million` 英文数量级词，转换 `float("495 million")` 失败被判 `0.00`（官方短答案适配口径记录在案，正式实验按统一评分口径保留，后续可作为评测改进点）。
