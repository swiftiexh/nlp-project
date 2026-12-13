# 抽检与物理页码核对记录（A + B 验收辅助）

本报告基于 `pypdfium2` 对 `data/raw/documents/` 原文 PDF 物理页提取文本，并与 `artifacts/parsed/`、`artifacts/chunks/{E1,E2,E3}/` 及 `data/processed/midterm.jsonl` 进行逐项比对。

---

## 一、三份代表性 PDF 的解析与切分核对

### 1. `ADOBE_2015_10K.pdf`（dev 集，116 页，财务年报）
- **结构块统计**：共 `1266` 块（标题 `377`、正文 `697`、列表 `95`、表格 `92`、图注 `0`、其他 `5`），**无页码块 `0`**，覆盖页码 `1–116`。
- **跨页与标题层级核对**（对照第 16 页 PDF 原文）：
  - PDF 第 16 页物理原文开头为 `16 directly and through certain external software associations... EMPLOYEES`，接着是 `As of November 27, 2015, we employed 13,893 people.`。
  - Docling 解析出跨页正文块 `b00212`（`pages=[15, 16]`，`heading_path=["PRODUCT PROTECTION"]`，开头 `Policing unauthorized use of computer software...`），随后准确切换至 `b00213`（`heading`：`EMPLOYEES`，`pages=[16]`）与 `b00214`（`paragraph`，`pages=[16]`）。
- **表格核对**：第 16–18、30–31、33–51 页多张财务表格表头与行列完整（如 `b00219` `Name / Age / Positions`，`3 × 3`）。

### 2. `91521110100M_4K_UHD_Display_User_Manual_V1.1.pdf`（midterm 集，40 页，产品手册）
- **页码口径与表格核对**（对照第 29 页 PDF 原文）：
  - PDF 物理第 29 页顶部印刷页码为 `28`（`Chapter 3: Important Information 28 3.8 Frequency Table`）。
  - Docling 解析出的 `b00277`（`heading`：`3.8 Frequency Table`）和 `b00278`（`table`：`Signal name | Vertical Frequency (Hz) | DVI | VGA | SDI | DP 1.2 | HDMI 1.4 | HDMI 2.0`）均准确记录为 **1-based 物理页码 `[29]`**，与 MMLongBench-Doc `q00312` 的标注 `[29]` 完全对齐。
  - 切分对比：`E3` 保留了 `3.8 Frequency Table` 与完整管道符表头；`E2`（HybridChunker）将该表展平为 `| - | DP 1.2 = ✔. 720P...` 形式。

### 3. `t480_ug_en.pdf`（midterm 集，167 页，用户手册）
- **结构块与跨页统计**：共 `2827` 块（标题 `425`、正文 `1269`、列表 `1119`、表格 `10`、图注 `4`），**无页码块 `0`**，存在 `6` 个跨页正文块（如 `b01563` `pages=[86, 87]`、`b01592` `pages=[87, 88]` 等）。
- **切分差异发现**（来自 `artifacts/reports/midterm/inspection.md`）：
  - `E1`（211 块）与 `E3`（508 块）均完整覆盖第 3 页目录表；
  - `E2`（479 块）**缺少第 3 页**（Docling HybridChunker 遗漏了部分元素绑定），验证了 `src/inspect_chunks.py` 缺页检查的作用。

---

## 二、10 题物理页码抽检（`midterm.jsonl`，8 题有效页码 + 2 题无效页码）

对 `midterm.jsonl` 中等距抽取的 10 道 `page_eval_valid=true` 题及全部 2 道 `page_eval_valid=false` 题，使用 `pypdfium2` 提取对应物理页文本进行核验：

| `qid` | 文档 | 原始 `evidence_pages_raw` | `page_eval_valid` | `pypdfium2` 对应物理页实测核验 |
|---|---|---|---|---|
| `q00320` | `bdf54dxa.pdf` (54p) | `[30, 31, 32]` | `true` | 该 PDF 整体含文字层，但物理第 30–32 页提取文本为空（疑为局部内嵌故障排查图/扫描表） |
| `q00886` | `2312.09390v1.pdf` (49p) | `[1, 2, 5, 7, 32, 47]` | `true` | 第 1、2、5、7、32、47 页均含对应论文正文、图表说明与参考文献页内容 |
| `q00579` | `e639029d16094ea71d964e2fb953952b.pdf` (20p) | `[5]` | `true` | 提问“page(1) 开头的日期”，物理第 5 页开头确为 `(1) IMPROVING ... Tuesday, October 7, 2003`，确认标注采用 1-based 物理页码 |
| `q00681` | `ISEP_student_handbook_2020.pdf` (24p) | `[9, 10]` | `true` | 物理第 9、10 页分别对应印刷页码 `9`、`10`（含研究学分与伙伴计划条款） |
| `q00936` | `c31e6580d0175ab3f9d99d1ff0bfa000.pdf` (20p) | `[1, 3, 4]` | `true` | 物理第 1、3、4 页均包含 `"HIT"` 关键词（第 1 页标题 `Medical Informatics and HIT Systems`、第 3 页 Outline、第 4 页 `HIT Applications`） |
| `q00136` | `379f44022bb27aa53efd5d322c7b57bf.pdf` (17p) | `[1, 5]` | `true` | 物理第 1、5 页分别为检查摘要与背景页（该题属 Logo 位置识别，偏版面定位） |
| `q00140` | `efd88e41c5f2606c57929cac6c1c0605.pdf` (20p) | `[7]` | `true` | 物理第 7 页为 `TABLE OF CONTENTS`（印刷页码 `v`），可直接计数报告章节数 |
| `q01009` | `COSTCO_2021_10K.pdf` (76p) | `[38, 53]` | `true` | 物理第 38 页为 `CONSOLIDATED BALANCE SHEETS`，第 53 页为 `Note 6—Leases`，与负债计算直接相关 |
| `q00145` | `edb88a99670417f64a6b719646aed326.pdf` (20p) | `[0]` | `false` | 官方标注为 `0`（非法页码），已正确排除出页面召回计算、保留在 QA 评测中 |
| `q00190` | `2303.08559v2.pdf` (30p) | `[0]` | `false` | 官方标注为 `0`（非法页码），已正确排除出页面召回计算、保留在 QA 评测中 |

---

## 三、待人工最终目视复核清单（建议打开 PDF 原文确认）

- [x] 已通过程序核对无页码块数为 `0`，`dev`（3 份）与 `midterm`（30 份）全部解析切分成功。
- [x] 已确认 MMLongBench-Doc 使用 **1-based PDF 物理页码**（如 `q00579`、`q00312`），无需整体加减偏移。
- [ ] （人工目视）打开上述 3 份代表性 PDF 中的跨页表格/正文页，确认业务语义无明显错漏。
