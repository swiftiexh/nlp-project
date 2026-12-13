# NLP 课程大作业：中期开发与分工说明书

**项目：面向复杂文档的结构感知检索增强问答系统**  
Structure-Aware Retrieval-Augmented Question Answering for Complex Documents  
**Track B — Demonstration | 中期阶段 | 三人协作**

## 1. 中期目标与任务边界

本项目旨在利用复杂 PDF 文档的结构信息改善 RAG 的证据检索与问答效果。整体方案包含结构感知切分（Structure-Aware Chunking）和层级上下文扩展（Hierarchical Context Expansion）两项技术。中期集中完成前者及完整的基础 RAG Pipeline，开展三组对比实验：

| 实验 | Chunking | Context Expansion | 目的 |
| --- | --- | --- | --- |
| E1 | Fixed-Length | 无 | 固定长度切分基线 |
| E2 | Docling Hybrid | 无额外扩展 | 已有结构化切分基线 |
| E3 | Structure-Aware | 无额外扩展 | 自定义结构感知切分 |

中期应交付：

- 可运行的 PDF 解析 → 切分 → 向量检索 → LLM 问答 → 评测流程；
- 三种切分策略的完整实现及统一的实验接口；
- 同一批真实数据上 E1/E2/E3 的证据页面召回、问答质量和效率结果；
- 初步结果分析、典型案例及 2–3 页中期报告（Midterm Report）。

E4/E5、检索后的层级上下文扩展及交互式 Demo 均留到后续阶段。中期不要求 E3 一定优于 E2；重点是实现方法、完成公平对比并解释真实实验结果。中期报告按当前小组了解到的提交口径准备；课程原始要求另列不超过 5 页的 Progress Slides，最终以教师/助教通知为准。

## 2. 整体技术方案

### 2.1 系统架构与数据流

```mermaid
flowchart TD
    D[PDF 文档] --> P[Docling 文档解析 A]
    P --> C1[E1 Fixed-Length A]
    P --> C2[E2 Docling Hybrid A]
    P --> C3[E3 Structure-Aware A]
    C1 --> I[Embedding 与文档级向量索引 B]
    C2 --> I
    C3 --> I
    Q[Question + doc_id B] --> R[Top-K Retrieval B]
    I --> R
    R --> X[证据组织与 Prompt C]
    X --> G[LLM Answer Generation C]
    G --> S[问答与效率评测 C]
    R --> T[证据页面召回评测 B]
    GT[参考答案与证据页标注 B] -.仅用于评分.-> S
    GT -.仅用于评分.-> T
    S --> O[统一实验结果与分析]
    T --> O
```

**离线阶段：** 每份 PDF 只解析一次，缓存 DoclingDocument，再分别生成 E1/E2/E3 的 Chunks 和向量索引。

**在线阶段：** 已知问题所对应的 `doc_id`，仅在该文档内检索，按相似度选取 Top-K Chunks，交给同一文本 LLM 生成简短答案。系统同时返回实际送入 LLM 的证据片段及来源页码。

这是单文档问答（Single-document QA），不是跨文档检索。标注答案与证据页只用于数据集构建、评分和事后分析，不作为检索或生成输入。

### 2.2 统一技术选型

| 组件 | 方案 | 说明 |
| --- | --- | --- |
| 开发环境 | Python 3.11 | 各自使用独立虚拟环境；统一依赖版本 |
| 数据集 | MMLongBench-Doc（原始项目发布的数据） | 选择适用于文本 RAG 的子集 |
| PDF 解析 | Docling | 保留文档元素、顺序、标题、表格及页码 |
| Embedding | `BAAI/bge-small-en-v1.5` | 英文检索，384 维、最大序列长度 512；可在 CPU 上运行 |
| Embedding 调用 | sentence-transformers | Query/Chunk 分别编码，统一 L2 归一化 |
| 向量检索 | NumPy 精确余弦相似度检索 | 按文档建立矩阵，当前规模无需独立向量数据库 |
| 生成模型 | 阿里云百炼 `qwen-flash`（非思考模式） | 使用 OpenAI-compatible API；联调前锁定同一可用模型版本 |
| 配置及数据 | YAML / JSON / JSONL / NPY | 简单、可读取、可复现 |
| 评测 | MMLongBench-Doc 官方单样本评分函数 + 自定义检索/效率指标 | 直接生成短答案，适配官方评分规则 |

技术选型为本阶段的统一默认值，并非 Proposal 原先已固定的参数。首次联调需验证依赖安装、模型下载、API 权限与返回格式，并冻结实际版本。若 `qwen-flash` 无法调用，统一换成一个可用的文本 LLM 并重新执行全部三组正式实验，不能在不同实验间混用模型。

### 2.3 实验默认参数

| 参数 | 默认值 |
| --- | --- |
| Chunk 最大长度 | 320 BGE Tokens（含标题、表头等增强内容；计入特殊 Token） |
| E1 滑窗重叠 | 32 内容 Tokens |
| E2 `merge_peers` | True（官方默认） |
| E3 常规段落重叠 | 0；超长单元的兜底滑窗为 32 Tokens |
| Query 检索指令 | `Represent this sentence for searching relevant passages: ` |
| Top-K | 5 |
| 生成证据预算 | 2048 BGE Tokens（包含证据块编号、页码及正文，不包含 System Prompt 和问题） |
| 生成温度 | 0 |
| 最大输出 | 256 LLM Tokens |
| 思考模式 | 关闭（`enable_thinking=false`） |
| 随机种子 | 42 |

Chunk 长度、证据预算使用同一个 BGE Tokenizer，避免不同方法因计数工具不同产生偏差。LLM 的实际输入/输出 Token 使用 API 返回的 `usage` 统计，两套 Token 计数不能混用。

Top-5 和证据预算是统一上限，而非保证三组实际输入 Token 数完全相等。按检索排名依次装入完整 Chunk，超预算则跳过该 Chunk 并继续检查剩余候选；不进行任何额外邻接片段扩展。记录实际使用的 Token 数和 Chunk 数，以便解释质量/开销权衡。

## 3. 详细分工

| 成员 | 负责内容 | 核心交付物 |
| --- | --- | --- |
| A | PDF 解析、文档结构表示、E1/E2/E3 切分 | 解析缓存、三组 Chunk 文件、切分统计及案例 |
| B | 数据集准备、向量索引与检索、检索评测 | 固定实验子集、检索模块、证据页面召回结果 |
| C | LLM 问答、答案与效率评测、端到端集成 | 生成与评测模块、批量实验入口、完整结果表 |

三人分别负责自身模块的代码、测试和结果说明；共同负责最终分析与中期报告。A、B 的中期模块将直接用于后续上下文扩展；C 在中期完成的 Pipeline 后续可接入 E4/E5 和 Demo。

### 3.1 成员 A：文档解析与结构感知切分

**输入：** B 提供的 PDF 文件及文档清单（开发初期可先使用任意数字原生 PDF）。  
**输出：** 标准化文档结构与 E1/E2/E3 的 `chunks.jsonl`（格式见第 4 节）。

#### A1. Docling 文档解析

1. 使用 `DocumentConverter` 读取 PDF，启用表格结构解析，针对数字原生 PDF 默认关闭 OCR；将实际配置记录到日志。
2. 保存原始 DoclingDocument JSON（如 `save_as_json`），供后续 HybridChunker 及其他策略复用；不将扁平 Markdown 作为唯一解析结果。
3. 按文档阅读顺序提取正文、列表、章节标题、表格及可用 Caption，统一生成 Block；保留 `self_ref` 对应关系、标题路径、页码与顺序。表格同时保留可供分行使用的单元格/行列信息。
4. 章节标题路径优先使用解析器可提供的层级信息；必要时依据可信的编号建立层级栈；无法可靠确定时保留扁平标题，不凭空生成层级。记录实际采用的方式。
5. 三组实验共用相同内容范围：标题、正文、列表、文本化表格及可提取的说明文字。排除图片像素本身、图表视觉内容及明确标识的重复页眉页脚；不针对某组单独补充 OCR 或额外信息。
6. 对至少 3 份文档进行可视化/原 PDF 抽检，覆盖多级标题、表格和跨页正文。记录解析失败及结构识别错误。

参考：[Docling 文档结构](https://docling-project.github.io/docling/reference/docling_document/)、[PDF 解析配置](https://docling-project.github.io/docling/usage/advanced_options/)。

#### A2. E1：Fixed-Length Chunking

- 将解析出的内容按阅读顺序拼接成线性文本。表格统一序列化为 Markdown 或等价的行列表达，保留原始文字与表头；标题、Caption 也参与线性文本拼接，但不主动重复或绑定。
- 用 BGE Tokenizer 对线性文本按 Token 滑窗切分，最大长度 320（扣除特殊 Token 后确定内容窗口），相邻窗口重叠 32 内容 Tokens，不参考章节边界或元素类型。
- 拼接时维护字符区间到 Block/页码的映射；用 fast tokenizer 的 offset mapping 定位窗口实际覆盖的原始字符范围，继承相关页码及 Block ID。不要用 `chunk_index` 推测页码。
- `text` 与 `retrieval_text` 相同；即使保留 `heading_path` 供调试，也不额外拼接标题到 E1 的 Embedding 或生成文本。

#### A3. E2：Docling Hybrid Chunking

调用官方 HybridChunker，而不是自行复刻其算法。官方方法已支持文档结构、Token 约束、同标题/说明的相邻片段合并和元数据增强。[官方说明](https://docling-project.github.io/docling/concepts/chunking/) / [使用示例](https://docling-project.github.io/docling/_generated/examples/hybrid_chunking/)。

```python
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer

model_id = "BAAI/bge-small-en-v1.5"
tokenizer = HuggingFaceTokenizer(
    tokenizer=AutoTokenizer.from_pretrained(model_id),
    max_tokens=320,
)
chunker = HybridChunker(tokenizer=tokenizer, merge_peers=True)
for chunk in chunker.chunk(dl_doc=doc):
    text = chunk.text
    retrieval_text = chunker.contextualize(chunk=chunk)
    # 从 chunk.meta.doc_items / provenance 提取 Block ID 和实际来源页码
```

- 上述示例的 `doc` 为 A1 的 DoclingDocument；安装版本锁定后按实际 API 调整导入。
- 使用 `contextualize()` 的结果作为检索和生成输入，保留其原生标题/Caption 增强。不得只用 `chunk.text` 人为削弱基线。
- 使用同一解析结果和相同内容纳入规则，优先使用官方过滤/序列化配置；如果无法完全匹配内容范围，必须记录差异并在报告中说明。
- 对实际送入模型的文本重新计数。若出现超限片段，使用统一兜底策略（见 A5），记录原始超限数量及处理结果。

#### A4. E3：自定义 Structure-Aware Chunking

**设计思路：按内容类型选择切分策略（Type-aware Structure-preserving Chunking）。** E2 已经利用结构与 Token 信息，因此 E3 不以“首次引入结构”作为贡献，而是明确控制段落打包、表格行级切分及关键结构信息的保留。

| 内容类型 | E3 策略 |
| --- | --- |
| 章节标题 | 更新 `heading_path`，作为所属内容的检索前缀；仅有标题、无正文时保留标题单元 |
| 正文 / 列表 | 按阅读顺序在同一章节内贪心合并相邻完整语义单元；不跨章节、不跨表格；普通分页不强制截断 |
| 短表格 | 表名/关联 Caption + 列表头 + 完整数据行，作为独立 Chunk |
| 长表格 | 以连续完整数据行为单位分组，重复表名、表头和必要的标题路径，使每组可独立理解 |
| 超长正文 | 优先按句子或自然换行分割；仍超限则按 Token 滑窗兜底 |
| 未可靠关联的 Caption | 作为独立文本单元保留；不根据相似内容猜测所属表格 |

具体实现流程：

1. 遍历 A1 的 Block，维护当前标题路径、待合并正文单元列表及 Token 长度。
2. 遇到章节边界、表格或加入下一单元后超过预算时，将当前正文缓存输出为 Chunk。普通正文允许短 Chunk，不为凑长度跨越章节或表格边界。
3. 对表格优先使用结构化行列数据，而非在 Markdown 字符串任意位置切断。按原列顺序输出；多层表头尽量展开成明确的列名称。优先使用解析器显式给出的 Caption 关联关系。
4. 根据完整序列化结果（标题路径 + 表名/表头 + 内容）反复判断是否超出 320 Token；若一个完整数据行仍超限，先按单元格分组并重复可容纳的相关列名，极端长单元格才用 Token 滑窗。无法重复完整表头时保留对应列的标题并记录降级。正文语义单元超长同理处理。
5. Caption 已关联到表格时，不再额外作为独立正文重复输出；必要的表头和标题路径重复是设计的一部分。`text` 保存正文/表格片段，`retrieval_text` 保存完整增强文本，记录对应原始 Block 与真实页码。
6. 保留片段所在章节、文档顺序、元素类型和原始引用，便于后续 E4/E5 找到同章节或邻接证据；中期不实现检索后扩展。

示意例（仅用于解释格式）：

```text
Section: 3 Results > 3.2 Ablation Study
Table 2: Comparison of retrieval methods
| Method | Recall | F1 |
| E1     | 0.62   | 0.51 |
| E2     | 0.69   | 0.56 |
```

若表格过长，下一个 Chunk 重复表名及列名，继续存放后续数据行。示例数字不是实验结果。

**注意：** 不同 Docling 版本的 HybridChunker 可能也支持部分表格专用序列化或表头保留行为。A 应查看实际使用版本的输出，在中期报告准确描述 E3 与 E2 的实际差异；不得宣称官方方法完全不保留表格结构。E3 是一个待验证的规则式方案，不要求引入训练模型或复杂语义聚类。

#### A5. 测试、统计与交付

- 对所有策略统一验证：非空文本、稳定唯一的 Chunk ID、正确的 `doc_id`、有效页码、Token 长度不超限。超限的最终兜底为按 Token 窗口重新切分，保留映射；不静默丢弃超长内容。
- 页码尽量精确到片段实际来源：对正文依赖字符区间，对表格依赖可用的行/单元格来源信息；若只得到原始多页元素级 provenance，使用该元素页码并标记为 `element` 粒度，不编造行级页码。统计这类片段比例；证据页召回可能因此偏宽松。
- 输出每种策略的 Chunk 数、长度均值/P50/P95、超限处理数量、解析/切分耗时及文本/表格案例；统计明显重复或缺失的源内容。
- 至少准备 2 个可对比的真实切分案例：章节边界/正文完整性、长表格/Caption 保留。没有优势的案例也应保留。
- 输出：`artifacts/parsed/`、`artifacts/chunks/E1|E2|E3/`、`results/chunk_stats.csv`、`results/chunk_cases.md`。

**验收标准：** 同一份真实 PDF 能输出三组规范 Chunk；所有正式实验文档均能读取缓存或明确记录失败；B 无须修改 A 的切分代码即可构建索引。

### 3.2 成员 B：数据集、向量检索与证据评测

**输入：** MMLongBench-Doc 原始文件、A 输出的三组 Chunks。  
**输出：** 统一实验样本、索引、Top-K 检索结果、证据页面召回统计。

#### B1. 数据集准备

数据集来源：[官方 GitHub 仓库](https://github.com/mayubo2333/MMLongBench-Doc) / [Hugging Face](https://huggingface.co/datasets/yubo2333/MMLongBench-Doc)。优先使用官方仓库 `data/samples.json` 和对应的 `data/documents/`，锁定同一个 Git commit；不混用不同时间的问答标注和 PDF。原始论文/Proposal 记载 135 份文档、1091 道题，但官方数据经历过更新，实际数量以本次固定版本统计为准。

1. 下载原始问答标注与 PDF（如使用 Git LFS，确认实际文件不是指针文本），检查文件是否存在、可打开、页数有效。
2. 提取 `doc_id`、`doc_type`、`question`、`answer`、`evidence_pages`、`evidence_sources`、`answer_format`。字符串形式的列表安全解析为真正的列表，禁止使用 `eval()`。
3. 中期以**有答案且证据来源为纯文本和/或表格**的题目为主。使用实际标签值筛选，排除需要图像、图表视觉内容或复杂视觉版式推理的题目，以及官方无答案样本。以标注为准，不因某组系统答错而删除样本。
4. 文档选择数字原生、可正常提取正文的 PDF，尽量覆盖论文/研究报告及其他技术或财务文档。建议先建立 2–3 份文档、约 10 题的 smoke/dev 子集，用于联调和调参；中期正式评测目标约 10–15 份文档、60–100 题，与开发子集按文档隔离。如合格题量不足，扩大文档范围或报告实际数量，不临时修改过滤口径。
5. 正式样本尽量覆盖文本题、含表格题、单页题、跨页题。优先在固定筛选规则下按 seed=42 抽样，记录候选数量、实际分布和排除原因。冻结后 E1/E2/E3 使用完全相同的题目。
6. 页码统一为从 1 开始的 PDF 物理页序号（封面为第 1 页），不是印刷页码。保留原始 `evidence_pages` 字段；检查当前数据版本的页码口径，人工核对至少 10 个题目（含跨页和有封面/前言的文档），并与 A 的 Docling provenance 对齐。不要直接假定所有标注需要加一或减一。
7. 若发现可证实的页码标注错误，在正式实验前记录统一修正及依据；仍无法确认的标注保留问答评测、仅排除其页面召回计算，并记录数量。官方仓库已有[页码口径不一致的用户报告](https://github.com/mayubo2333/MMLongBench-Doc/issues/12)，但不能据此认定每个样本都有问题。
8. 为每条问答创建稳定 `qid`（例如固定版本原始行号 `q00001`），不能使用抽样后重新编号替代全局 ID。

**交付：** `data/processed/dev.jsonl`、`midterm.jsonl`、`documents.jsonl`、`data/processed/manifest.json`；manifest 记录版本、抽样规则、样本数量、分组分布、排除与页码校验情况。尽早将 dev PDF 和清单交给 A，将问答 schema 及 mock/真实样例交给 C。

#### B2. Embedding 与索引

使用 `sentence-transformers` 加载 `BAAI/bge-small-en-v1.5`，对 A 提供的 `retrieval_text` 编码，查询使用约定的英文检索指令。模型[官方说明](https://huggingface.co/BAAI/bge-small-en-v1.5)。

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
chunk_vectors = model.encode(chunk_texts, normalize_embeddings=True)
query_vector = model.encode(
    "Represent this sentence for searching relevant passages: " + question,
    normalize_embeddings=True,
)
scores = chunk_vectors @ query_vector
```

- 三种切分策略按 `experiment + doc_id` 分开建立索引，每份文档保存 `float32` 矩阵和对应 Chunk ID 列表，确保行序严格一致。
- 向量缓存写入 `artifacts/index/E1|E2|E3/`；配置或 Chunk 文件变化时重建索引，缓存元数据记录模型 revision 和 Chunk 文件哈希。
- 编码前再次检查 320 Token 上限；不能依赖模型默认截断掩盖 A 的问题。批量大小默认 32，可按显存调整，不改变模型或输入。
- Query 向量可以跨 E1/E2/E3 复用；正式延迟测量时按统一口径重新计入一次查询编码时间。

#### B3. Top-K Retrieval

1. 输入 `doc_id`、`question`、`experiment`、`top_k`，只加载指定文档和对应实验的索引。
2. 利用归一化向量点积得到余弦相似度，降序排序。相同分数以 `chunk_id` 固定顺序打破平局。
3. 返回最多 5 个 Chunk、原始来源页码、相似度和排名。不得引入 reranker、邻接扩展、答案提示或证据页过滤。
4. 索引为空或查询失败时返回明确状态，不伪造证据。只有文档定位与真实解析内容可以影响检索。
5. 支持单问题调试和批量检索，输出 `qid` 对应的检索结果；对每组实验独立计量 Query 编码 + 相似度计算 + 排序时间。

#### B4. 证据页面评测

对有有效标注的样本，令 `G` 为参考证据页集合，`R_k` 为 Top-K Chunks 来源页的并集。

```text
Page Recall@5 = |G ∩ R_5| / |G|
Page Hit@5    = 1 if |G ∩ R_5| > 0 else 0
```

主指标为样本级 Page Recall@5 的宏平均（每题等权）；Page Hit@5 为辅助指标，表示是否至少找到一个证据页。跨页题可以单独统计 Full Coverage（是否覆盖所有标注页）。重复页码只计一次，`G` 为空或标注不可信不参与页面指标，报告有效题数。

此外，对 C 实际送入 LLM 的 `used_chunks` 计算相同的 `Context Page Recall`，与原始检索结果区分。Page Recall 是页面级证据覆盖代理指标，不等同于找到正确段落；不计算缺少 Chunk-level GT 的 Chunk Recall/MRR。结合 A 的 provenance 粒度统计与平均检索页数解释其局限。

#### B5. 测试与交付

- 使用少量 mock Chunks 检验相似度排序、不同文档隔离、空索引和跨页去重；检索中不读取参考答案。
- 与 A 对接后，在 dev 子集运行 E1/E2/E3，检查页码和实际检索内容；向 C 提供可读取的真实 Top-K 文件。
- 输出三组 `retrieval.jsonl`、`retrieval_metrics.csv`，以及按文本/表格、单页/跨页分组的结果和至少 2 个检索成功/失败案例。

**验收标准：** 任意给定实验、文档和问题能返回正确格式的 Top-K 结果；固定子集三组均能独立计算页面召回；C 无须修改检索内部实现即可运行问答流程。

### 3.3 成员 C：问答生成、自动评测与系统集成

**输入：** B 提供的标准问答样本和检索结果。  
**输出：** 问答预测、真实证据来源、自动评分、效率指标、统一实验入口与总表。

#### C1. LLM 调用封装

使用 OpenAI Python SDK 调用阿里云百炼 OpenAI 兼容接口。API Key 通过环境变量读取；默认使用中国内地服务地址（具体随账户地域配置）。参考[接口说明](https://help.aliyun.com/zh/model-studio/qwen-api-via-openai-chat-completions)及[思考模式配置](https://help.aliyun.com/zh/model-studio/deep-thinking)。

```python
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DASHSCOPE_API_KEY"],
    base_url=os.getenv("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    timeout=60,
    max_retries=0,
)
response = client.chat.completions.create(
    model=os.getenv("LLM_MODEL", "qwen-flash"),
    messages=messages,
    temperature=0,
    max_tokens=256,
    extra_body={"enable_thinking": False},
)
```

- 保存原始 `response` 的答案文本、模型标识、`usage.prompt_tokens`、`usage.completion_tokens`、请求耗时及失败状态；API 不返回 usage 时记为 null，不用字符长度伪造 Token。
- 对超时、限流、网络异常做最多 2 次显式重试，记录次数和总等待时间；鉴权失败等不可恢复错误直接报错。禁止记录或提交 API Key。
- 正式实验前确认同一可用模型版本、参数支持情况。优先锁定快照模型；若只能使用别名，记录请求与返回模型标识及运行日期。

#### C2. 上下文组织与答案生成

1. 读取按相似度降序排列的 Chunks，使用 `retrieval_text`（与 Embedding 输入一致），完全按第 2.3 节的预算规则构建证据。
2. 添加可追踪的证据编号与页码，但不从外部引入标题、邻接正文或其他证据；E2/E3 已经包含在 Chunk 内的静态标题/表头增强不属于检索后扩展。
3. 使用下面的统一英文提示词模板，不随 E1/E2/E3 改变。不向模型传递 `answer`、`evidence_pages`、`evidence_sources` 或 `answer_format` 标注。

```text
System:
Answer the question using only the provided document evidence.
Return only a concise answer, preserving numbers, units, and names.
For multiple answers, return a JSON array.
If the evidence is insufficient, return Not answerable.
Do not add explanations or use external knowledge.

User:
Document evidence:
[C1 | PDF pages: 4, 5]
<retrieval_text>

[C2 | PDF pages: 7]
<retrieval_text>
...

Question: <question>
Answer:
```

4. 将模型生成的简短答案与 `used_chunks`、来源页码一同返回。此处来源是系统实际提供给模型的证据，而非经验证的逐句答案引用，报告不得混淆。
5. 无检索结果时输出 `Not answerable` 和明确的空证据状态；API 调用失败则保留失败标志，不把错误字符串作为正常答案。

#### C3. 自动化问答评测

优先复用 MMLongBench-Doc 官方 [`eval/eval_score.py`](https://github.com/mayubo2333/MMLongBench-Doc/blob/main/eval/eval_score.py) 的 `eval_score` 及必要辅助函数，保留出处和固定 commit。其官方运行脚本先生成答案，再用独立模型抽取短答案后进行类型相关评分。本项目直接要求生成短答案，因此中期省略独立的答案抽取模型；这是**适配后的评分流程，不是完整官方评测协议**。

- 将模型输出做最小确定性清洗（首尾空白、外层代码围栏、JSON 列表格式适配），保存清洗前后的内容。
- 对 `Integer`、`Float`、`String`、`List` 等实际数据类型，调用官方评分函数并校验数值、单位、百分数、列表等代表性样例。以实际函数行为为准，不自行更改阈值。
- 主指标 `QA Score`：所有正式样本的单样本评分宏平均，乘 100 后展示百分制结果。官方评分可能是部分得分，不应一概称为二元 Accuracy；附加 `Strict Accuracy`（score 恰为 1 的样本比例），方便理解。
- 对评分程序异常保留原始预测、错误和状态；可判定的格式错误计 0，评分代码本身的异常需修复后重新评分。解析、检索或 API 失败经过重试仍失败时，主表按 0 计分并独立报告失败数，不能只删除失败题。
- 手工抽检至少 10 个 dev 预测，重点验证简短答案、数值和列表的适配合理性。正式实验后抽查争议评分，记录问题而非按方法单独修改评分规则。

#### C4. 效率评测与批量实验

每条问答记录：

| 字段 | 口径 |
| --- | --- |
| `retrieval_ms` | Query 编码 + 相似度计算 + 排序；B 提供 |
| `context_ms` | 证据预算控制及 Prompt 构造 |
| `generation_ms` | 从首次生成请求至获得最终返回/失败，含重试等待 |
| `total_ms` | 索引已加载后的完整在线问答耗时，不含离线解析/建库及评分 |
| `context_tokens_bge` | 实际证据块序列化后的 BGE Token 数 |
| `prompt_tokens` / `completion_tokens` | 生成 API 返回的实际输入/输出 Tokens |

- 汇总在线延迟 P50/P95（对成功完成的问答统计并注明分母），平均输入/输出 Token，失败率和重试率；离线解析、切分、索引耗时单独列出。
- 三组使用相同机器、同一服务端点、同一并发设置（默认串行）和预热方式。正式实验按 qid 轮换 E1/E2/E3 调用顺序，降低服务时段差异；API 延迟有网络和服务负载噪声，不据一次小样本延迟差异作过强推断。
- 每条完成后追加持久化结果；支持根据 `experiment + qid + config_hash` 断点续跑。最终汇总按键去重，重试不重复统计。

#### C5. 系统集成与交付

- 负责公共仓库目录和统一运行入口，先基于 mock 数据实现生成、预算控制和评测，再接入 A/B 真实结果。
- 支持单问题 CLI、dev 子集测试和正式批量实验。C 负责端到端运行及结果汇总，A/B 不需要各自重新实现一份完整 RAG。
- 将 B 的证据页面指标、A 的切分统计与本模块指标合并成 `results/summary.csv`；按 qid 保留逐题预测与上下文，以便三人独立分析。
- 输出：`results/E1|E2|E3/predictions.jsonl`、`results/summary.csv`、`results/qa_cases.md`、运行说明与可复现命令。

**验收标准：** 同一命令行入口可切换 E1/E2/E3；真实 PDF 与问题能够输出答案及证据；三组正式实验都有完整逐题记录、失败情况及汇总指标。

## 4. 公共开发规范与接口

本节是三人开发时共同遵循的约定。先固定字段和接口，再分别实现内部逻辑。以下 JSON 均为模拟样例，不代表真实数据或实验结果。所有 JSON/JSONL 使用 UTF-8；页码一律为 1-based PDF 物理页序号。

### 4.1 仓库结构

```text
structure-aware-rag/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
├── configs/
│   └── midterm.yaml              # C 负责统一配置
├── src/
│   ├── __init__.py
│   ├── common.py                 # C：配置、数据读写、公共类型
│   ├── parsing.py                # A：PDF 解析与 Block 提取
│   ├── chunking.py               # A：三种切分策略
│   ├── dataset.py                # B：数据准备与筛选
│   ├── retrieval.py              # B：Embedding、索引、检索
│   ├── retrieval_eval.py         # B：页面级评测
│   ├── generation.py             # C：证据组织、LLM 调用
│   ├── qa_eval.py                # C：答案评分与效率汇总
│   └── pipeline.py               # C：系统集成与 CLI
├── tests/
│   ├── fixtures/                 # 三人共享少量模拟数据
│   ├── test_chunking.py
│   ├── test_retrieval.py
│   └── test_generation.py
├── data/
│   ├── raw/                      # 原始 PDF、samples.json（本地）
│   └── processed/                # 标准化问答及 manifest
├── artifacts/
│   ├── parsed/                   # Docling JSON + Blocks
│   ├── chunks/                   # E1/E2/E3 各自 JSONL
│   └── index/                    # E1/E2/E3 各自向量缓存
├── results/
│   ├── E1/
│   ├── E2/
│   ├── E3/
│   ├── summary.csv
│   ├── chunk_stats.csv
│   └── cases.md
└── report/                       # 中期报告源文件及图表
```

使用 `doc_key`（原始 `doc_id` 的 SHA-256 十六进制字符串前 16 位）作为文件名，防止 PDF 文件名中有空格、目录或特殊字符。原始 `doc_id` 保留在每条记录内，B 的 `documents.jsonl` 维护映射，并检查 `doc_key` 不冲突。原始数据、模型权重、解析/索引缓存、`.env` 不提交至 Git；README 说明如何获取或重新生成。可共享小规模合规测试样例及结果，遵循数据集许可。

### 4.2 数据集格式（B → A/C）

`data/processed/documents.jsonl`：每行一份文档，路径相对于仓库根目录。

```json
{"doc_id":"example.pdf","doc_key":"<16-char hash>","pdf_path":"data/raw/documents/example.pdf","num_pages":12,"doc_type":"Research report / Introduction"}
```

`data/processed/dev.jsonl` / `midterm.jsonl`：每行一条问答。

```json
{
  "qid": "q00001",
  "doc_id": "example.pdf",
  "question": "What is the reported retrieval recall?",
  "answer": "62%",
  "answer_format": "Float",
  "evidence_pages": [4, 5],
  "evidence_pages_raw": "[4, 5]",
  "page_eval_valid": true,
  "evidence_sources": ["Pure-text (Plain-text)", "Table"],
  "doc_type": "Research report / Introduction",
  "split": "dev"
}
```

`answer` 保留官方值及类型（列表题按原格式存储）；如需转换仅在评分适配层完成。`evidence_sources` 示例标签须以真实发布数据为准；`evidence_pages` 是校验后的统一页码，无法确认时 `page_eval_valid=false`。正式输入与评分在代码层分离，问答接口只接收 `qid`、`doc_id`、`question`。

### 4.3 Block 格式（A 内部使用，供后续扩展）

`artifacts/parsed/<doc_key>.blocks.jsonl`：每行一个结构单元，原始 Docling JSON 同目录保存为 `<doc_key>.docling.json`。

```json
{
  "doc_id": "example.pdf",
  "block_id": "b00012",
  "order": 12,
  "type": "paragraph",
  "text": "The retrieval results are shown in Table 2.",
  "pages": [4],
  "heading_path": ["3 Results", "3.2 Ablation Study"],
  "section_id": "s00003",
  "source_refs": ["#/texts/12"],
  "caption_block_ids": [],
  "table": null
}
```

`type` 约定为 `heading`、`paragraph`、`list`、`table`、`caption`、`other`。表格的 `table` 字段保存 `{ "headers": [...], "rows": [...], "row_pages": [...] }`；无法精确定位数据行页码时对应值为 null，复杂表头可额外保留原始单元格结构。`section_id` 基于文档内实际标题出现位置生成，不仅依赖可能重名的标题文本。

### 4.4 Chunk 格式（A → B/C）

`artifacts/chunks/<experiment>/<doc_key>.jsonl`：每行一个 Chunk。三个实验输出必须完全兼容。

```json
{
  "doc_id": "example.pdf",
  "chunk_id": "E3:<doc_key>:00012",
  "experiment": "E3",
  "order": 12,
  "text": "The retrieval recall is 62%.",
  "retrieval_text": "3 Results\n3.2 Ablation Study\nThe retrieval recall is 62%.",
  "pages": [4],
  "provenance_granularity": "element",
  "heading_path": ["3 Results", "3.2 Ablation Study"],
  "section_id": "s00003",
  "block_ids": ["b00012"],
  "types": ["paragraph"],
  "token_count": 22
}
```

- `retrieval_text`：Embedding 与 LLM 生成使用的唯一 Chunk 内容字段；`text` 保留原始切分内容，供分析。
- `pages`：实际正文/表格片段的来源页码（不因为重复标题前缀而把远处标题页加入证据页）；关联 Caption 或表头确实来自其他页面时保留其真实来源。页码集合去重并排序。
- `provenance_granularity`：`span`（实际片段级）、`element`（原始元素级）或 `unknown`。若无法追溯页码，保留 `pages=[]` 和 `unknown`，记录并报告，不能编造。
- `section_id`：跨多个章节的 E1 Chunk 可为 null；`heading_path` 无可靠单一归属时为 `[]`。`block_ids` 始终尽可能保留对应关系。
- `token_count`：按共享 BGE Tokenizer 对 `retrieval_text` 计数（含特殊 Token）；示例值仅作格式示意。

### 4.5 Retrieval 格式（B → C）

`results/<experiment>/retrieval.jsonl`：每个实验每题一行，`hits` 直接携带 Chunk 对象，避免 C 二次读取索引和跨文件查找。

```json
{
  "experiment": "E3",
  "qid": "q00001",
  "doc_id": "example.pdf",
  "status": "ok",
  "retrieval_ms": 38.2,
  "hits": [
    {
      "rank": 1,
      "score": 0.81,
      "chunk": {
        "doc_id": "example.pdf",
        "chunk_id": "E3:<doc_key>:00012",
        "experiment": "E3",
        "order": 12,
        "text": "The retrieval recall is 62%.",
        "retrieval_text": "3 Results\nThe retrieval recall is 62%.",
        "pages": [4],
        "provenance_granularity": "element",
        "heading_path": ["3 Results"],
        "section_id": "s00003",
        "block_ids": ["b00012"],
        "types": ["paragraph"],
        "token_count": 16
      }
    }
  ],
  "error": null
}
```

`status` 取 `ok`、`empty`、`error`；失败记录不得省略 `qid`。离线批量检索与在线检索使用同一函数；用于计时的正式 Pipeline 从已经加载的索引重新检索，而不是从此前的 JSONL 回放后把回放时间当成检索延迟。

### 4.6 Prediction 格式（C 输出）

`results/<experiment>/predictions.jsonl`：每题一条最终记录。

```json
{
  "experiment": "E3",
  "qid": "q00001",
  "doc_id": "example.pdf",
  "config_hash": "<hash>",
  "status": "ok",
  "raw_answer": "62%",
  "prediction": "62%",
  "retrieved_chunk_ids": ["E3:<doc_key>:00012"],
  "used_chunk_ids": ["E3:<doc_key>:00012"],
  "retrieved_pages": [4],
  "used_pages": [4],
  "context_tokens_bge": 30,
  "prompt_tokens": 125,
  "completion_tokens": 3,
  "retrieval_ms": 38.2,
  "context_ms": 2.1,
  "generation_ms": 723.1,
  "total_ms": 763.4,
  "retry_count": 0,
  "model": "<resolved model ID>",
  "qa_score": 1.0,
  "error": null
}
```

保存实际 `messages` 或完整证据文本到独立 trace 文件，按 `experiment + qid` 对应，确保后续可重现评分与误差分析。`status` 为 `ok`、`no_evidence`、`retrieval_error`、`generation_error` 或 `parse_error`；有效运行但没有证据时也要记录。无法测量的字段用 null，而非 0。参考答案和证据页从冻结数据集按 `qid` 关联，无须写入发送给模型的对象。

### 4.7 Python 接口约定

以下为统一接口约定（待实现），类型使用普通 Python `dict`、`list` 和 `Path` 即可，不要求先实现复杂的框架。

| 模块 / 负责人 | 函数签名 | 返回及职责 |
| --- | --- | --- |
| `parsing.py` / A | `parse_pdf(pdf_path, doc_id, config) -> dict` | 解析文档，返回可保存的原始 DoclingDocument 与 Blocks 容器 |
| `chunking.py` / A | `build_chunks(parsed, experiment, config) -> list[dict]` | 返回符合 4.4 的 Chunks |
| `dataset.py` / B | `prepare_dataset(config) -> dict` | 输出标准数据集文件、文档清单、manifest |
| `retrieval.py` / B | `build_index(chunks, config) -> Index` | 内存/可缓存的文档级索引 |
| `retrieval.py` / B | `retrieve(index, question, top_k=5) -> dict` | 返回 `hits`、`retrieval_ms`、`status`、`error`；外层 Pipeline 补充 qid 等字段 |
| `retrieval_eval.py` / B | `score_pages(gold_pages, retrieved_pages) -> dict` | 返回 Recall/Hit/Full Coverage，标注合法性由调用方先判断 |
| `generation.py` / C | `build_context(hits, config) -> dict` | 返回证据文本、used_chunk_ids/pages、context_tokens_bge |
| `generation.py` / C | `generate_answer(question, context, config) -> dict` | 返回答案、API usage、生成耗时、状态 |
| `qa_eval.py` / C | `score_answer(answer, prediction, answer_format) -> float` | 官方评分适配 |
| `pipeline.py` / C | `run_question(sample, experiment, config) -> dict` | 调用 B/C 模块执行检索与生成，再评分；向模型仅传问题与证据 |

`Index` 是 B 自己定义的内部对象，C 只使用 B 暴露的函数。解析、切分、索引各自提供缓存读写函数；解析与建库在运行问答前完成。开发时如需增加字段，允许向后兼容的增量修改；删除/重命名已有字段须三人共同确认。

### 4.8 统一配置示例

`configs/midterm.yaml`（C 建立，三人共同确认后冻结正式版本）：

```yaml
seed: 42
paths:
  raw_dir: data/raw
  processed_dir: data/processed
  artifacts_dir: artifacts
  results_dir: results
parser:
  do_ocr: false
  do_table_structure: true
embedding:
  model: BAAI/bge-small-en-v1.5
  batch_size: 32
  normalize: true
  query_prefix: 'Represent this sentence for searching relevant passages: '
chunking:
  max_tokens: 320
  overlap_tokens: 32
  hybrid_merge_peers: true
retrieval:
  top_k: 5
  metric: cosine
  context_budget_bge: 2048
llm:
  model: qwen-flash
  base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
  temperature: 0
  enable_thinking: false
  max_tokens: 256
  timeout_seconds: 60
  retries: 2
experiments: [E1, E2, E3]
```

正式运行另保存数据集 commit、依赖版本、模型 revision、prompt 版本和代码 commit，生成 `config_hash` 时同时包含这些会影响结果的标识。API Key 不写进 YAML。三组共用同一配置文件，实验编号只决定切分策略。

## 5. 开发流程与联调顺序

采用里程碑驱动，而非限定具体日期。三人按任务依赖推进，优先保证端到端闭环，然后补充自定义方法和正式实验。

| 阶段 | A：解析与切分 | B：数据与检索 | C：生成与集成 | 阶段出口 |
| --- | --- | --- | --- | --- |
| M0：初始化 | 安装 Docling，准备解析样例 | 下载数据，输出 dev 文档与问答 | 创建仓库、配置和 mock fixtures，验证 API | 公共格式确定；每人都有可运行测试输入 |
| M1：独立开发 | 解析缓存 + E1 + E2 | mock 索引/检索、页面指标，准备正式子集 | mock 生成、官方评分适配、CLI 骨架 | A/B/C 独立通过最小测试 |
| M2：基线联调 | 提供 dev 的 E1/E2 Chunks | 对接真实 Chunks，输出 Top-5 | 集成 E1/E2，运行 dev 端到端问答 | 两个真实基线能从 PDF 跑到评分 |
| M3：核心方法 | 实现 E3，完成结构单元与表格测试 | 对接 E3 索引；检查三组页码 | E3 接入同一 Pipeline；检查预算和日志 | E1/E2/E3 在 dev 子集全部跑通 |
| M4：正式实验 | 批量解析/切分冻结的正式文档 | 冻结样本并批量建库、检索 | 对三组批量问答、评分与汇总 | 逐题结果齐全、三组口径一致 |
| M5：结果分析 | 切分统计与方法案例 | 检索指标、分组和误差 | 端到端指标、效率及实验总表 | 中期报告完成 |

**启动时的优先顺序：**

1. C 建立共享仓库、配置与最小 fixtures；B 首先给出 2–3 份 PDF 和约 10 题的 dev 清单；A 可使用自己已有的数字原生 PDF 先验证解析器。
2. A 首先实现 E1 并给出真实 Chunk 文件，无需等 E3 完成；B 用 mock Chunks 开发索引与检索，同时开展数据筛选；C 用 mock hits 开发上下文组织、API 和评分。
3. 首次联调仅选一份真实 PDF 和 1–3 道题，排查 `doc_id`、页码、检索文本、模型答案、Token 计数和评分是否一致。
4. 依次扩大至 E1/E2、完整 dev 子集、E3，再冻结正式配置和样本，运行正式实验。

### 5.1 统一运行入口（目标命令）

以下为待实现的 CLI 约定，当前并非已有可运行命令。各模块可保留独立调试脚本，但正式实验统一走此入口。

```bash
# 环境（各成员自行创建 Python 3.11 虚拟环境）
python -m pip install -r requirements.txt

# B：准备数据集（首次下载/路径配置按 README）
python -m src.pipeline prepare --config configs/midterm.yaml

# A：解析一次，三种策略共享缓存
python -m src.pipeline parse --split dev --config configs/midterm.yaml
python -m src.pipeline chunk --split dev --experiment all --config configs/midterm.yaml

# B：建立三组向量索引
python -m src.pipeline index --split dev --experiment all --config configs/midterm.yaml

# C：单样本联调
python -m src.pipeline ask --split dev --qid <实际qid> --experiment E1 --config configs/midterm.yaml

# C：开发集对比（全部阶段接通后）
python -m src.pipeline run --split dev --experiment all --config configs/midterm.yaml
```

正式实验将 `--split dev` 替换为 `--split midterm`，依次执行 `parse`、`chunk`、`index`、`run`，最后运行 `summarize --split midterm` 汇总结果。`--experiment all` 在 `run` 阶段按题目轮换实验次序；其他阶段按实验顺序处理即可。所有输出应按 split 或 run_id 隔离，避免 dev 覆盖正式结果。上述 `results/<experiment>/` 在实际运行中置于 `results/<run_id>/` 下，汇总文件同理。

### 5.2 联调检查

| 检查项 | 负责人 | 验收方式 |
| --- | --- | --- |
| 数据与 PDF 对应 | B | qid、doc_id、文档路径及证据页人工核对 |
| 解析和 Chunk 来源 | A + B | 对照 PDF 抽检真实片段与物理页码 |
| 长度上限 | A + B | 所有正式 Chunk 重新计数，无静默截断 |
| 检索正确性 | B | mock 相似度排序、真实 Top-5 检查 |
| 上下文和生成 | C | 核验实际 Prompt，无参考答案泄漏、无超预算 |
| 评测正确性 | B + C | 已知答案及已知证据页的人工预期与脚本一致 |
| 端到端完整性 | 全体 | 相同 qid 跑通 E1/E2/E3，逐题记录可追溯 |

## 6. 正式实验与结果分析

### 6.1 对比实验控制变量

- 采用冻结的同一批正式样本、同一解析缓存、Embedding、LLM、Prompt、Top-K 和证据预算；只改变 Chunking 策略及其直接带来的元数据增强。
- 记录三组实际 Chunk 数、长度分布、证据长度和页码覆盖情况。E1 的滑窗重叠、E2 的原生增强、E3 的类型感知规则属于各方法定义，因此不能将综合结果归因于某一个孤立因素；必要时后续再做更细粒度消融。
- 正式实验中的方法失败保留在共同样本集合内，失败题问答计 0，页面评测对有效标注且无返回证据的样本计 0。数据标注问题只能按冻结的统一规则处理。
- 正式实验完成前不得依据正式结果针对单组方法反复调参；需要修复实现错误时记录改动，并重新运行受影响的实验（若公共配置改变则三组均重跑）。

<<<<<<< Updated upstream
### 6.2 中期主结果表（`midterm-deepseek` 实测，来源：`results/midterm-deepseek/summary.md`）

| 实验 | 样本数 | Page Recall@5 (%) | QA Score (%) | Strict Acc (%) | P50 延迟 (s) | P95 延迟 (s) | 平均输入 Tokens | 失败数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 | 100 | 63.18 | 25.58 | 24.00 | 0.45 | 0.78 | 1611.52 | 0 |
| E2 | 100 | 64.91 | 19.44 | 18.00 | 0.44 | 0.75 | 995.97 | 0 |
| E3 | 100 | 68.65 | 22.62 | 19.00 | 0.44 | 0.77 | 879.95 | 0 |

另保留 Page Hit@5（E1: 73.47%、E2: 79.59%、E3: 83.67%）、Full Coverage（55.10% / 53.06% / 58.16%）、Context Page Recall（63.18% / 64.91% / 68.65%）、平均输出 Tokens（7.12 / 6.66 / 9.95）、平均检索页数（7.45 / 4.29 / 4.29）、各阶段延迟、有效页码评测样本数（98/100）等指标，完整明细见 `results/midterm-deepseek/summary.csv`。实际生成模型统一使用 DeepSeek `deepseek-chat`（替代原暂定 `qwen-flash`）。
=======
### 6.2 中期主结果表（待填）

| 实验 | 样本数 | Page Recall@5 (%) | QA Score (%) | Strict Acc (%) | P50 延迟 (s) | P95 延迟 (s) | 平均输入 Tokens | 失败数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 | — | — | — | — | — | — | — | — |
| E2 | — | — | — | — | — | — | — | — |
| E3 | — | — | — | — | — | — | — | — |

另保留 Page Hit@5、Context Page Recall、平均输出 Tokens、平均检索页数、各阶段延迟、有效页码评测样本数等辅助指标。用真实结果填表，不预设性能增长幅度。
>>>>>>> Stashed changes

### 6.3 分组分析

建议按 `evidence_sources` 划分纯文本题、含表格题，按有效证据页数划分单页题、跨页题。每个分组报告样本数、Page Recall@5 和 QA Score。不同维度可重叠，同维度分组定义保持固定。样本量较小时仅作为趋势观察。

### 6.4 案例分析

三人分别从各自模块分析，最终合并 3–5 个代表性案例：E3 保留了 E1/E2 中缺失的结构信息；检索证据正确但生成答案错误；页面召回较高但实际段落无关；表头/行列序列化失败或跨页证据不全等。每个案例至少包含：qid、问题、参考答案、三组关键 Chunk/证据页、预测及可能原因。若未观察到某类现象，不强行构造案例。

重点回答：E2 相比 E1 有何变化？E3 相比 E2 的实际差异及收益/代价是什么？当前失败主要来自解析、切分、检索还是生成？本阶段只初步回答 Proposal 的 RQ1；RQ2、RQ3 中涉及上下文扩展的部分留到 E4/E5。

## 7. 中期报告分工与结构

按 2–3 页 PDF 准备一份团队中期报告，最终报告仍按课程要求使用 ACL 官方论文模板。中期阶段重点展示真实进展与结果，不必写成完整的 8 页论文。

| 报告部分 | 内容 | 负责人 |
| --- | --- | --- |
| Progress Summary | 项目目标、技术架构、已完成模块与 E1/E2/E3 定义 | A/B/C 各自提供模块摘要，C 整合 |
| Preliminary Results | 数据集范围、统一配置、主实验表及代表性结果 | B 提供数据/检索结果，C 提供问答/效率结果，A 提供切分案例 |
| Challenges | 解析、标注页码、检索及生成问题与处理情况 | 全体 |
| Plan Adjustment | 与 Proposal 相比的调整：中期文本/表格子集、具体技术方案、评分适配 | 全体 |
| Next Steps | E4/E5、层级上下文扩展、完整实验及 Demo | 全体 |
| Individual Contributions | 实际代码、实验、结果分析和报告贡献 | 每人独立填写，C 汇总 |

建议正文分配：第 1 页介绍目标、架构及实现进展；第 2 页展示实验设置、主结果和关键分析；第 3 页补充局限、调整、下一步及贡献（如篇幅压缩，可将三部分合为 2 页）。只填真实完成情况，不把计划中的模块写成已完成。

## 8. 中期验收清单

### 成员 A

<<<<<<< Updated upstream
- [x] Docling 解析缓存可复用，关键文档元素和页码可追溯。
- [x] E1、E2、E3 均可生成统一格式 Chunk，长度校验通过。
- [x] 完成真实文档切分统计（`artifacts/reports/midterm/inspection.md`）及典型对比案例（`results/cases.md`）。
- [x] 向 B 提供全部正式文档的三组 Chunk 文件，异常有明确记录。

### 成员 B

- [x] 固定数据集版本、dev 与正式子集（`data/processed/`），已通过 `pypdfium2` 核验 1-based 物理页码口径并过滤无文字层 PDF（记录见 `results/spot_check.md`）。
- [x] 三组文档级索引构建完成，Top-5 检索接口通过测试。
- [x] 输出三组页面级指标、分组结果（`results/midterm-deepseek/summary.csv`）及检索成功/失败案例（`results/cases.md`）。
- [x] 向 C 提供真实检索接口、冻结样本与评测脚本。

### 成员 C

- [x] 同一套生成接口、Prompt、预算控制和评分逻辑支持三组实验。
- [x] CLI 可完成真实样本端到端问答，结果含证据及效率数据。
- [x] 完成三组正式实验及主结果表，逐题预测与异常可追溯（`results/midterm-deepseek/`）。
- [x] README 说明运行流程；[ ] 完成 2–3 页中期报告整合（待人工撰写排版）。

### 全体

- [x] 三组正式结果使用相同样本与公共配置，记录实际版本和样本数。
- [x] 对比结果和分析真实、准确，明确已有技术与团队自主实现的边界。
- [ ] 完成 2–3 页中期报告并最终人工目视抽检 PDF，列明三人实际贡献；核对课程最终提交通知。
=======
- [ ] Docling 解析缓存可复用，关键文档元素和页码可追溯。
- [ ] E1、E2、E3 均可生成统一格式 Chunk，长度校验通过。
- [ ] 完成真实文档切分统计及至少两个有代表性的比较案例。
- [ ] 向 B 提供全部正式文档的三组 Chunk 文件，异常有明确记录。

### 成员 B

- [ ] 固定数据集版本、dev 与正式子集，页码口径经抽检确认。
- [ ] 三组文档级索引构建完成，Top-5 检索接口通过测试。
- [ ] 输出三组页面级指标、分组结果及相关检索案例。
- [ ] 向 C 提供真实检索接口、冻结样本与评测脚本。

### 成员 C

- [ ] 同一套生成接口、Prompt、预算控制和评分逻辑支持三组实验。
- [ ] CLI 可完成真实样本端到端问答，结果含证据及效率数据。
- [ ] 完成三组正式实验及主结果表，逐题预测与异常可追溯。
- [ ] README 说明运行流程，完成中期报告整合。

### 全体

- [ ] 三组正式结果使用相同样本与公共配置，记录实际版本和样本数。
- [ ] 对比结果和分析真实、准确，明确已有技术与团队自主实现的边界。
- [ ] 完成 2–3 页中期报告，列明三人实际贡献；核对课程最终提交通知。
>>>>>>> Stashed changes

## 9. 参考资料

- 课程《自然语言处理课程大作业要求》，Phase 2: Midterm Milestone，及项目原 Proposal（第 1–2 页技术路线、实验设计、分工）。
- [MMLongBench-Doc：官方代码与数据](https://github.com/mayubo2333/MMLongBench-Doc)；[论文（NeurIPS 2024）](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ae0e43289bffea0c1fa34633fc608e92-Abstract-Datasets_and_Benchmarks_Track.html)；[官方评分实现](https://github.com/mayubo2333/MMLongBench-Doc/blob/main/eval/eval_score.py)。
- [Docling：Chunking 技术说明](https://docling-project.github.io/docling/concepts/chunking/)；[HybridChunker 使用示例](https://docling-project.github.io/docling/_generated/examples/hybrid_chunking/)；[高级解析配置](https://docling-project.github.io/docling/usage/advanced_options/)。
- [BGE-small-en-v1.5：模型说明与检索示例](https://huggingface.co/BAAI/bge-small-en-v1.5)。
- [阿里云百炼：OpenAI 兼容接口](https://help.aliyun.com/zh/model-studio/qwen-api-via-openai-chat-completions)；[非思考模式设置](https://help.aliyun.com/zh/model-studio/deep-thinking)。

> 本说明书为中期实施设计，不代表已完成的系统或实验结果。技术参数、样本规模及 E3 策略是当前统一开发默认方案；实际依赖兼容性、数据字段、API 可用性和算法效果需在 M0–M3 验证，正式实验前冻结版本与配置。
