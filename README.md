# 复杂 PDF 的结构感知检索问答

《自然语言处理》课程小组作业。成员 A 用 Docling 解析 PDF，再用三种方式生成带来源页码的片段。成员 B 抽检结构块和片段后建立向量索引，后续用同一批问题比较三组实验的检索、问答和引用质量。

- **E1 固定长度切分**：按阅读顺序拼接内容，再用滑窗切分，相邻片段重叠 32 个内容 Token。
- **E2 Docling HybridChunker**：使用 Docling 自带的结构化切分，并保留它为检索文本提供的上下文。
- **E3 自定义结构感知切分**：正文在同一章节内合并，长表格按数据行切分，分段时尽量保留表头。

## 快速运行

需要 Python 3.11 和 `uv`。在项目根目录执行以下命令，安装 CPU 版依赖。

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --torch-backend cpu -r requirements.txt
```

把一份有文字层的 PDF 放到 `doc/example.pdf`。下面先解析一次，再生成三组片段。首次运行会下载 Docling 解析模型和 BGE 分词器。

```bash
.venv/bin/python -m src.parsing doc/example.pdf

for experiment in E1 E2 E3; do
  .venv/bin/python -m src.chunking example.pdf --experiment "$experiment" || break
done
```

换用其他 PDF 时，把解析命令里的路径和切分命令里的文件名换成对应值。解析时也可以用 `--doc-id` 指定 ID，切分时传入同一个 ID。

## 准备中期数据集

从 [MMLongBench-Doc 官方仓库](https://github.com/mayubo2333/MMLongBench-Doc) 的同一提交取得 `data/samples.json` 和 `data/documents/`（使用 Git LFS 时先拉取 PDF 实体），放到 `data/raw/` 下。也可以用 `--raw-dir` 直接指定含这两项的目录。在项目根目录运行以下命令即可生成数据集。

```bash
.venv/bin/python -m src.dataset --config configs/midterm.yaml
```

默认用种子 42 按文档划分。dev 上限为 3 份文档、10 题，midterm 上限为 15 份文档、100 题。可在 YAML 的 `dataset` 下调整，或传入 `--seed`、`--dev-docs`、`--dev-questions`、`--midterm-docs`、`--midterm-questions`。仅保留有答案且证据全部来自文本或表格的题目。合格数据不足时按实际数量输出。

默认写入 `data/processed/`，可用 `--processed-dir` 覆盖。相对路径以仓库根目录为准。

- `documents.jsonl` 列出两组用到的 PDF、文档 ID、ID 哈希及物理页数。
- `dev.jsonl` 和 `midterm.jsonl` 可通过 `src.dataset.load_dataset(split, processed_dir)` 读取。原始页码保存在 `evidence_pages_raw` 中。页码缺失、格式错误或越界时，题目仍参与问答，`page_eval_valid=false` 表示跳过页面评测。
- `manifest.json` 记录标注文件 SHA-256、抽样参数、实际分布、排除原因和文档哈希检查结果。`excluded` 每题只统计一个排除原因，`unsupported_sources` 分别统计每个不支持的标签涉及多少题。

本阶段只检查物理页码范围，正式评测前仍需对照原文抽检。下文的 `src.eval` 仍使用 `gold_pages` 和 `gold_answer`，暂不能直接读取这两组问答。

## 输出与对接

- `artifacts/parsed/` 保存原始 Docling JSON 和按阅读顺序排列的结构块 JSONL。
- `artifacts/chunks/E1/`、`E2/`、`E3/` 保存三组切分结果。各组格式一致，每份文档一个 JSONL 文件，文件名由文档 ID 生成。
- 建索引和组织问答上下文时，使用 `retrieval_text`。`pages` 保存从 1 开始的 PDF 来源页码，`chunk_id` 用于追踪片段。`token_count` 含特殊 Token，上限为 320。
- **成员 B**：建索引前，至少抽检 3 份 PDF。对照原文核对标题层级、表格行列和跨页正文的来源页码。

PDF 和生成缓存保存在本地。用 `example.pdf` 验证时，E1、E2、E3 分别生成了 36、56、54 个片段，最长均为 320 Token。

## 抽检结构块和片段

对每份 PDF 重复上面的解析和切分步骤。下面的文件名是文档 ID 示例，使用自定义 ID 时请相应替换。省略 `--doc-id` 会扫描全部文档，也可只传一个 ID。

```bash
.venv/bin/python -m src.inspect_chunks --doc-id example.pdf report.pdf paper.pdf \
  --markdown artifacts/reports/inspection.md --json artifacts/reports/inspection.json
```

终端直接显示报告，两个保存选项均可省略。建索引前请打开至少 3 份原文逐项核对。

1. 比较标题路径样本与原文的父子标题，检查正文、列表、图注数量及无页码块。
2. 对照表头、数据行数、列数和跨页标记。行数不含表头。缺少行级来源时只能确认表格所在的页码集合。
3. 用跨页块的首尾文字定位原文，再比较各组片段的页码覆盖、Token 长度和来源粒度。缺页和额外页都以结构块页码并集为基准。遇到差异时请回查原文，例如仅含标题的页可能没有进入正文片段。

## 建索引和检索

```bash
.venv/bin/python -m src.indexing build
.venv/bin/python -m src.indexing search "Which method scored highest?" \
  --experiment E3 --doc-id example.pdf --top-k 5
```

默认构建 E1、E2、E3，也可用 `build --experiment E2` 单独重建。首次使用需下载 `BAAI/bge-small-en-v1.5` 权重。片段直接编码 `retrieval_text`，默认 BGE 查询加上 `Represent this sentence for searching relevant passages: ` 前缀。模型取 CLS 向量，查询和片段均做 L2 归一化，NumPy 按余弦相似度降序返回结果，同分按 `chunk_id` 排序。

每组将向量、模型名和完整片段原子写入 `artifacts/indexes/{E1,E2,E3}/index.npz`。片段或模型变更后请重建对应索引。可用 `build --model` 指定其他模型名或本地目录。检索和问答默认返回最多 5 个片段的结果，省略 `--doc-id` 时检索该实验的全部文档。

## 带来源的问答

在运行环境中设置 `OPENAI_API_KEY` 和 `OPENAI_MODEL`。使用兼容服务时，将 `OPENAI_BASE_URL` 设为服务根地址（默认 `https://api.openai.com/v1`），程序会追加 `/chat/completions`。请勿将密钥写入仓库。问答会把问题、命中片段的检索文本和来源信息发给配置的服务。

```bash
.venv/bin/python -m src.qa "Which method scored highest?" \
  --experiment E3 --doc-id example.pdf --top-k 5
```

结果为 JSON。`answer` 含文档 ID、来源页码和片段 ID，`answer_text` 仅含正文。`citations` 只保留模型选中的有效片段，按检索排名去重，并附相似度和标题路径。页码只取自原片段，缺失时标为“页码未知”。未检索到片段或无法核实任何引用时，程序返回证据不足和空引用列表。

## 对比评测

将人工核对过的问题写到 `data/eval.jsonl`，每行一个 JSON 对象。以下仅示范格式，实际问题、答案与页码需来自对应 PDF。

```jsonl
{"qid":"q01","question":"Which method scored highest?","doc_id":"example.pdf","gold_pages":[4],"gold_answer":"Method A","category":"table"}
{"qid":"q02","question":"How many samples were excluded?","doc_id":"report.pdf","gold_pages":[6,7],"gold_answer":"12","category":"cross_page"}
```

`qid` 为唯一字符串，`question` 和 `doc_id` 必填，`gold_pages` 为非空的正整数列表，按 PDF 实际页序从 1 开始。`category` 可填 `table`、`cross_page`、`section` 等，省略时归入 `general`。仅 `--qa` 要求提供字符串 `gold_answer`。

```bash
# 仅检索，无需问答服务或密钥
.venv/bin/python -m src.eval data/eval.jsonl --top-k 5 \
  --json artifacts/reports/retrieval.json --markdown artifacts/reports/retrieval.md

# 复用每题的检索结果生成答案，会调用问答服务
.venv/bin/python -m src.eval data/eval.jsonl --top-k 5 --qa \
  --json artifacts/reports/qa.json --markdown artifacts/reports/qa.md
```

三组实验均限定在题目指定的文档内检索，参考答案和参考页只用于评分。终端和 Markdown 按总体及类别列出各指标的逐题平均值，JSON 另存每题的排名结果、分数和可选问答输出。

| 指标 | 单题计算方法 |
|---|---|
| Page Hit@K | 前 K 个片段的页码并集与参考页有交集记 1，否则记 0 |
| Page Recall@K | 命中的不同参考页数除以不同参考页总数 |
| MRR@K | 首个命中任一参考页的片段排名的倒数，前 K 个都未命中记 0 |
| Token F1 | 按重复次数统计正文与参考答案的共同 Token 数，乘 2 后除以双方 Token 数之和 |
| Exact Match（EM） | 归一化后的 Token 序列完全相同记 1 |
| 引用页码命中率 | 实际引用的片段中有任一页命中参考页记 1 |

后 3 项仅在 `--qa` 下计算。正文和参考答案先做 Unicode NFKC 归一化并忽略大小写，汉字按字、其他文字按词计分，保留数字的符号、小数和百分号。无有效引用的回答计 0 分。跨页片段会贡献其所有来源页，页码命中本身不能保证找到了正确的句子或表格行。

## 测试

```bash
.venv/bin/python -m unittest discover -s tests -v
```

单元测试使用 NumPy、PyYAML 和 pypdfium2，在临时目录生成小型 PDF，并模拟编码器和问答服务，无需下载数据集、模型或设置密钥。自定义编码器可通过 `build_index` 和 `load_index` 的 `embedder` 参数传入，两处须使用相同的编码器。编码器接收文本列表并返回二维向量数组。问答的 `llm(messages)` 应返回形如 `{"answer":"Method A","chunk_ids":["E3:…:00001"]}` 的 JSON 字符串。
