# 复杂 PDF 的结构感知检索问答

<<<<<<< Updated upstream
《自然语言处理》课程小组作业。成员 A 用 Docling 解析 PDF，再用三种方式生成带来源页码的片段。成员 B 准备数据集、抽检结构块和片段并建立向量索引。成员 C 用统一流水线比较三组实验的证据覆盖、问答质量和在线开销。
=======
《自然语言处理》课程小组作业。已包含 A 的 PDF 解析与切分，以及 C 的问答、评测与实验入口。真实在线实验还依赖 B 的数据集与检索模块。文末提供 C 的独立测试和联调命令。
>>>>>>> Stashed changes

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

从 [MMLongBench-Doc 官方仓库](https://github.com/mayubo2333/MMLongBench-Doc)（或 [Hugging Face 数据集](https://huggingface.co/datasets/yubo2333/MMLongBench-Doc)，全量约 662 MB、135 份 PDF）获取 `data/samples.json` 和 `data/documents/`，放到本地 `data/raw/` 下：

```bash
mkdir -p data/raw
git clone --depth 1 https://github.com/mayubo2333/MMLongBench-Doc.git data/raw/_repo
mv data/raw/_repo/data/samples.json data/raw/samples.json
mv data/raw/_repo/data/documents data/raw/documents
rm -rf data/raw/_repo
```

> **注意**：`data/raw/` 已加入 `.gitignore`，**请勿将原始 PDF 提交到本仓库**。若发现 PDF 文件只有百余字节且首行包含 `git-lfs`，说明只拉到了 LFS 指针，需在原仓库目录先执行 `git lfs pull`。仓库中已提交冻结的 `data/processed/`（仅含问题列表与元信息，不含 PDF）；如需重新抽样，可在项目根目录运行以下命令（或用 `--raw-dir` 指定本地目录）：

```bash
.venv/bin/python -m src.dataset --config configs/midterm.yaml
```

默认用种子 42 按文档划分。dev 上限为 3 份文档、10 题，midterm 上限为 30 份文档、100 题。可在 YAML 的 `dataset` 下调整，或传入 `--seed`、`--dev-docs`、`--dev-questions`、`--midterm-docs`、`--midterm-questions`。仅保留有答案且证据全部来自文本或表格的题目。合格数据不足时按实际数量输出。

默认写入 `data/processed/`，可用 `--processed-dir` 覆盖。相对路径以仓库根目录为准。

- `documents.jsonl` 列出两组用到的 PDF、文档 ID、ID 哈希及物理页数。
- `dev.jsonl` 和 `midterm.jsonl` 可通过 `src.dataset.load_dataset(split, processed_dir)` 读取。原始页码保存在 `evidence_pages_raw` 中。页码缺失、格式错误或越界时，题目仍参与问答，`page_eval_valid=false` 表示跳过页面评测。
- `manifest.json` 记录标注文件 SHA-256、抽样参数、实际分布、排除原因和文档哈希检查结果。`excluded` 每题只统计一个排除原因，`unsupported_sources` 分别统计每个不支持的标签涉及多少题。

准备阶段只检查物理页码范围，正式评测前仍需对照原文抽检。要记录数据集版本，可在 `configs/midterm.yaml` 的 `dataset.commit` 填入取得数据时的 Git 提交号。

## 中期实验统一入口

`python -m src.pipeline` 使用上述 dev 和 midterm 数据集。原有单模块 CLI 全部保留，用于单份 PDF 调试、结构抽检、全库检索和带引用问答。`src.eval` 继续读取自定义的 `gold_pages`、`gold_answer`，指标见下文。中期实验请用 `src.pipeline` 生成短答案及 MMLongBench-Doc 评分。

从仓库根目录执行以下命令。各子命令默认读取 `configs/midterm.yaml`，可在子命令后用 `--config` 替换。已有冻结的 `data/processed/` 时可跳过 `prepare`。

```bash
source .venv/bin/activate
python -m src.pipeline prepare --config configs/midterm.yaml
python -m src.pipeline parse --split dev
python -m src.pipeline chunk --split dev --experiment all
python -m src.pipeline index --split dev --experiment all
```

三个离线阶段只处理该 split 涉及的文档。`parse` 复用已有的 Docling 文档和结构块，PDF 或解析配置变化后用 `--force` 重新解析。切分或模型变化后重新运行相应的 `chunk` 和 `index`。分组索引写入 `artifacts/indexes/<split>/<experiment>/index.npz`，离线耗时单独保存在 `artifacts/reports/<split>/`。未建分组索引时，问答也能读取单模块 CLI 创建的全库索引。检索始终限定题目所属的 `doc_id`。

### 单题与批量问答

运行前参照 `.env.example` 创建 `.env` 并填写 `OPENAI_API_KEY`（`configs/midterm.yaml` 默认配置为 DeepSeek `deepseek-chat`，端点 `https://api.deepseek.com/v1`，`enable_thinking: null`）。程序读取已导出的环境变量，不自动加载 `.env`，运行前请在终端执行 `set -a && source .env && set +a`。如改用百炼等其他服务，可按需设置 `DASHSCOPE_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`（程序依次回退到 `OPENAI_*` 与 YAML 的 `llm` 配置）。请核对密钥与端点相匹配，避免在 YAML 或仓库中保存密钥。默认温度为 0，最多输出 256 Tokens；`enable_thinking` 为 `null` 时不在请求中附带该字段。

```bash
qid=$(python -c 'from src.dataset import load_dataset; print(load_dataset("dev")[0]["qid"])')
python -m src.pipeline ask --split dev --qid "$qid" --experiment E1
python -m src.pipeline run --split dev --experiment all --run-id dev-01
# 中断后补跑
python -m src.pipeline run --split dev --experiment all --run-id dev-01 --resume
# 无需重新调用模型
python -m src.pipeline summarize --run-id dev-01
```

- 正式实验将 `parse` 到 `run` 的 `--split` 改为 `midterm` 并使用新的运行名。`chunk`、`index`、`run` 可单选 E1、E2、E3，默认执行全部实验。批跑按冻结题序轮换 E1/E2/E3、E2/E3/E1、E3/E1/E2，串行请求。
- `ask` 输出 JSON，含答案、实际证据 `used_chunks` 和来源页 `used_pages`。默认检索前 5 块，按排名装入完整块，编号、页码和正文共用 2048 BGE Tokens。超限块跳过，继续尝试后续块。模型只收到统一提示词、证据和问题。来源页表示提供给模型的材料，不能视为经核实的逐句引用。
- `run` 默认用 split 和时间戳命名。指定 `--resume` 时以 `(experiment, qid, config_hash)` 跳过已落盘的预测，包括已记录的失败。更改模型、检索配置、题集或代码版本会形成新配置，分别汇总。`summarize --split midterm` 和省略运行名的续跑会选取该 split 最近更新的运行。

### 结果与统计口径

`results/<run_id>/run.json` 记录配置、版本和切分统计。各实验目录下的 `retrieval.jsonl` 保存原始 Top-K 命中，`predictions.jsonl` 保存原始及清洗后的答案、使用的片段 ID 与页码、评分、延迟和重试信息。`traces/<qid>.json` 保存实际 `messages`，未请求时为空列表。更换配置后同题的旧消息保留在 `traces/<旧配置哈希>/`。这些文件含文档内容，请按数据许可管理。

`summary.csv` 和 `summary.md` 按实验、配置分别列出总体、纯文本、含表格、单页和跨页结果。CSV 中 `_pct` 表示百分数，`_ms` 表示毫秒。空白或 — 表示缺测。

- Page Recall@K、Page Hit@K 和 Full Coverage 基于检索页并集，Context Page Recall 基于实际装入的页。`page_eval_valid=false` 的题仍计入总体和来源组问答得分，跳过页面指标和单页、跨页分组。
- QA Score 是逐题得分的平均值，Strict Accuracy 只统计满分题。短答案直接按 [MMLongBench-Doc 单题评分函数](https://github.com/mayubo2333/MMLongBench-Doc/blob/d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384/eval/eval_score.py) 适配评分，省略官方独立模型抽取步骤。字符串和列表可有部分得分。
- 解析、检索或生成失败保留题目并记零分。无证据时跳过 API 并输出 `Not answerable`，汇总的失败数包含无证据题，另列其数量。默认对超时、网络错误、429 和 5xx 最多重试两次，重试率按至少重试一次的题数除以总题数。
- 检索、生成和在线总延迟的 P50/P95 只统计 `ok` 题。生成耗时含重试等待，总耗时不含加载索引及评分。平均输入、输出 Token 各自仅统计成功请求中 API 实际返回的用量。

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

<<<<<<< Updated upstream
单元测试使用 NumPy、PyYAML 和 pypdfium2，在临时目录生成小型 PDF，并模拟编码器、分词器和问答服务，无需下载数据集、模型或设置密钥。自定义编码器可通过 `build_index` 和 `load_index` 的 `embedder` 参数传入，两处须使用相同的编码器。编码器接收文本列表并返回二维向量数组。`src.qa` 的 `llm(messages)` 应返回形如 `{"answer":"Method A","chunk_ids":["E3:…:00001"]}` 的 JSON 字符串。中期入口 `src.pipeline.main(argv, embedder=..., token_counter=..., client=...)` 可注入离线实现，`token_counter(text)` 返回完整证据的 Token 数，`client(**kwargs)` 接收 Chat Completions 请求参数，返回模拟响应。

### 离线复核三组预测

已提交的冻结数据和预测可直接复核，只需 NumPy 和 PyYAML。以下命令不调用模型，不需要原始 PDF 或向量索引。

```bash
python -m src.pipeline audit --run-id dev-deepseek
python -m src.pipeline audit --run-id midterm-deepseek
```

程序核对运行记录中的数据集哈希、三组配置标识、题号及文档归属，重算答案得分、分组与页面指标。发现缺题、重复或得分不一致时停止。通过后在对应运行目录生成 qa_cases.md，逐题列出参考答案、预测、得分、实际使用页码和片段 ID。复核依据已保存的预测，不能验证原始片段正文或 API 调用。
=======
## 成员 C · 问答与评测

在项目根目录运行。离线自测只需要 PyYAML，不消耗 API 额度。模拟分词按空白计数，模拟模型读取证据首行，第三题故意无证据。任何模拟指标都不能用于论文或实验主表。

```bash
python -m pip install PyYAML
python -m unittest discover -s tests -p test_task_c.py
python -m src.pipeline ask --mock --qid q1 --experiment E1
python -m src.pipeline run --mock
python -m src.pipeline summarize --mock
```

真实联调使用 Python 3.11，运行 `python -m pip install -r requirements.txt` 并安装 B 模块依赖。通过本机环境安全设置 DASHSCOPE_API_KEY，可选 LLM_BASE_URL 和 LLM_MODEL。程序不自动加载 .env。真实 ask/run 会向配置的服务发送问题和证据并可能计费。先锁定模型版本并确认数据允许发送。

默认配置为 configs/midterm.yaml，可用 --config 指定副本。B 需提供 src.dataset.prepare_dataset(config)、src.retrieval.build_index(chunks,config) 和 retrieve(index,question,top_k)，数据格式见开发计划第 4 节。index 的磁盘缓存由 B 管理，run 在计时前调用 build_index 获取内存索引。若仅有 B 的文件，可先用最后一条回放命令，目录下按 E1/E2/E3 放置 retrieval.jsonl，仍需 processed 下的同名数据集。回放不测在线总延迟。

```bash
python -m src.pipeline prepare
python -m src.pipeline parse --split dev
python -m src.pipeline chunk --split dev --experiment all
python -m src.pipeline index --split dev --experiment all
python -m src.pipeline ask --split dev --qid q00001 --experiment E1
python -m src.pipeline run --split dev --experiment all
python -m src.pipeline summarize --split dev
python -m src.pipeline run --split dev --replay path/to/retrieval_root
```

将 q00001 换成有效题号。先抽查至少 10 道 dev 预测和实际消息，再冻结 manifest、依赖、embedding.revision、LLM 快照和代码，将 dev 换为 midterm 重跑各阶段。若要修复评分后重新实验，代码变更会创建新的运行目录。相同配置重复 run 跳过已记录题目，包括失败题。只运行部分实验时汇总仅含选中组，完成三组后再 summarize。

结果在 results/{mock,dev,midterm}/ 下，回放另加 replay 层。latest 指向最近批次。每组含 retrieval.jsonl、trace.jsonl 和 predictions.jsonl。runs.jsonl 记录配置、版本和哈希。summary.csv 汇总总体指标，groups.csv 分文本/表格及单页/多页，qa_cases.md 按题对照。切分数量、平均长度及离线阶段时间来自统一入口产生的 offline.jsonl，请在同一配置下连续执行各阶段。

页面指标按计划第 3.2 节在有效标注上计算。QA 宏平均和满分率均含失败题，非 ok 计失败。成功样本延迟采用最近秩百分位，阶段均值和用量忽略缺失值。retry_pct 为发生重试的题目占全部题目的百分比。来源页表示提供给模型的证据。评分复用 [MMLongBench-Doc 单题函数](https://github.com/mayubo2333/MMLongBench-Doc/blob/d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384/eval/eval_score.py)，移除调试输出和动态求值，直接评短答案，省略官方额外抽取模型。
>>>>>>> Stashed changes
