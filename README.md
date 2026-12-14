# 面向复杂 PDF 的结构感知检索问答

《自然语言处理》课程小组项目。给定一份 PDF 和一个问题，系统先从该文档检索相关片段，再根据片段生成英文短答案，并返回实际提供给模型的证据和 PDF 页码。

中期实验让三种切分策略共用数据集、Docling 解析、BGE 向量检索和问答模型。

| 实验 | 切分方式 |
| --- | --- |
| E1 | 把内容按阅读顺序拼接，再按固定长度滑窗切分，相邻片段重叠 32 个内容 Token。 |
| E2 | 用 Docling 自带的 HybridChunker 切分，保留其生成的标题等上下文。 |
| E3 | 在章节内合并相邻正文，长表格按数据行分组，尽量让每段保留表头和关联说明。 |

## 项目结构

| 路径 | 用途 |
| --- | --- |
| `src/pipeline.py` | 中期实验统一入口，负责准备数据、解析、切分、索引、问答、汇总和复核。 |
| `src/parsing.py`、`src/chunking.py`、`src/inspect_chunks.py` | PDF 解析、三组切分和片段抽检。 |
| `src/dataset.py`、`src/indexing.py` | 数据筛选、向量索引和文档内检索。 |
| `src/generation.py`、`src/qa_eval.py` | 证据预算、短答案生成及 MMLongBench-Doc 评分与汇总。 |
| `src/qa.py`、`src/eval.py` | 单模块调试入口，可生成带片段引用的回答或评估自定义样本。 |
| [`configs/`](configs/) | 中期配置，包括切分预算、检索参数和模型。 |
| [`data/processed/`](data/processed/) | 已冻结的开发集和正式集、文档清单及数据清单。 |
| [`results/`](results/) | 已提交的两轮实验预测、汇总、逐题复核和抽检记录。 |
| [`tests/`](tests/)、[`docs/`](docs/) | 离线测试、开发计划和早期报告草稿。 |

`data/raw/` 存放原始数据，`artifacts/` 存放解析缓存、片段、索引和离线报告。Git 会忽略这些目录、本地 `.env` 和 `doc/` 里的 PDF。仓库已有的实验摘要和预测可直接查阅。

## 环境配置

使用 Python 3.11。以下命令在仓库根目录执行，依赖按 CPU 环境安装。

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --torch-backend cpu -r requirements.txt
source .venv/bin/activate
```

实际问答默认使用 [中期配置](configs/midterm.yaml) 中的 DeepSeek `deepseek-chat`。执行 `cp .env.example .env`，填入自己的 `OPENAI_API_KEY`，然后用 `set -a`、`source .env`、`set +a` 将变量导入当前终端。`OPENAI_BASE_URL` 和 `OPENAI_MODEL` 可覆盖 YAML 默认值。只有 `ask` 和 `run` 的实际生成会调用问答服务。

## 运行步骤

### 1. 准备数据

从 MMLongBench-Doc 获取 PDF，按 `data/processed/documents.jsonl` 的路径放到 `data/raw/documents/`。从 Git 拉取数据时，如果 `.pdf` 仍是 Git LFS 指针，先在数据源仓库执行 `git lfs pull`。冻结的开发集有 **3 份文档、8 题**，正式集有 **30 份文档、100 题**。两组按文档隔离，题目有答案且证据来自文本或表格。[MMLongBench-Doc 数据源](https://github.com/mayubo2333/MMLongBench-Doc) · [冻结数据清单](data/processed/manifest.json)

复现实验时直接使用已提交的冻结数据。若需要重新抽样，把原始标注放到 `data/raw/samples.json`，再执行 `python -m src.pipeline prepare`。这会按配置重新生成 `data/processed/` 中的数据文件。各子命令可用 `--config` 指向自己的配置副本。

### 2. 解析、切分、建索引

```bash
python -m src.pipeline parse --split dev
python -m src.pipeline chunk --split dev --experiment all
python -m src.pipeline index --split dev --experiment all
```

首次运行会下载 Docling 解析模型和 BGE 分词器及编码模型。Docling 默认关闭 OCR、开启表格结构识别。`parse` 会复用已有解析缓存，PDF 或解析配置变化后可加 `--force`。调整切分或编码模型后，重新生成相应的片段和索引。

输出依次位于 `artifacts/parsed/`、`artifacts/chunks/<实验>/` 和 `artifacts/indexes/<数据集>/<实验>/`，离线阶段报告在 `artifacts/reports/<数据集>/`。片段的 `retrieval_text` 用于建索引和组织证据，`pages` 按原 PDF 的物理页序从 1 开始。每段最多 320 个 BGE Token，包含特殊 Token。

仅调试一份 PDF 时，可用 `python -m src.parsing doc/example.pdf` 和 `python -m src.chunking example.pdf --experiment E3`。建索引前可用 `python -m src.inspect_chunks` 查看结构块和片段的页码分布。抽检时对照原文核对标题、表格和跨页正文。[三份 PDF 的抽检记录](results/spot_check.md)

### 3. 单题验证和批量问答

```bash
qid=$(python -c 'from src.dataset import load_dataset; print(load_dataset("dev")[0]["qid"])')
python -m src.pipeline ask --split dev --qid "$qid" --experiment E1
python -m src.pipeline run --split dev --experiment all --run-id dev-local
```

检索限定在题目所属的 PDF 内，默认取前 5 段。证据带编号和页码，在 2048 个 BGE Token 预算内按检索顺序装入。单题命令输出答案、实际使用的片段 `used_chunks` 和来源页 `used_pages`。

跑正式集时，把解析到问答步骤的 `--split` 都改为 `midterm`，并换一个运行名，例如 `midterm-local`。批跑中断后，重跑原 `run` 命令并加 `--resume`，同配置下已记录的题目会被跳过。每次运行的配置、预测和汇总写在 `results/<运行名>/`。本地检索记录和实际发送给模型的消息也保存在该次运行目录。

### 4. 离线汇总与复核

```bash
python -m src.pipeline summarize --run-id midterm-deepseek
python -m src.pipeline audit --run-id midterm-deepseek
python -m unittest discover -s tests -v
```

`summarize` 从现有预测重建 `summary.csv` 和 `summary.md`。`audit` 对照冻结数据检查三种实验的题号、文档、配置和得分，并生成逐题对照 `qa_cases.md`。把运行名换成 `dev-deepseek` 可复核开发集。测试使用小型样本及模拟服务。这三个命令均可离线执行。

## 实验结果与分析

正式集每组评测 100 题，其中 98 题的页码标注有效。三组实际使用的问答模型为 `deepseek-chat`。Page Recall@5 衡量前 5 个片段覆盖了多少参考页，QA Score 是按答案类型评分后的逐题平均分，Strict Accuracy 是获得满分的题目比例。在线 P50 为成功题的总耗时中位数。[正式集完整汇总](results/midterm-deepseek/summary.md)

| 实验 | Page Recall@5 | QA Score | Strict Accuracy | 在线 P50 | 平均输入 Token |
| --- | ---: | ---: | ---: | ---: | ---: |
| E1 | 63.18% | **25.58%** | **24.00%** | 450.48 ms | 1611.52 |
| E2 | 64.91% | 19.44% | 18.00% | 437.18 ms | 995.97 |
| E3 | **68.65%** | 22.62% | 19.00% | 443.54 ms | **879.95** |

E3 的页码召回最高，平均输入 Token 最少。在含表格的题目中，E3 的 Page Recall@5 为 64.87%，E2 为 60.29%。E1 的总体问答分数最高。代表性案例显示，找到正确页后，模型仍可能缺少同页邻接内容或跨页表格行，导致答案错误或无法回答。[代表性案例](results/cases.md)

更多结果见 [开发集汇总](results/dev-deepseek/summary.md)、[正式集逐题复核](results/midterm-deepseek/qa_cases.md) 和 [正式集 CSV](results/midterm-deepseek/summary.csv)。

## 本次仓库整理

- 统一 `src.pipeline` 的实验入口、生成接口和评分口径，以已提交的 DeepSeek 实验为基准。
- 将开发计划和早期报告草稿归入 `docs/`，把冻结数据、历史实验结果和本地生成文件放在各自目录。
