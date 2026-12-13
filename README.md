# 复杂 PDF 的结构感知检索问答

《自然语言处理》课程小组作业。本仓库当前实现成员 A 负责的部分：用 Docling 解析 PDF，再用三种方式生成带来源页码的片段，供后续检索和问答使用。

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

## 输出与对接

- `artifacts/parsed/` 保存原始 Docling JSON 和按阅读顺序排列的结构块 JSONL。
- `artifacts/chunks/E1/`、`E2/`、`E3/` 保存三组切分结果。各组格式一致，每份文档一个 JSONL 文件，文件名由文档 ID 生成。
- 建索引和组织问答上下文时，使用 `retrieval_text`。`pages` 保存从 1 开始的 PDF 来源页码，`chunk_id` 用于追踪片段。`token_count` 含特殊 Token，上限为 320。
- **成员 B**：建索引前，至少抽检 3 份 PDF。对照原文核对标题层级、表格行列和跨页正文的来源页码。

PDF 和生成缓存保存在本地。用 `example.pdf` 验证时，E1、E2、E3 分别生成了 36、56、54 个片段，最长均为 320 Token。

## 测试

```bash
.venv/bin/python -m unittest discover -s tests -p test_chunking.py
```
