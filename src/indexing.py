"""用检索文本构建 NumPy 向量索引，按余弦相似度精确检索。"""

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from .artifacts import EXPERIMENTS, atomic_path, read_documents
from .chunking import DEFAULT_MODEL


BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def _load_model(model):
    """三组实验共用同一套权重，注入编码器时无需导入模型依赖。"""
    from transformers import AutoModel, AutoTokenizer

    return AutoTokenizer.from_pretrained(model), AutoModel.from_pretrained(model).eval()


def _transformer_vectors(texts, model, batch_size=32):
    import torch

    tokenizer, encoder = _load_model(model)
    batches = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            inputs = tokenizer(texts[start:start + batch_size], padding=True,
                               truncation=True, return_tensors="pt")
            # BGE 用首个特殊 Token（CLS）的隐藏状态表示整段文本。
            vectors = encoder(**inputs).last_hidden_state[:, 0, :]
            batches.append(vectors.float().cpu().numpy())
    return np.concatenate(batches)


def _encode(texts, model, embedder, batch_size=32):
    """建索引和查询使用相同的编码、校验与 L2 归一化逻辑。"""
    if embedder is None:
        options = {"batch_size": batch_size} if batch_size != 32 else {}
        vectors = _transformer_vectors(texts, model, **options)
    else:
        vectors = getattr(embedder, "encode", embedder)(texts)
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(texts) or vectors.shape[1] == 0:
        raise ValueError("编码器必须为每条文本返回一个等长的非空向量")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("编码器返回了零向量或非有限值，无法计算余弦相似度")
    return vectors / norms


class VectorIndex:
    """片段和单位向量按行一一对应，同分时按 chunk_id 排序。"""

    def __init__(self, experiment, chunks, vectors, model, embedder):
        self.experiment = experiment
        self.chunks = chunks
        self.vectors = vectors
        self.model = model
        self.embedder = embedder
        self._by_doc = defaultdict(list)
        for i, chunk in enumerate(chunks):
            self._by_doc[chunk["doc_id"]].append(i)

    def search(self, query, top_k=5, doc_id=None, *, query_prefix=None):
        """返回指定文档或全库中最相似的片段，保留原始字段并附上 score。"""
        if not query.strip():
            raise ValueError("检索问题不能为空")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k 必须为正整数")
        indices = range(len(self.chunks)) if doc_id is None else self._by_doc.get(doc_id)
        if not indices:
            return []
        vectors = self.vectors if doc_id is None else self.vectors[indices]
        if query_prefix is not None:
            query = query_prefix + query
        elif self.model == DEFAULT_MODEL and self.embedder is None:
            query = BGE_QUERY_PREFIX + query
        query_vector = _encode([query], self.model, self.embedder)[0]
        if len(query_vector) != vectors.shape[1]:
            raise ValueError("查询向量与索引维度不一致，请使用建索引时的编码器")
        scores = np.clip(vectors @ query_vector, -1, 1)
        ranked = np.argsort(-scores, kind="stable")[:top_k]
        return [{**self.chunks[indices[i]], "rank": rank, "score": float(scores[i])}
                for rank, i in enumerate(ranked, 1)]


def _index_path(indexes_dir, experiment):
    if experiment not in EXPERIMENTS:
        raise ValueError(f"未知实验编号 {experiment}")
    return Path(indexes_dir) / experiment / "index.npz"


def build_index(experiment, chunks_dir="artifacts/chunks", indexes_dir="artifacts/indexes",
                *, model=DEFAULT_MODEL, embedder=None, doc_ids=None, batch_size=32,
                token_counter=None, max_tokens=320):
    """构建并原子保存单组索引。自定义编码器可提供 encode(texts) 或直接传入函数。"""
    path = _index_path(indexes_dir, experiment)
    if doc_ids is not None:
        doc_ids = set(doc_ids)
        if not doc_ids:
            raise ValueError("建索引的文档集合不能为空")
    documents = read_documents(chunks_dir, experiment=experiment, doc_ids=doc_ids)
    chunks = [row for _, rows in documents for row in rows]
    if doc_ids is not None:
        missing = doc_ids - {row["doc_id"] for row in chunks}
        if missing:
            raise ValueError(f"{experiment} 缺少文档片段 {sorted(missing)}")
    if not chunks:
        raise ValueError(f"{Path(chunks_dir) / experiment} 没有可索引的片段")
    seen = set()
    for row in chunks:
        chunk_id = row.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id.strip() or chunk_id in seen:
            raise ValueError(f"{experiment} 中的 chunk_id 缺失或重复，片段 {chunk_id}")
        seen.add(chunk_id)
        text = row.get("retrieval_text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{chunk_id} 缺少有效的 retrieval_text")
        if token_counter is not None and token_counter(text) > max_tokens:
            raise ValueError(f"{chunk_id} 超过 {max_tokens} Token，拒绝截断建索引")
    chunks.sort(key=lambda row: row["chunk_id"])
    texts = [row["retrieval_text"] for row in chunks]
    # 不把外部编码器误记为默认 BGE，也不序列化可执行对象。
    if embedder is not None:
        model = None
    vectors = _encode(texts, model, embedder, batch_size)
    metadata = {"experiment": experiment, "model": model, "chunks": chunks}
    with atomic_path(path) as staged:
        np.savez_compressed(staged, vectors=vectors,
                            metadata=json.dumps(metadata, ensure_ascii=False).encode("utf-8"))
    return VectorIndex(experiment, chunks, vectors, model, embedder)


def load_index(experiment, indexes_dir="artifacts/indexes", *, embedder=None):
    """加载单文件索引，默认沿用构建时的模型名称。"""
    path = _index_path(indexes_dir, experiment)
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(data["metadata"].item())
        vectors = data["vectors"]
    chunks, model = metadata["chunks"], metadata["model"]
    if metadata["experiment"] != experiment or vectors.ndim != 2 or len(vectors) != len(chunks):
        raise ValueError(f"{path} 的实验编号或向量数量与片段不符")
    if model is None and embedder is None:
        raise ValueError("此索引使用了自定义编码器，加载时请传入相同的 embedder")
    return VectorIndex(experiment, chunks, vectors, model, embedder)


def add_search_options(parser):
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    parser.add_argument("--indexes-dir", type=Path, default=Path("artifacts/indexes"))
    parser.add_argument("--doc-id", help="只检索指定文档")
    parser.add_argument("--top-k", type=int, default=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="建索引，默认处理全部实验")
    build.add_argument("--experiment", choices=EXPERIMENTS)
    build.add_argument("--chunks-dir", type=Path, default=Path("artifacts/chunks"))
    build.add_argument("--indexes-dir", type=Path, default=Path("artifacts/indexes"))
    build.add_argument("--model", default=DEFAULT_MODEL)
    search = commands.add_parser("search", help="检索片段")
    search.add_argument("query")
    add_search_options(search)
    args = parser.parse_args()
    try:
        if args.command == "build":
            for experiment in ([args.experiment] if args.experiment else EXPERIMENTS):
                index = build_index(experiment, args.chunks_dir, args.indexes_dir, model=args.model)
                path = _index_path(args.indexes_dir, experiment)
                print(f"已保存 {path}，共 {len(index.chunks)} 个片段")
        else:
            index = load_index(args.experiment, args.indexes_dir)
            hits = index.search(args.query, args.top_k, args.doc_id)
            print(json.dumps(hits, ensure_ascii=False, indent=2))
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
