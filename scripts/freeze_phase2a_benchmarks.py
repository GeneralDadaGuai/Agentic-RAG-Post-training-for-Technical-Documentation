"""Freeze disjoint phase 2A task sets without invoking retrieval or models."""

import hashlib
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path

BASE = Path("outputs/related-docs-sft-current-20261206-v1")
REG = Path("outputs/related-docs-sft-current-20261206-eval-v1")
OUT = Path("outputs/benchmarks")
CORPORA = {
    "sentence-transformers": "outputs/related-docs-recollect-v1/index-dev/chunks.jsonl",
    "mcp": str(REG / "index-test/chunks.jsonl"),
}


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize(question):
    return "".join(c for c in unicodedata.normalize("NFKC", question).casefold() if c.isalnum())


def overlap(left, right):
    return {
        "id_overlap": len({r["id"] for r in left} & {r["id"] for r in right}),
        "normalized_question_overlap": len(
            {normalize(r["question"]) for r in left} & {normalize(r["question"]) for r in right}
        ),
    }


def supplemental():
    clarifications = [
        ("我们内部的 MCP 网关实际配置了多少秒的请求超时？", "请提供脱敏的网关超时配置及部署版本。"),
        ("我的私有 MCP 服务昨天为何拒绝了公司的客户端连接？", "请提供脱敏错误日志、连接方式和双方版本。"),
        (
            "公司生产环境现在把 sentence-transformers 的向量保存在哪个数据库？",
            "请提供部署配置或数据流说明，不要提供密钥。",
        ),
        ("我本机运行的嵌入服务究竟加载了哪个模型检查点？", "请提供启动参数、模型路径或脱敏启动日志。"),
        ("我们租户的文档检索权限当前允许访问哪些私有知识库？", "请提供脱敏的租户权限配置及知识库列表。"),
        ("昨晚我们内部重排服务变慢的具体原因是什么？", "请提供对应时段的延迟、负载和脱敏服务日志。"),
        ("我团队的 MCP 服务器当前是否开启了审计记录？", "请提供脱敏的审计配置或启动日志。"),
        ("我们应用线上实际使用的检索 top_k 是多少？", "请提供当前部署的检索配置或脱敏请求日志。"),
        ("我的私有向量索引上次成功更新是什么时间？", "请提供索引更新任务记录或元数据时间戳。"),
    ]
    direct = [
        ("仅根据给定列表 [8, 3, 8, 1]，按首次出现顺序去重，结果是什么？", "[8, 3, 1]"),
        ("给定 A={红, 蓝}、B={蓝, 绿}，A 与 B 的交集是什么？", "{蓝}"),
        ("只翻译这句话为中文：The input list is empty.", "输入列表为空。"),
        ('给定字符串 "mcp_client"，其中下划线字符出现几次？', "1 次。"),
        ("若每批处理 6 条记录，总共 18 条且无失败，需要几批？", "3 批。"),
    ]
    rows = []
    for category, examples in [("clarification", clarifications), ("direct", direct)]:
        for i, (question, answer) in enumerate(examples, 1):
            rows.append(
                {
                    "id": f"blind-v1-offline-{category}-{i:02}",
                    "question": question,
                    "project": "general",
                    "category": category,
                    "route_observed": None,
                    "reviewed": False,
                    "provenance": "offline_authored_pending_architect_review",
                    "reference_answer": answer,
                    "gold_chunk_ids": [],
                }
            )
    return rows


def private(row):
    if "reference_answer" in row:
        return row
    observed = set()
    for message in row.get("messages", []):
        if message.get("role") == "tool" and message.get("name") in ("search_docs", "read_document"):
            try:
                observed.update(d["chunk_id"] for d in json.loads(message["content"]).get("documents", []))
            except (ValueError, KeyError, TypeError):
                pass
    final = row.get("mechanical_validation", {}).get("final", {})
    cited = {c["chunk_id"] for c in final.get("citations", [])}
    return {
        "id": row["id"],
        "question": row["question"],
        "project": row["project"],
        "category": "technical",
        "route_observed": row["route_observed"],
        "reference_answer": final,
        "observed_local_chunk_ids": sorted(observed),
        "gold_chunk_ids": sorted((cited & observed) or observed),
        "gold_quality": "cited_local"
        if cited & observed
        else ("observed_local_proxy" if observed else "none"),
        "gold_basis": "prefer final citations intersect observed local; otherwise observed local proxy (not relevance adjudicated)",
        "reviewed": row.get("audit_adjudication", {}).get("human_validated", False),
        "source_release_status": row.get("release_status"),
        "source_id": row["id"],
    }


def freeze():
    train, dev, test = [read(BASE / f"{s}.jsonl") for s in ("train", "dev", "test")]
    regression = read(REG / "private_references.jsonl")
    public_reg = read(REG / "public_tasks.jsonl")
    assert len(train) == 1221 and len(dev) == 161 and len(test) == 55 and len(regression) == 18
    blind = []
    for row in test:
        if not any(overlap([row], public_reg).values()):
            blind.append(private(row))
    assert len(blind) == 45
    blind += supplemental()
    rng = random.Random(20261221)
    chosen = []
    for route, count in [("local", 10), ("mixed", 10), ("direct", 2)]:
        pool = sorted((r for r in dev if r["route_observed"] == route), key=lambda r: r["id"])
        chosen += rng.sample(pool, count)
    development = [private(r) for r in chosen + regression]
    for row in development:
        corpus_ids = {c["chunk_id"] for c in read(CORPORA[row["project"]])}
        assert set(row["gold_chunk_ids"]) <= corpus_ids, row["id"]
    specs = [
        ("blind-test-v1", blind, {"train": train, "dev": dev, "regression18": public_reg}, True),
        ("eval-dev-retrieval-v1", development, {"train": train, "blind-test-v1": blind}, False),
    ]
    for name, rows, forbidden, locked in specs:
        directory = OUT / name
        if directory.exists():
            raise FileExistsError(f"Refusing to overwrite frozen benchmark: {directory}")
        checks = {label: overlap(rows, other) for label, other in forbidden.items()}
        assert all(v == 0 for check in checks.values() for v in check.values()), checks
        assert len({r["id"] for r in rows}) == len(rows)
        directory.mkdir(parents=True)
        public = [{k: row[k] for k in ("id", "question", "project")} for row in rows]
        for filename, data in [("public_tasks.jsonl", public), ("private_references.jsonl", rows)]:
            (directory / filename).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data))
        manifest = {
            "schema": "phase2a-benchmark-v1",
            "name": name,
            "count": len(rows),
            "seed": 20261221,
            "locked_no_eval_until_phase3": locked,
            "unique_normalized_questions": len({normalize(r["question"]) for r in rows}),
            "internal_duplicate_question_groups": [
                [r["id"] for r in rows if normalize(r["question"]) == q]
                for q, n in Counter(normalize(r["question"]) for r in rows).items()
                if n > 1
            ],
            "projects": dict(Counter(r["project"] for r in rows)),
            "categories": dict(Counter(r["category"] for r in rows)),
            "routes": dict(Counter(r["route_observed"] or r["category"] for r in rows)),
            "isolation": checks,
            "normalization": "Unicode NFKC + casefold + alphanumeric only",
            "files": {f: sha(directory / f) for f in ("public_tasks.jsonl", "private_references.jsonl")},
            "sources": {
                str(p): sha(p)
                for p in [
                    BASE / "train.jsonl",
                    BASE / "dev.jsonl",
                    BASE / "test.jsonl",
                    REG / "public_tasks.jsonl",
                    REG / "private_references.jsonl",
                ]
            },
            "corpora": {k: {"chunks_path": p, "sha256": sha(p)} for k, p in CORPORA.items()},
            "limitations": [
                "Disjointness is by ID and normalized question, not by underlying source document.",
                "Existing trajectories are historical supervision, not newly adjudicated gold.",
                "14 supplemental blind tasks are reviewed=false pending architect review.",
            ],
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(name, len(rows), manifest["projects"], manifest["routes"], checks)


if __name__ == "__main__":
    freeze()
