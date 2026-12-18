import os
from pathlib import Path

s = (Path(os.environ["JINA_MODEL_DIR"]) / "rerank.py").read_text()
assert s.count("query: {query}{QUERY_EMBED_TOKEN}") == 1
s = s.replace("query: {query}{QUERY_EMBED_TOKEN}", "query: {query}")
s = (
    s[: s.index("    # Ranking instruction")]
    + s[s.index("    return _SYSTEM_PROMPT") :]
)
s = (
    s.replace("expected = n_docs + 2", "expected = n_docs + 1")
    .replace("compact[1:-1]", "compact[:-1]")
    .replace("exactly 2 rerank_tokens", "exactly 1 rerank_token")
)
assert "expected = n_docs + 1" in s and "doc_hidden = compact[:-1]" in s
Path(__file__).with_name("rag_template.py").write_text(s)
