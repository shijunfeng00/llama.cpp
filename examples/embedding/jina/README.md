# Experimental Jina v3.5 listwise worker

Linux x86-64, little endian. Based on the SWA and embedding work in
[littlewine's PR 26286](https://github.com/ggml-org/llama.cpp/pull/26286),
adapted for ggml-org/llama.cpp 0e66caddc718cfabf35b7c04c4097a8cfa26eb4e.
Uses the upstream Qwen3 attention graph. The worker uses raw marker rows,
not the pairwise reranking endpoint of llama-server.

Build with CMake, CUDA 12.8 and a CUDA architecture matching your GPU.
Use a fresh build directory. Example for a 4090 from the repo root:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j6 --target llama-embedding
export JINA_WORKER="$PWD/build/bin/llama-embedding"
export JINA_MODEL_DIR=/absolute/path/to/verified/model
python examples/embedding/jina/prepare.py
python examples/embedding/jina/serve.py Q4 1 512 local 4
```

Use Python 3.11 with torch, numpy, tokenizers and safetensors. Supply the trusted
[model snapshot](https://huggingface.co/jinaai/jina-reranker-v3.5-GGUF/tree/884f7c67aa3ac24edb89064da8c7bfd03f4a90f5)
with rerank.py, tokenizer.json, projector.safetensors and jina-reranker-v3.5-Q4_K_M.gguf.
The preparation step adapts that Python module to the single-query-marker RAG
template. The generated module is imported as executable code. Review the source
and pin its revision. Do not use an untrusted upload as model input code.

Arguments in order: mode (Q4, Q4KV8 or BF16, with control-BF16.gguf for BF16),
worker count (1-4), physical microbatch token limit, log prefix, and max simultaneous
sequences per worker (1 or 4). Each worker loads a separate copy. A 5 ms batching
window applies to BS4. Each sequence has an independent position range and 12288
tokens of context. A logical batch runs to completion before new requests are
admitted on that worker. This does not implement continuous slot refill.

Loopback only, port 19949. GET /heartbeat or POST /rerank with JSON
`{"query":"inspection","documents":["fruit","inspection record"],"top_n":1}`.
String documents only. Input over the per-block limit may fail.
No authentication, supervisor, automatic retries or worker replacement.
Do not expose directly or use for production traffic.

JINA_SELECT_OUTPUTS is set only by the wrapper for its child processes. Leave it
unset for standard llama.cpp tools. Marker IDs 151670/151671 are specific to
this tokenizer. Pipe frames use a uint32 sequence count for BS4 only, then a
uint32 length and int32 token IDs per sequence. Replies contain uint32 row
count, uint32 width, and row-major float32 embeddings in original input order.
