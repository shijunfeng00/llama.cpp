import atexit
import json
import os
import queue
import signal
import struct
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

os.environ["JINA_SELECT_OUTPUTS"] = "1"
from rag_template import GGUFReranker

bin = Path(os.environ["JINA_WORKER"]).resolve()
mode = sys.argv[1]
if mode not in ("BF16", "Q4", "Q4KV8"):
    raise ValueError("unknown mode")
model = Path(os.environ["JINA_MODEL_DIR"]) / (
    "control-BF16.gguf" if mode == "BF16" else "jina-reranker-v3.5-Q4_K_M.gguf"
)
if not model.is_file() or not bin.exists():
    raise FileNotFoundError(model)
rank = GGUFReranker(
    model_path=str(model),
    projector_path=str(model.parent / "projector.safetensors"),
    llama_embedding_path=str(bin),
    tokenizer_path=str(model.parent / "tokenizer.json"),
    n_gpu_layers=99,
)

import numpy as np

cmd = [
    str(bin),
    "-m",
    str(model),
    "--pooling",
    "none",
    "--embd-normalize",
    "-1",
    "-c",
    "12288",
    "-b",
    "12288",
    "--attention",
    "causal",
    "-ub",
    "512",
    "-fa",
    "on",
    "--fit",
    "off",
    "-ngl",
    "99",
    "-t",
    "4",
    "-tb",
    "4",
    "--verbosity",
    "4",
]
if mode == "Q4KV8":
    cmd += ["-ctk", "q8_0", "-ctv", "q8_0"]

workers = int(sys.argv[2])

cmd[cmd.index("-ub") + 1] = sys.argv[3]
import concurrent.futures as cf

bs = int(sys.argv[5])
if bs not in (1, 4) or workers not in range(1, 5):
    raise ValueError("invalid worker or batch count")
cmd += ["--parallel", str(bs)]
for k in ("-b", "-c"):
    cmd[cmd.index(k) + 1] = str(bs * 12288)

ps = []


def close():
    for w in ps:
        w.stdin.close()
        try:
            w.wait(timeout=8)
        except subprocess.TimeoutExpired:
            w.terminate()


atexit.register(close)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
for i in range(workers):
    w = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=open(sys.argv[4] + str(i) + ".detail", "w"),
    )
    ps.append(w)
local = threading.local()


def encode(prompt):
    local.ids = rank._tok.encode(prompt).ids
    return local.ids


rank._tokenize_prompt = encode
jobs = queue.Queue()


def dispatch(w):
    while True:
        batch = [jobs.get()]
        until = time.monotonic() + 0.005
        while len(batch) < bs:
            try:
                batch.append(jobs.get(timeout=max(0, until - time.monotonic())))
            except queue.Empty:
                break
        try:
            start = time.perf_counter()
            sizes = [sum(t in (151670, 151671) for t in ids) for ids, _ in batch]
            if bs > 1:
                w.stdin.write(struct.pack("<I", len(batch)))
            for ids, _ in batch:
                w.stdin.write(
                    struct.pack("<I", len(ids)) + np.asarray(ids, dtype="<i4").tobytes()
                )
            w.stdin.flush()
            n, d = struct.unpack("<II", w.stdout.read(8))
            if d != 1024 or n != sum(sizes):
                raise ValueError("shape")
            a = np.frombuffer(w.stdout.read(n * d * 4), dtype="<f4").reshape(n, d)
            print(
                len(batch),
                sum(len(ids) for ids, _ in batch),
                round(time.perf_counter() - start, 6),
                flush=True,
            )
            i = 0
            for (_, future), size in zip(batch, sizes):
                future.set_result(a[i : i + size])
                i += size
        except Exception as exc:
            for _, future in batch:
                if not future.done():
                    future.set_exception(exc)


for w in ps:
    threading.Thread(target=dispatch, args=(w,), daemon=True).start()


def hidden(prompt, ctx_size):
    ids = local.ids
    if not 0 < len(ids) <= 12288:
        raise ValueError("context")
    f = cf.Future()
    jobs.put((ids, f))
    return f.result(timeout=100)


rank._get_hidden_states = hidden
name = "jinaai/jina-reranker-v3.5"
gate = threading.BoundedSemaphore(24)
for _ in ps:
    rank.rerank(query="test", documents=["document one", "document two"])


class Server(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(90)

    def log_message(self, *args):
        pass

    def send(self, x, status=200):
        b = json.dumps(x, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path != "/heartbeat":
            return self.send({}, 404)
        self.send(dict(model=name, success=all(w.poll() is None for w in ps)))

    def do_POST(self):
        if not gate.acquire(False):
            return self.send(dict(error="busy"), 429)
        try:
            self.process_request_body()
        finally:
            gate.release()

    def process_request_body(self):
        if self.path != "/rerank":
            return self.send({}, 404)
        try:
            n = int(self.headers["Content-Length"])
            if not 0 < n <= 4194304:
                raise ValueError()
            x = json.loads(self.rfile.read(n))
            if not isinstance(x, dict):
                raise ValueError()
            if (
                x.get("model", name) != name
                or not isinstance(x["documents"], list)
                or not x["documents"]
            ):
                raise ValueError()
            top = x.get("top_n")
            if top is not None and (type(top) != int or top < 1):
                raise ValueError()
            if not isinstance(x["query"], str) or not all(
                isinstance(d, str) for d in x["documents"]
            ):
                raise ValueError()
            r = rank.rerank(query=x["query"], documents=x["documents"], top_n=top)
            self.send(
                dict(
                    model=name,
                    results=[
                        dict(
                            index=int(v["index"]),
                            relevance_score=float(v["relevance_score"]),
                        )
                        for v in r
                    ],
                )
            )
        except (ValueError, TypeError, KeyError):
            self.send(dict(error="invalid input or context length"), 400)
        except Exception as e:
            self.send(dict(error=type(e).__name__), 500)


class Host(ThreadingHTTPServer):
    request_queue_size = 64


with Host(("127.0.0.1", 19949), Server) as server:
    server.serve_forever()
