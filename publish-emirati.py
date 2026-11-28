import base64
import concurrent.futures
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import urllib.request

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ROOT = Path(os.environ["RUNNER_TEMP"]) / "emirati-editor"
ROOT.mkdir(exist_ok=True)
REV = "7ea3060b0878d56dc14325b24daadd18de7a943c"
WEIGHTS = {"VoxCPM2-Q8_0.gguf": "b09cd3afab454f23922632fd474aa0d5d667e128e8bf36e81e77ec7e71fac64b",
           "mmproj-VoxCPM2-BF16.gguf": "2d0be367461d11e12a8544487491936a8f1d61d70d5313bb25dd50a4693be2ee"}
WHISPER = "536b0662742c02347bc0e980a01041f333bce120"
PILOT = "nawayef-homes-east-hill-type-01-read-area-and-circulation"


def fetch(task):
    repo, rev, name = task
    target = ROOT / ("model" if repo.startswith("ggml") else "align") / name
    target.parent.mkdir(exist_ok=True)
    if not target.is_file():
        subprocess.run(["curl", "-fLsS", "--retry", "5", "--retry-all-errors", "--max-time", "600",
                        f"https://huggingface.co/{repo}/resolve/{rev}/{name}", "-o", str(target)], check=True)
    if name in WEIGHTS:
        with target.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != WEIGHTS[name]:
                raise RuntimeError("Invalid weights: " + name)
    return target


def main():
    tasks = [("ggml-org/VoxCPM2-GGUF", REV, n) for n in WEIGHTS]
    tasks += [("Systran/faster-whisper-small", WHISPER, n) for n in ["model.bin","config.json","tokenizer.json","vocabulary.txt"]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, tasks))
    if sys.argv[1:] == ["prepare"]:
        return
    secure = Path("emirati-reference.sealed").read_bytes()
    key = base64.b64decode(os.environ.pop("EMIRATI_REFERENCE_KEY_V1"))
    ref = ROOT / "approved.wav"
    ref.write_bytes(AESGCM(key).decrypt(secure[:12], secure[12:], b"knownable-approved-emirati-editor-v1"))
    name = "llama-b12823-bin-ubuntu-x64.tar.gz"
    tar = ROOT / name
    subprocess.run(["curl", "-fLsS", "--retry", "4", "https://github.com/ggml-org/llama.cpp/releases/download/b12823/" + name, "-o", str(tar)], check=True)
    with tar.open("rb") as src:
        assert hashlib.file_digest(src, "sha256").hexdigest() == "7f5a7c2ea9fe5b4ec3ef2af1ece4841f7dd9d82d07f8f96e6f0b4ac4ec46e16e"
    with tarfile.open(tar) as archive:
        archive.extractall(ROOT, filter="data")
    server = next(ROOT.glob("*/llama-server"))
    env = {**os.environ, "LD_LIBRARY_PATH": str(server.parent), "OPENBLAS_NUM_THREADS": "1"}
    with (ROOT / "server.log").open("w") as log:
        proc = subprocess.Popen([str(server), "-m", str(ROOT / "model/VoxCPM2-Q8_0.gguf"),
                                 "-mm", str(ROOT / "model/mmproj-VoxCPM2-BF16.gguf"), "--host", "127.0.0.1",
                                 "--port", "8917", "-np", "1", "-c", "2048", "-t", "4", "-ngl", "0"],
                                env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if proc.poll() is not None:raise RuntimeError("Speech server stopped")
                try:
                    if urllib.request.urlopen("http://127.0.0.1:8917/health",timeout=2).status == 200:break
                except OSError:
                    time.sleep(1)
            else:raise RuntimeError("Speech server never became ready")
            edition = json.loads(Path("manuscripts.json").read_text())
            args = sys.argv[1:]
            if args == ["pilot"]:
                edition = {PILOT: edition[PILOT]}
            else:
                group, shard, count = args[0], int(args[1]), int(args[2])
                if group in {"text", "figures"}:
                    edition = {slug: paragraphs for slug, paragraphs in edition.items()
                               if bool(re.search(r"\d", " ".join(paragraphs))) == (group == "figures")}
                    if group == "figures":
                        edition.pop(PILOT, None)
                elif group != "all":
                    raise ValueError("Unknown edition selection")
                batches = [[] for _ in range(count)]
                weights = [0]*count
                for slug, paragraphs in sorted(edition.items(), key=lambda kv: -sum(map(len,kv[1]))):
                    index = min(range(count), key=weights.__getitem__)
                    batches[index].append(slug)
                    weights[index] += sum(map(len, paragraphs))
                edition = {s:edition[s] for s in batches[shard]}
            selected = ROOT / "assigned.json"; selected.write_text(json.dumps(edition,ensure_ascii=False))
            print("Synthesis ready;",len(edition),"article(s)", flush=True)
            subprocess.run([sys.executable,"render-emirati-article.py",str(selected),str(ref),str(ROOT/"align"),"recordings","--continue-on-error"],check=True,env=env)
        finally:
            proc.terminate()
            proc.wait(timeout=20)
            if sys.exc_info()[0]:
                log.flush()
                print((ROOT/"server.log").read_text()[-2000:])


if __name__ == "__main__":
    main()
