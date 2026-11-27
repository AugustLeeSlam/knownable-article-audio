"""Build one verified group of already published English article recordings."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import subprocess
import time
from zipfile import ZipFile, ZIP_STORED

import lameenc
import numpy as np
import onnxruntime as ort
from kokoro_onnx import Kokoro
from article_text import extract, fetch_published, fingerprint

RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
MODELS = {"kokoro-v1.0.int8.onnx": "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb",
          "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"}
ROOT = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_model(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in MODELS.items():
        target = folder / name
        if not target.is_file() or sha(target) != digest:
            temporary = folder / (name + ".part")
            subprocess.run(["curl","--fail","--silent","--show-error","--location","--retry","3",
                            "--output",str(temporary),RELEASE + name],check=True)
            if sha(temporary) != digest:
                raise ValueError("Downloaded model digest mismatch for " + name)
            temporary.replace(target)
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 3
    settings.inter_op_num_threads = 1
    session = ort.InferenceSession(str(folder/"kokoro-v1.0.int8.onnx"), settings, providers=["CPUExecutionProvider"])
    return Kokoro.from_session(session,str(folder/"voices-v1.0.bin"))


def write_audio(speaker, lines, path):
    encoder = lameenc.Encoder()
    encoder.set_channels(1)
    encoder.set_in_sample_rate(24000)
    encoder.set_bit_rate(64)
    encoder.set_quality(2)
    style = speaker.get_voice_style("bf_emma")
    samples = 0
    cues = []
    # Raw LAME CBR streams carry no gapless header. Their decoded timeline
    # includes 576 encoder samples and 529 decoder samples before input PCM.
    def milliseconds(position):
        return round((position + 1105) * 1000 / 24000)

    with path.open("wb") as out:
        for i,line in enumerate(lines):
            start = samples
            # Preserve the known local pronunciations for two proper names.
            text = re.sub(r"\bReem Island\b","Ream Island",line)
            text = re.sub(r"\bSheikha Fatima\b","Sheikha Faatima",text)
            sounds = speaker.tokenizer.phonemize(text,"en-gb")
            for phrase in speaker._split_phonemes(sounds):
                for chunk in re.findall(r".{1,500}(?:\s+|$)|.{1,500}",phrase):
                    if not speaker.tokenizer.tokenize(chunk):
                        continue
                    wave,rate = speaker.create(chunk,voice=style,is_phonemes=True)
                    if rate != 24000 or wave.size == 0 or not np.isfinite(wave).all():
                        raise ValueError("Synthesis returned invalid samples")
                    pcm=(np.clip(wave,-1,1)*32767).astype("<i2")
                    out.write(encoder.encode(pcm.tobytes()))
                    samples += pcm.size
            if start == samples:
                raise ValueError("No speech generated for a narrative block")
            cues.append({"startMs": milliseconds(start), "endMs": milliseconds(samples), "text": line})
            if i+1<len(lines):
                out.write(encoder.encode(bytes(10080*2)))
                samples += 10080
        out.write(encoder.flush())
    encoded=path.read_bytes()
    if len(encoded)%192 or not encoded or any(encoded[i:i+3]!=b"\xff\xf3\x84" or encoded[i+3]>>6!=3 for i in range(0,len(encoded),192)):
        raise ValueError("MP3 frame validation failed")
    if samples < 24000 or abs(len(encoded)/8000 - samples/24000)>0.15:
        raise ValueError("MP3 duration does not match synthesized speech")
    return samples / 24000, cues


def article(entry):
    for attempt in range(3):
        try:
            lines=extract(fetch_published(entry["slug"]),entry["slug"],entry["kind"])
            break
        except OSError:
            if attempt==2: raise
            time.sleep(3*(attempt+1))
    if fingerprint(lines) != entry["spokenSha256"]:
        raise ValueError("Published text changed: "+entry["slug"])
    return lines


def run(shard, models, output, check_only):
    items=json.loads((ROOT/"catalogue.json").read_text(encoding="utf8"))
    entries=[entry for entry in items if entry["shard"]==shard]
    if not entries:
        raise ValueError("No entries for shard "+str(shard))
    output.mkdir(parents=True,exist_ok=True)
    speaker=None
    receipts=[]
    for entry in entries:
        lines=article(entry)
        slug=entry["slug"]
        if check_only:
            print("Verified public text",slug,flush=True)
            continue
        if speaker is None:
            speaker=load_model(models)
        temp=output/(slug+".part")
        seconds,_=write_audio(speaker,lines,temp)
        digest=sha(temp)
        path=output/f"{slug}.{digest[:12]}.mp3"
        temp.replace(path)
        receipts.append({"slug":slug,"spokenSha256":entry["spokenSha256"],"audioSha256":digest,"file":path.name,
                         "seconds":round(seconds,3),"voice":"bf_emma"})
        print(f"Rendered {len(receipts)}/{len(entries)}: {slug} ({seconds:.1f}s)",flush=True)
    if not check_only:
        bundle=output/f"audio-{shard:02d}.zip"
        with ZipFile(bundle,"w",compression=ZIP_STORED) as archive:
            archive.writestr("receipts.json",json.dumps(receipts,indent=2)+"\n")
            for item in receipts:
                archive.write(output/item["file"],item["file"])
        print("Bundle",bundle.name,sha(bundle),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard",required=True,type=int,choices=range(16))
    parser.add_argument("--models",type=Path,default=Path(".models"))
    parser.add_argument("--output",type=Path,default=Path("output"))
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    run(args.shard,args.models,args.output,args.check_only)
