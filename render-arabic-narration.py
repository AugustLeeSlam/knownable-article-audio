"""Render Arabic MP3s and real phoneme-derived word cues from the published Arabic edition."""
import argparse
import concurrent.futures
import difflib
import functools
import hashlib
import json
from pathlib import Path
import time

import lameenc
import numpy as np
import onnxruntime as ort
import regex as re
from piper import PiperVoice, SynthesisConfig

VOICE = None
CONFIG = SynthesisConfig(length_scale=1.04, noise_scale=0.55, noise_w_scale=0.65, volume=0.86)
WORD = re.compile(r"(?i)https?://\S+|www\.\S+|[\p{L}\p{N}][\p{L}\p{M}\p{N}]*(?:[’'.-][\p{L}\p{N}][\p{L}\p{M}\p{N}]*)*")
LEXICAL = re.compile(r"[\p{L}\p{M}\p{N}\p{Sk}]|[ˈˌː]")
BOUNDARY = re.compile(r"(?<=[.!؟!?؛])\s+")
REVISION = "emirati-v1"


def configure(model):
    global VOICE
    original = ort.SessionOptions

    def session_options():
        options = original()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        return options

    ort.SessionOptions = session_options
    try:
        VOICE = PiperVoice.load(model, include_alignments=True)
    finally:
        ort.SessionOptions = original


def utf16_offset(text, index):
    return len(text[:index].encode("utf-16-le")) // 2


@functools.lru_cache(maxsize=16000)
def phonemes(word):
    return [p for sentence in VOICE.phonemize(word) for p in sentence if LEXICAL.search(p)]


def split_text(text):
    # Generate sentence-sized passages, preserving every manuscript character.
    # Long, punctuation-free paragraphs are split only at whitespace.
    start = 0
    for sentence in BOUNDARY.split(text):
        while len(sentence) > 310 and (cut := sentence.rfind(" ", 0, 310)) > 0:
            yield sentence[:cut], start
            start += cut + 1
            sentence = sentence[cut + 1:]
        if sentence:
            yield sentence, start
        start += len(sentence)
        while start < len(text) and text[start].isspace():
            start += 1


def align(spoken, origins, actual, start):
    expected, owners, words = [], [], []
    for match in WORD.finditer(spoken):
        token = match[0]
        if token.lower().startswith(("http://", "https://", "www.")):
            continue
        sounds = phonemes(token)
        if not sounds:
            continue
        expected.extend(sounds)
        owners.extend([len(words)] * len(sounds))
        words.append((origins[match.start()], origins[match.end()]))
    spans = [[] for _ in words]
    sound = [p for p, _, _ in actual]
    for a, b, length in difflib.SequenceMatcher(None, expected, sound, autojunk=False).get_matching_blocks():
        for i in range(length):
            spans[owners[a + i]].append(actual[b + i][1:])
    rate = VOICE.config.sample_rate
    def ms(samples):
        return round(samples * 1000 / rate)
    result = []
    for index, ((first, last), timing) in enumerate(zip(words, spans)):
        count = owners.count(index)
        if not timing or len(timing) < min(count, max(2, (count + 1) // 2)):
            continue
        a, b = ms(start + timing[0][0]), ms(start + timing[-1][1])
        if b > a:
            result.append([a, b, first, last])
    return result


def render(item, output):
    slug, paragraphs = item
    revision = hashlib.sha256("\n\n".join(paragraphs).encode()).hexdigest()
    sound_path = output / (slug + ".mp3")
    timing_path = output / (slug + ".json")
    if sound_path.exists() and timing_path.exists():
        existing = json.loads(timing_path.read_text(encoding="utf-8"))
        if existing.get("bodySha256") == revision and existing.get("voiceRevision") == REVISION:
            return slug, existing["durationMs"], sum(len(c.get("words", [])) for c in existing["cues"]), existing["audioSha256"], revision
    rate = VOICE.config.sample_rate
    encoder = lameenc.Encoder()
    encoder.set_in_sample_rate(rate)
    encoder.set_out_sample_rate(rate)
    encoder.set_channels(1)
    encoder.set_bit_rate(32)
    encoder.set_quality(3)
    buffer = bytearray()
    total = 0
    cues = []

    def write(pcm):
        nonlocal total
        total += len(pcm)
        buffer.extend(encoder.encode(pcm.astype("<i2", copy=False).tobytes()))

    for original in paragraphs:
        block_start = total
        cue_words = []
        for text, offset in split_text(original):
            # A literal link is not article prose. Preserve its display offsets.
            spoken = re.sub(r"(?i)(?:https?://|www\.)\S+", lambda m: " " * len(m[0]), text)
            if not re.search(r"[\p{L}\p{N}]", spoken):
                continue
            origin = [utf16_offset(original, offset + n) for n in range(len(spoken) + 1)]
            spoken_start = total
            actual = []
            for chunk in VOICE.synthesize(spoken, CONFIG, include_alignments=True):
                if not chunk.phoneme_alignments:
                    raise RuntimeError("Model did not return phoneme alignments")
                cursor = total - spoken_start
                for phoneme in chunk.phoneme_alignments:
                    end = cursor + phoneme.num_samples
                    if end > cursor and LEXICAL.search(phoneme.phoneme):
                        actual.append((phoneme.phoneme, cursor, end))
                    cursor = end
                write(chunk.audio_int16_array)
            cue_words.extend(align(spoken, origin, actual, spoken_start))
        if total > block_start:
            start, end = (round(n * 1000 / rate) for n in (block_start, total))
            cues.append({"startMs": start, "endMs": end, "text": original, "words": cue_words})
            write(np.zeros(round(rate * .23), dtype=np.int16))
    if not cues or not any(cue["words"] for cue in cues):
        raise RuntimeError(f"No timed narration for {slug}")
    buffer.extend(encoder.flush())
    audio_sha = hashlib.sha256(buffer).hexdigest()
    timing = {"version": 1, "voiceRevision": REVISION, "bodySha256": revision, "audioSha256": audio_sha,
              "durationMs": round(total * 1000 / rate), "cues": cues}
    sound_path.write_bytes(buffer)
    timing_path.write_text(json.dumps(timing, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return slug, timing["durationMs"], sum(len(c["words"]) for c in cues), audio_sha, revision


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manuscript", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", action="append", default=[])
    args = parser.parse_args()
    combined = json.loads(args.manuscript.read_text(encoding="utf-8"))
    selected = [(s, combined[s]) for s in args.only] if args.only else list(combined.items())
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(args.workers, initializer=configure, initargs=(args.model,)) as jobs:
        pending = {jobs.submit(render, item, args.output): item[0] for item in selected}
        for index, future in enumerate(concurrent.futures.as_completed(pending), 1):
            try:
                slug, duration, words, _, _ = future.result()
            except Exception as error:
                raise RuntimeError(f"Rendering {pending[future]} failed") from error
            print(f"{index}/{len(selected)} {slug} {duration / 1000:.1f}s {words} words elapsed {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()