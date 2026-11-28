"""Record published Arabic prose with the approved synthetic voice and time words against its waveform."""
import argparse
import base64
import hashlib
import io
import json
import os
import re
import statistics
import urllib.request
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
from pathlib import Path

import av
import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from faster_whisper.audio import pad_or_trim
from faster_whisper.tokenizer import Tokenizer
from emirati_figures import CLOCK, NUMBER, OPERATORS, conversational_figure, pronounce, scale_groups, verified_amount, western

VOICE = "voxcpm2-emirati-editor-v1"
REFERENCE = "41d698fe3ab2266c7865719386995aac9cdc02bf8f5a67f0f43f89986fbdd4b0"
RATE = 24000
PRONUNCIATION = {
    "nawayef": "نوايف", "hudayriyat": "الحديريات", "modon": "مُدُن",
    "aldar": "الدار", "saadiyat": "سعديات", "reem": "ريم", "yas": "ياس",
    "dhabi": "ظبي", "abu": "أبو", "adrec": "مركز أبوظبي العقاري", "aed": "درهم",
    "adgm": "سوق أبوظبي العالمي", "wadeem": "وديم", "gardens": "غاردنز",
    "knownable": "نُوَنَبُل", "east": "إيست", "hill": "هيل", "homes": "هومز",
}
sha = lambda value: hashlib.sha256(value).hexdigest()


@dataclass(frozen=True)
class Word:
    block: int
    start: int
    end: int
    speech: str
    display: str


class UnverifiedFigure(ValueError):
    def __init__(self, word):
        self.word = word
        super().__init__(f"Could not independently verify spoken figure {word.display!r}")


def manuscript_chunks(blocks):
    current = []
    for i, text in enumerate(blocks):
        offsets = [0]
        for char in text:
            offsets.append(offsets[-1] + (2 if ord(char) > 65535 else 1))
        tokens = []
        for match in re.finditer(r"\S+", text):
            raw = match[0]
            if re.match(r"(?:https?://|www\.)", raw, re.I) or not (raw in OPERATORS or any(c.isalnum() for c in raw)):
                continue
            letters = re.fullmatch(r"([^\w]*)([A-Za-z]+)([^\w]*)", raw)
            spoken = pronounce(raw)
            if letters:
                before, word, after = letters.groups()
                spoken = before + PRONUNCIATION.get(word.lower(), word) + after
            tokens.append(Word(i, offsets[match.start()], offsets[match.end()], spoken, raw))
        for position, word in enumerate(tokens):
            if position == len(tokens) - 1 and not re.search(r"[.!؟!؛:]$", word.speech):
                word = Word(word.block, word.start, word.end, word.speech + ".", word.display)
            current.append(word)
            if len(current) >= 34 or (len(current) >= 18 and re.search(r"[.!؟!؛:]$", word.speech)):
                yield current
                current = []
    if current:
        yield current


class RecordingStudio:
    def __init__(self, model_path, reference, endpoint):
        audio = reference.read_bytes()
        if sha(audio) != REFERENCE:
            raise ValueError("The reference must be the approved conversational Emirati audition")
        self.reference = base64.b64encode(audio).decode()
        self.endpoint = endpoint.rstrip("/") + "/tts"
        self.whisper = WhisperModel(str(model_path), device="cpu", compute_type="int8",
                                    cpu_threads=min(4, os.cpu_count() or 1))
        self.tokenizer = Tokenizer(self.whisper.hf_tokenizer, True, "transcribe", "ar")

    def synthesize(self, words, seed):
        prompt = " ".join(w.speech for w in words)
        payload = {"input": prompt, "speaker_ref_b64": self.reference, "response_format": "wav",
                   "seed": seed, "flow_steps": 10, "cfg_scale": 2.0}
        request = urllib.request.Request(self.endpoint, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=900) as response:
            wav = response.read()
        audio = decode_audio(io.BytesIO(wav), sampling_rate=RATE)
        if len(audio) < RATE * .15 or len(audio) > RATE * 29 or np.abs(audio).max() < .01:
            raise ValueError("Empty, silent, or oversized speech segment")
        return audio, decode_audio(io.BytesIO(wav), sampling_rate=16000)

    def align(self, words, sound):
        tokens = []
        ends = [0]
        for word in words:
            tokens.extend(self.tokenizer.encode(" " + word.speech))
            ends.append(len(tokens))
        features = self.whisper.feature_extractor(sound)
        frames = min(3000, features.shape[-1])
        encoded = self.whisper.encode(pad_or_trim(features))
        result = self.whisper.model.align(encoded, self.tokenizer.sot_sequence, [tokens], frames,
                                          median_filter_width=7)[0]
        path = np.asarray(result.alignments)
        changes = np.r_[True, np.diff(path[:, 0]) != 0]
        times = path[changes, 1] * 20
        if len(times) <= ends[-1]:
            raise ValueError("Alignment did not reach the end of the recording")
        spans = []
        for start, stop in zip(ends, ends[1:]):
            a, b = int(times[start]), min(round(len(sound) / 16), int(times[stop]))
            probability = float(np.mean(result.text_token_probs[start:stop]))
            spans.append((a, b, probability))
        coverage = sum(b > a for a, b, _ in spans) / len(words)
        if coverage < .91 or statistics.median(p for _, _, p in spans) < .18:
            raise ValueError(f"Poor speech to text alignment ({coverage:.2f})")
        return spans

    @cached_property
    def numeral_tokens(self):
        return [-1] + [i for i in range(self.tokenizer.eot)
                       if any(c.isdecimal() for c in self.tokenizer.decode([i]))]

    def check_figures(self, words, spans, waveform):
        pending = [(w, span) for w, span in zip(words, spans) if NUMBER.search(w.display)]
        observations = {}
        for spelled_out in (False, True):
            if not pending:
                return
            # When a transcriber writes an ambiguous separator, listen again with
            # digits suppressed so the spoken magnitude can be checked directly.
            options = {"suppress_tokens": self.numeral_tokens} if spelled_out else {}
            segments, _ = self.whisper.transcribe(waveform, language="ar", beam_size=4,
                condition_on_previous_text=False, word_timestamps=True, **options)
            heard = [w for segment in segments for w in (segment.words or [])]
            remaining = []
            for written, span in pending:
                start, end, _ = span
                for margin in (0, 100, 200):
                    selected = [w.word for w in heard if start - margin <= 500*(w.start+w.end) <= end + margin]
                    if verified_amount(written.display, written.speech, " ".join(selected)):
                        break
                else:
                    remaining.append((written, span))
                    if os.environ.get("EMIRATI_REVIEW_FIGURES"):
                        observations.setdefault(written, []).append(" ".join(selected).strip())
            pending = remaining
        if pending:
            review = os.environ.get("EMIRATI_REVIEW_FIGURES")
            if review:
                folder = Path(review)
                folder.mkdir(parents=True, exist_ok=True)
                for word, (lo, hi, _) in pending:
                    clip = waveform[max(0,lo-900)*16:(hi+900)*16]
                    key = sha(clip.tobytes()+word.display.encode())[:24]
                    np.savez_compressed(folder / (key+".npz"), waveform=clip)
                    (folder/(key+".json")).write_text(json.dumps({
                        "display":word.display, "speech":word.speech,
                        "recognized":observations.get(word,[]),
                    }, ensure_ascii=False), encoding="utf8")
            raise UnverifiedFigure(pending[0][0])

    def record_large_amount(self, word, groups):
        """Speak the scale groups at their natural pauses, keeping one printed word highlighted."""
        if sum(groups) != int(western(NUMBER.search(word.display)[0]).replace(",","")):
            raise ValueError("Spoken denomination groups do not match the printed amount")
        audio_parts = []
        samples, first, last = 0, None, 0
        probabilities = []
        groups = list(groups)
        index = 0
        while index < len(groups):
            value = groups[index]
            printed = f"{value:,}"
            formal = pronounce(printed)
            gulf = conversational_figure(formal,printed)
            clear = gulf.replace("ميتين","مِئَتَيْن").replace("اثنا عشر","اثْنَا عَشَر")
            readings = [gulf,formal,clear,gulf,formal] if clear != gulf else [gulf,formal,gulf,formal]
            for attempt,text in enumerate(readings):
                phrase = ("و" if index else "") + text
                part = replace(word, display=printed, speech=phrase)
                key=f"{word.display}:{index}:{attempt}:{os.environ.get('EMIRATI_TAKE','')}"
                try:
                    audio,waveform = self.synthesize([part],int(sha(key.encode())[:7],16))
                    spans = self.align([part],waveform)
                    lo,hi,probability = spans[0]
                    if hi <= lo:
                        raise ValueError("No spoken timing for the amount")
                    self.check_figures([part],spans,waveform)
                    break
                except ValueError as error:
                    last_error = error
            else:
                if 100 < value < 1000 and value % 100:
                    groups[index:index+1] = [value - value % 100, value % 100]
                    continue
                raise last_error
            active = np.flatnonzero(np.abs(audio)>.003)
            if not active.size:
                raise ValueError("Silent denomination group")
            begin = max(0,min(int(active[0]),lo*24)-RATE//16)
            end = min(len(audio),max(int(active[-1])+1,hi*24)+RATE//16)
            if first is None:
                first = max(0,round((samples+lo*24-begin)/24))
            last = round((samples+min(hi*24,end)-begin)/24)
            probabilities.append(probability)
            audio_parts.append(audio[begin:end])
            samples += end-begin
            if index+1 < len(groups):
                pause = np.zeros(RATE//16,dtype=np.float32)
                audio_parts.append(pause)
                samples += len(pause)
            index += 1
        return [(np.concatenate(audio_parts),[word],[(first,last,min(probabilities))])]

    def record_clock(self, word):
        """Keep a printed clock time together when surrounding figures obscure its reading."""
        canonical = pronounce(word.display)
        gulf = canonical.replace("الواحدة","وحدة").replace("والربع","ورُبْع").replace("والنصف","ونِصّ")
        explicit = canonical.replace("والربع","وخمس عشرة دقيقة").replace("والنصف","وثلاثين دقيقة")
        readings = [gulf,canonical,explicit,canonical.replace("الربع","الرُّبْع"),gulf]
        for attempt,reading in enumerate(readings):
            part = replace(word,speech=reading)
            key = f"{word.block}:{word.start}:{word.display}:clock:{attempt}:{os.environ.get('EMIRATI_TAKE','')}"
            try:
                audio,waveform = self.synthesize([part],int(sha(key.encode())[:7],16))
                spans = self.align([part],waveform)
                if spans[0][1] <= spans[0][0]:
                    raise ValueError("No audible clock reading")
                self.check_figures([part],spans,waveform)
                return [(audio,[part],spans)]
            except ValueError as error:
                last_error = error
        raise last_error

    def record(self, words, depth=0):
        for index,word in enumerate(words):
            groups = scale_groups(word.display)
            if len(groups) >= 3 and sum(groups) >= 1_000_000_000:
                before = self.record(words[:index],depth) if index else []
                amount = self.record_large_amount(word,groups)
                after = self.record(words[index+1:],depth) if index+1<len(words) else []
                return before+amount+after
        # A price comparison can expand into a much longer spoken sentence.
        # Give the equation room to breathe at an operator or a clause break.
        lengths = [len(word.speech.split()) for word in words]
        if sum(lengths) > 44 and len(words) >= 8 and sum(bool(NUMBER.search(w.display)) for w in words) >= 3:
            middle = sum(lengths) / 2
            positions = range(3, len(words) - 2)
            def break_cost(at):
                natural = (re.search(r"[،,؛:.!؟]$",words[at-1].speech) or
                           words[at].speech.strip("،,.:") in {"ناقص","زائد","يساوي","يعطي"})
                return abs(sum(lengths[:at]) - middle) - (5 if natural else 0)
            cut = min(positions, key=break_cost)
            return self.record(words[:cut], depth) + self.record(words[cut:], depth)
        conversational = [replace(w, speech=conversational_figure(w.speech, w.display)) if NUMBER.search(w.display) else w for w in words]
        readings = [words, words]
        if conversational != words:
            readings.append(conversational)
        take = os.environ.get("EMIRATI_TAKE", "")
        for attempt, reading in enumerate(readings):
            prompt_key = " ".join(w.speech for w in reading) + str(attempt) + take
            seed = int(sha(prompt_key.encode())[:7], 16)
            try:
                audio, waveform = self.synthesize(reading, seed)
                spans = self.align(reading, waveform)
                if os.environ.get("EMIRATI_STRICT_WORDS") == "1" and any(
                    end <= start and any(c.isalnum() for c in word.display)
                    for word, (start, end, _) in zip(reading, spans)
                ):
                    raise ValueError("An audible word still needs a timing mark")
                self.check_figures(reading, spans, waveform)
                return [(audio, reading, spans)]
            except ValueError as error:
                last_error = error
        if len(words) >= 8 and depth < 2:
            middle = len(words) // 2
            return self.record(words[:middle], depth + 1) + self.record(words[middle:], depth + 1)
        # If recognition still loses a scale in a short clause, check that
        # particular amount in denomination groups before another full take.
        if isinstance(last_error,UnverifiedFigure):
            for index,word in enumerate(words):
                if (word.block,word.start)!=(last_error.word.block,last_error.word.start):
                    continue
                if CLOCK.search(western(word.display)):
                    before = self.record(words[:index],depth) if index else []
                    after = self.record(words[index+1:],depth) if index+1<len(words) else []
                    return before+self.record_clock(word)+after
                groups = scale_groups(word.display)
                if len(groups) >= 2:
                    before = self.record(words[:index],depth) if index else []
                    amount = self.record_large_amount(word,groups)
                    after = self.record(words[index+1:],depth) if index+1<len(words) else []
                    return before+amount+after
        raise last_error


def encode_mp3(waveform, destination):
    with av.open(str(destination), "w", format="mp3") as container:
        stream = container.add_stream("libmp3lame", rate=RATE)
        stream.layout = "mono"
        stream.bit_rate = 48000
        for start in range(0, len(waveform), 12000):
            frame = av.AudioFrame.from_ndarray(waveform[None, start:start + 12000], format="fltp", layout="mono")
            frame.sample_rate = RATE
            frame.pts = start
            frame.time_base = Fraction(1, RATE)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def timed_chunk(studio, chunk, scratch):
    inputs = [(word.block, word.start, word.end, word.display, word.speech) for word in chunk]
    signature = sha(json.dumps([REFERENCE, VOICE, "checked-figures-1", inputs], ensure_ascii=False).encode())
    path = scratch / (signature + ".npz")
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            saved_ranges = saved["ranges"].tolist()
            marked = {(block, first, last) for block, _, _, first, last in saved_ranges}
            required = {(w.block, w.start, w.end) for w in chunk if any(c.isalnum() for c in w.display)}
            if os.environ.get("EMIRATI_STRICT_WORDS") != "1" or required <= marked:
                return saved["pcm"].astype(np.float32) / 32768, saved_ranges
    parts, ranges, samples = [], [], 0
    for audio, words, spans in studio.record(chunk):
        offset = round(samples * 1000 / RATE)
        for word, (start, end, _) in zip(words, spans):
            if end > start:
                ranges.append([word.block, offset + start, offset + end, word.start, word.end])
        parts.extend((audio, np.zeros(RATE // 5, dtype=np.float32)))
        samples += len(audio) + RATE // 5
    pcm = np.rint(np.clip(np.concatenate(parts), -1, 32767/32768) * 32768).astype(np.int16)
    scratch.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part.npz")
    np.savez_compressed(temporary, pcm=pcm, ranges=np.asarray(ranges, dtype=np.int32))
    temporary.replace(path)
    return pcm.astype(np.float32) / 32768, ranges


def render(studio, slug, blocks, out):
    revision = sha("\n\n".join(blocks).encode())
    chunks = list(manuscript_chunks(blocks))
    numeric_count = sum(bool(NUMBER.search(w.display)) for chunk in chunks for w in chunk)
    clock_count = sum(bool(CLOCK.search(western(w.display))) for chunk in chunks for w in chunk)
    mp3, timing = out / (slug + ".mp3"), out / (slug + ".json")
    if timing.is_file() and mp3.is_file():
        existing = json.loads(timing.read_text(encoding="utf-8"))
        current = (existing.get("voiceRevision") == VOICE and existing.get("referenceSha256") == REFERENCE
                   and existing.get("bodySha256") == revision and existing.get("audioSha256") == sha(mp3.read_bytes())
                   and (not numeric_count or existing.get("checkedNumericTokens") == numeric_count)
                   and (not clock_count or existing.get("checkedClockTokens") == clock_count))
        if current:
            if os.environ.get("EMIRATI_STRICT_WORDS") != "1":
                return
            required = [set() for _ in blocks]
            for chunk in chunks:
                for word in chunk:
                    if any(c.isalnum() for c in word.display):
                        required[word.block].add((word.start, word.end))
            expected_cues = [(blocks[i], marks) for i, marks in enumerate(required) if marks]
            saved_cues = existing.get("cues", [])
            if len(expected_cues) == len(saved_cues) and all(
                text == cue["text"] and marks <= {(w[2], w[3]) for w in cue["words"]}
                for (text, marks), cue in zip(expected_cues, saved_cues)
            ):
                return
    sound = []
    cues = [{"text": text, "words": []} for text in blocks]
    samples = 0
    scratch = out / "unfinished" / slug
    for chunk in chunks:
        audio, ranges = timed_chunk(studio, chunk, scratch)
        offset = round(samples * 1000 / RATE)
        for block, start, end, first, last in ranges:
            cues[block]["words"].append([offset + start, offset + end, first, last])
        sound.append(audio)
        samples += len(audio)
    timed = []
    for cue in cues:
        if not cue["words"]:
            if re.search(r"[^\W_]",re.sub(r"(?:https?://|www\.)\S+","",cue["text"])):
                raise ValueError("Unaligned article passage")
            continue
        cue["startMs"], cue["endMs"] = cue["words"][0][0], cue["words"][-1][1]
        timed.append(cue)
    if not timed:
        raise ValueError("No spoken passages")
    temporary = mp3.with_suffix(".part.mp3")
    encode_mp3(np.concatenate(sound), temporary)
    audio_hash = sha(temporary.read_bytes())
    data = {"version": 1, "voiceRevision": VOICE, "referenceSha256": REFERENCE,
            "bodySha256": revision, "audioSha256": audio_hash, "durationMs": round(samples * 1000 / RATE), "cues": timed,
            "checkedNumericTokens": numeric_count, "checkedClockTokens": clock_count}
    tmp_json = timing.with_suffix(".part.json")
    tmp_json.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(mp3)
    tmp_json.replace(timing)
    for checkpoint in scratch.glob("*.npz"):
        checkpoint.unlink()
    scratch.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manuscripts", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("alignment_model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8917")
    parser.add_argument("--only", action="append")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()
    manuscripts = json.loads(args.manuscripts.read_text(encoding="utf-8"))
    studio = RecordingStudio(args.alignment_model, args.reference, args.endpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    failures = []
    for slug in args.only or manuscripts:
        try:
            render(studio, slug, manuscripts[slug], args.output)
            print("Recorded", slug, flush=True)
        except (ValueError, RuntimeError, OSError) as error:
            if not args.continue_on_error:
                raise
            failures.append(slug)
            print(f"Recording failed for {slug}: {error}", flush=True)
    if failures:
        raise SystemExit("Unfinished articles: " + ", ".join(failures))
