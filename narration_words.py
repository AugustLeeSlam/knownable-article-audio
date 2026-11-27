"""Align Knownable's visible words to the speech in an existing Emma MP3.

Requires pocketsphinx 5.1.1, miniaudio 1.73 and the publisher's Kokoro
phonemizer. The English acoustic model ships with PocketSphinx. The source
transcript is fixed; decoding only chooses acoustic boundaries. Each tuple
uses absolute milliseconds and UTF-16 offsets.
"""
import re
from functools import lru_cache
from pathlib import Path

import miniaudio
from kokoro_onnx.tokenizer import Tokenizer
from phonemizer.backend import EspeakBackend
from phonemizer.separator import Separator
from pocketsphinx import Decoder


# Preserve a displayed amount or abbreviation as one label even when the
# voice pronounces several words. Punctuation between ordinary words is silent.
WORD = re.compile(
    r"(?:[$£€]?\d+(?:[.,:]\d+)*(?:['’][^\W\d_]+|[%‰]|[^\W\d_]+)?)"
    r"|(?:[^\W\d_]+\d*['’][^\W_]+)"
    r"|(?:[^\W\d_]\.){2,}"
    r"|(?:[^\W_]+)|[&+=×÷/−]", re.UNICODE)
SEPARATOR = Separator(phone="|", word=" ", syllable="")
PADDING_MS = 120
IPA = {
    "a":"AE", "æ":"AE", "ɑ":"AA", "ɐ":"AH", "ɒ":"AA", "ə":"AH", "ɚ":"ER",
    "ɜ":"ER", "ɛ":"EH", "e":"EH", "ɪ":"IH", "i":"IY", "ʊ":"UH", "u":"UW",
    "ʌ":"AH", "ɔ":"AO", "o":"OW", "aɪ":"AY", "aʊ":"AW", "eɪ":"EY",
    "əʊ":"OW", "oʊ":"OW", "ɔɪ":"OY", "ɪə":"IH AH", "eə":"EH AH",
    "ɛə":"EH AH", "ʊə":"UH AH", "aɪə":"AY AH", "aʊə":"AW AH",
    "b":"B", "d":"D", "ð":"DH", "dʒ":"JH", "f":"F", "ɡ":"G", "g":"G",
    "h":"HH", "j":"Y", "k":"K", "l":"L", "ɫ":"L", "m":"M", "n":"N",
    "ŋ":"NG", "p":"P", "ɹ":"R", "r":"R", "ɾ":"T", "s":"S", "ʃ":"SH",
    "t":"T", "tʃ":"CH", "θ":"TH", "v":"V", "w":"W", "z":"Z", "ʒ":"ZH",
    "ʔ":"T", "x":"K", "ç":"HH", "ɣ":"G", "əɹ":"ER", "iə":"IY AH",
}


def _utf16_positions(text):
    positions = [0]
    for char in text:
        positions.append(positions[-1] + (2 if ord(char) > 0xFFFF else 1))
    return positions


def _matches(segments, words, duration_ms):
    return ([part[0] for part in segments] == [word[0] for word in words]
            and all(max(0, begin) < min(duration_ms, finish) for _, begin, finish in segments))


class WordAligner:
    def __init__(self, phone_insertion=1.0):
        Tokenizer()  # Configure the same eSpeak library and language data as Emma.
        self.voice = EspeakBackend("en-gb", with_stress=False, preserve_punctuation=True)
        self.decoder = Decoder(lm=None, loglevel="ERROR", samprate=16000, pip=phone_insertion)
        self.pronunciations = {}

    def label(self, value):
        key = value.lower().replace("’", "'")
        # For abbreviations and numbers ask the same British phonemizer as
        # the recording. Regular words use the acoustic dictionary's alternate
        # and reduced pronunciations.
        if (not value.isupper() and re.fullmatch(r"[a-z]+(?:'[a-z]+)?", key)
                and self.decoder.lookup_word(key)):
            return key
        if value in self.pronunciations:
            return self.pronunciations[value]

        pronunciation = self.voice.phonemize([value], separator=SEPARATOR, strip=True)[0]
        phones = []
        for phone in re.split(r"[|\s.,:;!?]+", pronunciation):
            unit = re.sub(r"[ːˑˈˌ̩̃͜͡]", "", phone)
            if not unit:
                continue
            if unit in IPA:
                phones.extend(IPA[unit].split())
            elif all(char in IPA for char in unit):
                for char in unit:
                    phones.extend(IPA[char].split())
            else:
                raise ValueError(f"Unknown phone {unit!r} in {value!r}")
        if not phones:
            return None
        label = "zzalign" + str(len(self.pronunciations))
        self.decoder.add_word(label, " ".join(phones), False)
        self.pronunciations[value] = label
        return label

    def words(self, text):
        words = []
        spans = _utf16_positions(text)
        for match in WORD.finditer(text):
            value = match.group()
            # These are the pronunciation corrections in Emma's renderer.
            if value == "Reem" and text[match.end():].startswith(" Island"):
                value = "Ream"
            if value == "Fatima" and text[:match.start()].endswith("Sheikha "):
                value = "Faatima"
            label = self.label(value)
            if label:
                words.append((label, spans[match.start()], spans[match.end()]))
        return words

    def decode(self, pcm, words):
        self.decoder.set_align_text(" ".join(word[0] for word in words))
        self.decoder.start_utt()
        # The acoustic frontend needs context on both edges. Without this
        # quiet tail a trailing word can merge into the end state.
        silence = bytes(PADDING_MS * 32)
        self.decoder.process_raw(silence + pcm + silence, False, True)
        self.decoder.end_utt()
        return [(re.sub(r"\(\d+\)$", "", seg.word), seg.start_frame * 10 - PADDING_MS,
                 (seg.end_frame + 1) * 10 - PADDING_MS)
                for seg in (self.decoder.seg() or []) if not seg.word.startswith(("<", "["))]

    def align(self, path, cues):
        audio = miniaudio.decode(Path(path).read_bytes(), nchannels=1, sample_rate=16000,
                                 output_format=miniaudio.SampleFormat.SIGNED16).samples
        result = []
        for index, cue in enumerate(cues):
            start, end = cue["startMs"], cue["endMs"]
            words = self.words(cue["text"])
            if not words:
                result.append({**cue, "words": []})
                continue
            pcm = audio[start * 16:end * 16].tobytes()
            duration = end - start
            segments = self.decode(pcm, words)
            if not _matches(segments, words, duration) and index + 1 < len(cues):
                # Similar adjacent sounds at the very end of a passage may
                # merge. Decode continuously into the next recorded passage;
                # its words anchor the ending, but only this cue is returned.
                following = cues[index + 1]
                more = self.words(following["text"])
                context = audio[start * 16:following["endMs"] * 16].tobytes()
                longer = self.decode(context, words + more)
                if more and len(longer) > len(words) and longer[len(words)][0] == more[0][0]:
                    segments = longer[:len(words)]
            if not _matches(segments, words, duration):
                # At the end of a recording there is no following word. A
                # second acoustic search rewards retaining every source phone.
                alternative = _alternative()
                words = alternative.words(cue["text"])
                segments = alternative.decode(pcm, words)
            if not _matches(segments, words, duration):
                raise ValueError(f"Acoustic alignment incomplete at {start}ms: {cue['text'][:70]}")
            aligned = []
            for (_, begin, finish), (_, first, last) in zip(segments, words):
                onset = max(start, start + begin)
                offset = min(end, start + finish)
                if not start <= onset < offset <= end:
                    raise ValueError("Word boundary exceeds the recording segment")
                aligned.append([onset, offset, first, last])
            result.append({**cue, "words": aligned})
        return result


@lru_cache(maxsize=1)
def _aligner():
    return WordAligner()


@lru_cache(maxsize=1)
def _alternative():
    return WordAligner(phone_insertion=10.0)


def align_words(audio_path, cues):
    return _aligner().align(audio_path, cues)
