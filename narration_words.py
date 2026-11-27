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
    r"|(?:[^\W_]+)|[&+=×÷]", re.UNICODE)
SEPARATOR = Separator(phone="|", word=" ", syllable="")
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


class WordAligner:
    def __init__(self):
        Tokenizer()  # Configure the same eSpeak library and language data as Emma.
        self.voice = EspeakBackend("en-gb", with_stress=False, preserve_punctuation=True)
        self.decoder = Decoder(lm=None, loglevel="ERROR", samprate=16000)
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

    def align(self, path, cues):
        audio = miniaudio.decode(Path(path).read_bytes(), nchannels=1, sample_rate=16000,
                                 output_format=miniaudio.SampleFormat.SIGNED16).samples
        result = []
        for cue in cues:
            start, end = cue["startMs"], cue["endMs"]
            words = self.words(cue["text"])
            if not words:
                result.append({**cue, "words": []})
                continue
            self.decoder.set_align_text(" ".join(w[0] for w in words))
            self.decoder.start_utt()
            # The acoustic frontend needs context on both edges. Without this
            # short quiet tail a trailing word can merge into its end state.
            padding_ms = 120
            silence = bytes(padding_ms * 32)
            self.decoder.process_raw(silence + audio[start * 16:end * 16].tobytes() + silence, False, True)
            self.decoder.end_utt()
            segments = [s for s in self.decoder.seg() if not s.word.startswith(("<", "["))]
            labels = [re.sub(r"\(\d+\)$", "", s.word) for s in segments]
            if labels != [word[0] for word in words]:
                raise ValueError(f"Acoustic alignment incomplete at {start}ms: {cue['text'][:70]}")
            aligned = []
            for segment, (_, first, last) in zip(segments, words):
                onset = max(start, start + segment.start_frame * 10 - padding_ms)
                offset = min(end, start + (segment.end_frame + 1) * 10 - padding_ms)
                if not start <= onset < offset <= end:
                    raise ValueError("Word boundary exceeds the recording segment")
                aligned.append([onset, offset, first, last])
            result.append({**cue, "words": aligned})
        return result


@lru_cache(maxsize=1)
def _aligner():
    return WordAligner()


def align_words(audio_path, cues):
    return _aligner().align(audio_path, cues)
