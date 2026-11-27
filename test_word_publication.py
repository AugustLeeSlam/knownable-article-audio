"""Verify the production speech tools against a publicly released recording."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from urllib.request import urlopen

from editions import MANIFEST, Story, public_url, timing_path, validate_timing
from narration_words import align_words


class WordPublicationTest(unittest.TestCase):
    def test_align_a_released_recording(self):
        manifest = json.loads(MANIFEST.read_bytes())
        slug = "why-consider-wadeem-gardens-villas"
        entry = manifest[slug]
        revision, digest = entry["revision"], entry["audioSha256"]
        raw = timing_path(slug, revision, digest).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["timingSha256"])
        cue = json.loads(raw)["cues"][0]
        with urlopen(public_url(slug, digest, entry["tag"]), timeout=45) as response:
            audio = response.read(64_000_001)
        self.assertEqual(hashlib.sha256(audio).hexdigest(), digest)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.mp3"
            path.write_bytes(audio)
            fresh = align_words(path, [{k: cue[k] for k in ("text", "startMs", "endMs")}])
        story = Story(slug, revision, "", "", [cue["text"]])
        validate_timing({"version": 1, "bodySha256": revision, "audioSha256": digest,
                         "cues": fresh}, story, digest, len(audio))
        self.assertEqual([w[2:] for w in fresh[0]["words"]], [w[2:] for w in cue["words"]])
        for actual, published in zip(fresh[0]["words"], cue["words"]):
            self.assertLessEqual(abs(actual[0] - published[0]), 100)
            self.assertLessEqual(abs(actual[1] - published[1]), 100)
