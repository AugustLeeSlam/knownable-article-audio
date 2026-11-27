import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from article_text import fingerprint
from editions import (BATCH, HOST, Story, asset_tag, discover, existing_asset, file_name, limited_batch,
                      matches, needs_audio, parse_story, publish_story, slugs_from_sitemap,
                      timing_path, validate_timing)

SLUG = "one-public-story"
REV = "a" * 64
DIGEST = "b" * 64


def page(marker, story, canonical=HOST + SLUG):
    return ('<html><head><link rel="canonical" href="' + canonical + '"></head><body>'
            + marker + '<main><article><h2>Outside</h2><div id="article-body">'
            + story + '</div></article></main></body></html>')


class EditionsTest(unittest.TestCase):
    def test_discovery_is_limited_to_canonical_english_story_urls(self):
        xml = '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">' + ''.join(
            '<url><loc>' + url + '</loc></url>' for url in [
                HOST + SLUG, HOST + SLUG, HOST + 'category/guides', HOST + '../draft',
                'https://www.knownable.com/ar/blog/example', 'https://other.example/en/blog/x']) + '</urlset>'
        self.assertEqual(slugs_from_sitemap(xml), [SLUG])

    def test_new_markup_is_required(self):
        self.assertIsNone(parse_story(page("", "<p>Public.</p>"), SLUG))
        marker = f'<section data-article-narration="bf_emma" data-audio-kind="article" data-audio-revision="{REV}"></section>'
        s = parse_story(page(marker, '<p>Public.</p><figure>Caption</figure>'), SLUG)
        self.assertEqual((s.revision, s.spoken), (REV, fingerprint(["Public."])))
        self.assertTrue(needs_audio(s, {}))
        self.assertFalse(needs_audio(s, {SLUG: {"revision": REV}}))
        s.bundled = REV
        self.assertFalse(needs_audio(s, {}))
        with self.assertRaises(ValueError):
            parse_story(page(marker, "<p>Public.</p>", HOST + "different"), SLUG)
        with self.assertRaises(ValueError):
            parse_story(page(marker.replace(REV, "bad"), "<p>Public.</p>"), SLUG)

    def test_profile_fingerprints_only_the_marked_story(self):
        marker = '<section data-article-narration="bf_emma" data-audio-kind="profile"></section>'
        text = '<h2>The interview</h2><aside><p>Contact us</p></aside><p>Written answer.</p>'
        s = parse_story(page(marker, text), SLUG)
        self.assertEqual(s.lines, ["The interview.", "Written answer."])
        self.assertEqual(s.revision, fingerprint(s.lines))

    def test_removed_public_file_is_queued_for_repair(self):
        story = Story(SLUG, REV, DIGEST, "", ["Public."])
        manifest = {SLUG: {"revision": REV, "audioSha256": DIGEST, "tag": "editions-aa"}}
        missing, failed = discover([SLUG], manifest, lambda slug: story, lambda slug, e: False)
        self.assertEqual([row["slug"] for row in missing], [SLUG])
        self.assertEqual(failed, [])
        self.assertEqual(discover([SLUG], manifest, lambda slug: story, lambda slug, e: True), ([], []))

    def test_batch_cap_rotates_for_large_queues(self):
        queue = list(range(3 * BATCH))
        self.assertEqual(len(limited_batch(queue, 0)), BATCH)
        self.assertEqual(set(queue), set().union(*(limited_batch(queue, i) for i in range(3))))

    def test_stale_story_never_uploads(self):
        story = Story(SLUG, REV, DIGEST, "", ["Public."])
        changed = Story(SLUG, REV, "c" * 64, "", ["Changed without marker."])
        plan = {"slug": SLUG, "revision": REV, "spoken": DIGEST}
        with tempfile.TemporaryDirectory() as tmp, patch("editions.release_assets", return_value=[]), patch("editions.gh") as gh:
            render = Mock()
            self.assertIsNone(publish_story(plan, Path(tmp), render, Mock(side_effect=[story, changed])))
            render.assert_called_once()
            gh.assert_not_called()
        self.assertFalse(matches(changed, plan))

    def test_retry_recovers_previously_uploaded_audio(self):
        story = Story(SLUG, REV, DIGEST, "", ["Public."])
        plan = {"slug": SLUG, "revision": REV, "spoken": DIGEST}
        asset = {"label": REV + "." + DIGEST, "digest": "sha256:" + DIGEST,
                 "name": file_name(SLUG, DIGEST), "size": 96000}
        with tempfile.TemporaryDirectory() as tmp, patch("editions.MANIFEST", Path(tmp) / "editions.json"), patch("editions.release_assets", return_value=[asset]), patch("editions.verify_public") as verify:
            self.assertIsNone(existing_asset(story, [asset]))
            timing = timing_path(SLUG, REV, DIGEST)
            timing.parent.mkdir(parents=True)
            raw = json.dumps({"version": 1, "bodySha256": REV, "audioSha256": DIGEST,
                              "cues": [{"startMs": 46, "endMs": 250, "text": "Public.", "words": [[48, 245, 0, 6]]}]}).encode()
            timing.write_bytes(raw)
            self.assertEqual(existing_asset(story, [asset]), (DIGEST, 96000, raw))
            renderer = Mock()
            receipt = publish_story(plan, Path(tmp), renderer, lambda slug: story)
            renderer.assert_not_called()
            verify.assert_called_once_with(SLUG, DIGEST, asset_tag(REV), 96000)
            self.assertEqual(receipt, {"revision": REV, "audioSha256": DIGEST, "tag": "editions-aa",
                                       "timingSha256": hashlib.sha256(raw).hexdigest()})

    def test_only_matching_complete_timings_are_saved_with_new_audio(self):
        story = Story(SLUG, REV, DIGEST, "", ["First.", "Second."])
        plan = {"slug": SLUG, "revision": REV, "spoken": DIGEST}
        cues = [{"startMs": 46, "endMs": 1150, "text": "First.", "words": [[50, 1120, 0, 5]]},
                {"startMs": 1570, "endMs": 3400, "text": "Second.", "words": [[1590, 3270, 0, 6]]}]
        def render(lines, path):
            path.write_bytes(bytes(32000))
            return cues
        with tempfile.TemporaryDirectory() as tmp, patch("editions.MANIFEST", Path(tmp) / "editions.json"), patch("editions.release_assets", return_value=[]), patch("editions.gh"), patch("editions.verify_public"):
            receipt = publish_story(plan, Path(tmp), render, lambda slug: story)
            digest = receipt["audioSha256"]
            raw = timing_path(SLUG, REV, digest).read_bytes()
            self.assertEqual(receipt["timingSha256"], hashlib.sha256(raw).hexdigest())
            data = json.loads(raw)
            self.assertEqual(data["cues"], cues)
            for change in ({"audioSha256": REV}, {"cues": cues[:1]}, {"cues": cues[::-1]},
                           {"cues": [cues[0], dict(cues[1], startMs=1000)]},
                           {"cues": [cues[0], dict(cues[1], endMs=5000)]},
                           {"cues": [cues[0], dict(cues[1], words=[])]},
                           {"cues": [cues[0], dict(cues[1], words=[[1550, 2100, 0, 6]])]},
                           {"cues": [cues[0], dict(cues[1], words=[[1600, 2100, 0, 10]])]},
                           {"cues": [cues[0], dict(cues[1], words=[[1600, 2100, 1, 6]])]},
                           {"cues": [cues[0], dict(cues[1], words=[[1600, 2100, 0, 4]])]}):
                with self.assertRaises(ValueError):
                    validate_timing({**data, **change}, story, digest, 32000)

    def test_failed_public_validation_does_not_create_receipt(self):
        story = Story(SLUG, REV, DIGEST, "", ["Public."])
        plan = {"slug": SLUG, "revision": REV, "spoken": DIGEST}
        def render(lines, path):
            path.write_bytes(bytes(32000))
            return [{"startMs": 46, "endMs": 500, "text": "Public.", "words": [[50, 450, 0, 6]]}]
        with tempfile.TemporaryDirectory() as tmp, patch("editions.release_assets", return_value=[]), patch("editions.gh"), patch("editions.verify_public", side_effect=OSError("unavailable")):
            with self.assertRaises(OSError):
                publish_story(plan, Path(tmp), render, lambda slug: story)


if __name__ == "__main__":
    unittest.main()
