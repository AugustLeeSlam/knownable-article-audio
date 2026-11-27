"""Discover and publish Emma recordings for changed public Knownable stories."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from lxml import html

from article_text import HOST, fetch_published, fingerprint, ordinary, profile

REPO = "AugustLeeSlam/knownable-article-audio"
SITEMAP = "https://www.knownable.com/sitemap.xml"
SLUG = r"[a-z0-9]+(?:-[a-z0-9]+)*"
SHA = r"[0-9a-f]{64}"
BATCH = 4
MANIFEST = Path(__file__).with_name("editions.json")


@dataclass
class Story:
    slug: str
    revision: str
    spoken: str
    bundled: str
    lines: list


def parse_story(markup, slug):
    tree = html.fromstring(markup)
    markers = tree.xpath("//*[@data-article-narration='bf_emma']")
    if not markers:
        return None
    if len(markers) != 1 or tree.xpath("//link[@rel='canonical']/@href") != [HOST + slug]:
        raise ValueError("Ambiguous article or canonical URL")
    marker = markers[0]
    targets = tree.xpath("//*[@id='article-body']")
    if len(targets) != 1:
        raise ValueError("Missing unique article narrative")
    kind = marker.get("data-audio-kind")
    if kind == "profile":
        lines = profile(targets[0])
        revision = fingerprint(lines)
    elif kind == "article":
        lines = ordinary(targets[0])
        revision = marker.get("data-audio-revision", "")
    else:
        raise ValueError("Invalid story kind")
    if not lines or not re.fullmatch(SHA, revision):
        raise ValueError("Missing narrative or source revision")
    bundled = marker.get("data-bundled-revision", "")
    if bundled and not re.fullmatch(SHA, bundled):
        raise ValueError("Malformed bundled revision")
    return Story(slug, revision, fingerprint(lines), bundled, lines)


def slugs_from_sitemap(xml):
    root = ElementTree.fromstring(xml)
    ns = "{http://www.sitemaps.org/schemas/sitemap/0.9}"
    if root.tag != ns + "urlset":
        raise ValueError("Expected Knownable's canonical URL sitemap")
    available = set()
    for element in root.findall(ns + "url/" + ns + "loc"):
        item = re.fullmatch(re.escape(HOST) + "(" + SLUG + ")", element.text or "")
        if item:
            available.add(item.group(1))
    if not available:
        raise ValueError("The sitemap contains no English stories")
    return sorted(available)


def published_slugs():
    request = Request(SITEMAP, headers={"User-Agent": "Knownable audio publisher/1.0"})
    with urlopen(request, timeout=45) as response:
        xml = response.read(12_000_001)
        if response.geturl() not in {SITEMAP, "https://www.knownable.com/sitemap-current.xml"} or len(xml) > 12_000_000:
            raise ValueError("Unexpected sitemap response")
    return slugs_from_sitemap(xml)


def fetch_story(slug):
    return parse_story(fetch_published(slug), slug)


def needs_audio(story, manifest):
    return bool(story and story.revision != story.bundled
                and manifest.get(story.slug, {}).get("revision") != story.revision)


def asset_visible(slug, entry):
    digest, tag = entry["audioSha256"], entry["tag"]
    if not re.fullmatch(SHA, digest) or tag != asset_tag(entry["revision"]):
        return False
    timing = timing_path(slug, entry["revision"], digest)
    if not timing.is_file() or hashlib.sha256(timing.read_bytes()).hexdigest() != entry.get("timingSha256"):
        return False
    url = public_url(slug, digest, tag)
    try:
        with urlopen(Request(url, method="HEAD"), timeout=20) as response:
            return response.status == 200 and int(response.headers.get("Content-Length", 0)) > 0
    except HTTPError as exc:
        if exc.code in (404, 410):
            return False
        raise


def discover(slugs, manifest, fetch=fetch_story, visible=asset_visible):
    items, failed = [], []
    def inspect(slug):
        try:
            story = fetch(slug)
            if not story or story.revision == story.bundled:
                return slug, None, None
            if not needs_audio(story, manifest) and visible(slug, manifest[slug]):
                return slug, None, None
            return slug, story, None
        except Exception as exc:
            return slug, None, str(exc)
    # All English stories are checked, including older edits without a changed date.
    with ThreadPoolExecutor(max_workers=3) as pool:
        for slug, story, error in pool.map(inspect, slugs):
            if error:
                failed.append(slug)
                print(f"Could not inspect {slug}: {error}", file=sys.stderr)
            elif story:
                items.append({"slug": slug, "revision": story.revision, "spoken": story.spoken})
    return items, failed


def limited_batch(items, slot):
    if len(items) <= BATCH:
        return items
    start = (slot * BATCH) % len(items)
    return (items[start:] + items[:start])[:BATCH]


def matches(story, expected):
    return bool(story and story.slug == expected["slug"]
                and story.revision == expected["revision"] and story.spoken == expected["spoken"])


def gh(*args, missing_ok=False):
    result = subprocess.run(["gh", *args], capture_output=True, text=True, encoding="utf8")
    if result.returncode:
        if missing_ok and "HTTP 404" in result.stderr:
            return None
        raise RuntimeError(result.stderr.strip() or "GitHub command failed")
    return result.stdout


def release_assets(tag):
    route = f"repos/{REPO}/releases/tags/{tag}"
    response = gh("api", route, missing_ok=True)
    if response is None:
        gh("release", "create", tag, "--repo", REPO, "--target", "main", "--latest=false",
           "--title", "Knownable audio editions " + tag.split("-")[-1],
           "--notes", "Verified Emma recordings of published English Knownable stories.")
        response = gh("api", route)
    release = json.loads(response)
    if release["draft"]:
        raise ValueError("Incremental release must be public")
    pages = json.loads(gh("api", "--paginate", "--slurp",
                          f"repos/{REPO}/releases/{release['id']}/assets?per_page=100"))
    return [asset for page in pages for asset in page]


def file_name(slug, digest):
    return f"{slug}.{digest[:12]}.mp3"


def timing_path(slug, revision, digest):
    return MANIFEST.parent / "timings" / revision / f"{slug}.{digest[:12]}.json"


def validate_timing(data, story, digest, audio_size):
    if (data.get("version") != 1 or data.get("bodySha256") != story.revision
            or data.get("audioSha256") != digest):
        raise ValueError("Timing belongs to a different recording")
    cues = data.get("cues")
    if not isinstance(cues, list) or not cues or [c.get("text") for c in cues] != story.lines:
        raise ValueError("Timing does not cover the published narrative")
    previous = 0
    for cue in cues:
        start, end = cue.get("startMs"), cue.get("endMs")
        if type(start) is not int or type(end) is not int or not previous <= start < end <= audio_size / 8:
            raise ValueError("Invalid cue on the encoded recording timeline")
        words = cue.get("words")
        if not isinstance(words, list) or not words:
            raise ValueError("The spoken passage is missing word timing")
        transcript = cue["text"].encode("utf-16-le")
        previous_time, previous_offset = start, 0
        for word in words:
            if not isinstance(word, list) or len(word) != 4 or any(type(n) is not int for n in word):
                raise ValueError("Malformed word timing")
            begin, finish, left, right = word
            if not (previous_time <= begin < finish <= end and previous_offset <= left < right <= len(transcript) // 2):
                raise ValueError("Word timing falls outside the passage")
            if any(c.isalnum() or c in "&+=×÷/−" for c in transcript[previous_offset*2:left*2].decode("utf-16-le")):
                raise ValueError("The word sequence skipped printed text")
            if not transcript[left*2:right*2].decode("utf-16-le").strip():
                raise ValueError("Word timing points to whitespace")
            previous_time, previous_offset = finish, right
        if any(c.isalnum() or c in "&+=×÷/−" for c in transcript[previous_offset*2:].decode("utf-16-le")):
            raise ValueError("The word sequence missed the end of the passage")
        previous = end


def asset_tag(revision):
    # Predictable from the source revision even if an earlier manifest push was interrupted.
    return "editions-" + revision[:2]


def public_url(slug, digest, tag):
    return f"https://github.com/{REPO}/releases/download/{tag}/{file_name(slug, digest)}"


def verify_public(slug, digest, tag, size):
    if not re.fullmatch(SLUG, slug) or not re.fullmatch(SHA, digest) or not re.fullmatch(r"editions-[0-9a-f]{2}", tag):
        raise ValueError("Invalid release coordinates")
    if size < 192 or size > 64_000_000:
        raise ValueError("Unexpected MP3 size")
    url = public_url(slug, digest, tag)
    for attempt in range(4):
        try:
            actual, length = hashlib.sha256(), 0
            req = Request(url, headers={"User-Agent": "Knownable audio verifier/1.0"})
            with urlopen(req, timeout=45) as response:
                if response.status != 200 or urlsplit(response.geturl()).hostname not in {"github.com", "release-assets.githubusercontent.com"}:
                    raise ValueError("Unexpected public release response")
                for block in iter(lambda: response.read(65536), b""):
                    length += len(block)
                    if length > size:
                        raise ValueError("Public asset exceeds its declared length")
                    actual.update(block)
            if length != size or actual.hexdigest() != digest:
                raise ValueError("Public asset does not match the expected MP3")
            return
        except (HTTPError, OSError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def existing_asset(story, assets):
    label = f"{story.revision}.{story.spoken}"
    for asset in assets:
        digest = (asset.get("digest") or "").removeprefix("sha256:")
        if (asset.get("label") == label and re.fullmatch(SHA, digest)
                and asset["name"] == file_name(story.slug, digest)):
            sidecar = timing_path(story.slug, story.revision, digest)
            if sidecar.is_file():
                raw = sidecar.read_bytes()
                data = json.loads(raw)
                if not all(cue.get("words") for cue in data.get("cues", [])):
                    continue
                validate_timing(data, story, digest, asset["size"])
                return digest, asset["size"], raw
    return None


def publish_story(expected, workdir, render, fetch=fetch_story):
    story = fetch(expected["slug"])
    if not matches(story, expected) or story.revision == story.bundled:
        return None
    tag = asset_tag(story.revision)
    assets = release_assets(tag)
    existing = existing_asset(story, assets)
    if existing:
        digest, size, raw = existing
    else:
        path = workdir / (story.slug + ".part")
        cues = render(story.lines, path)
        latest = fetch(story.slug)
        if not matches(latest, expected) or latest.bundled == latest.revision:
            return None
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        target = workdir / file_name(story.slug, digest)
        path.replace(target)
        size = target.stat().st_size
        data = {"version": 1, "bodySha256": story.revision, "audioSha256": digest, "cues": cues}
        validate_timing(data, story, digest, size)
        raw = (json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf8")
        # A retry with no verified timing renders a fresh pair. Never attach
        # newly measured timestamps to another run's immutable audio.
        same = next((asset for asset in assets if asset["name"] == target.name), None)
        if same:
            if same.get("digest") != "sha256:" + digest or same["size"] != size:
                raise ValueError("An existing filename has different immutable bytes")
        else:
            gh("release", "upload", tag, f"{target}#{story.revision}.{story.spoken}", "--repo", REPO)
    verify_public(story.slug, digest, tag, size)
    latest = fetch(story.slug)
    if not matches(latest, expected) or latest.bundled == latest.revision:
        return None
    sidecar = timing_path(story.slug, story.revision, digest)
    if sidecar.exists() and sidecar.read_bytes() != raw:
        raise ValueError("An existing timing file has different immutable bytes")
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_bytes(raw)
    return {"revision": story.revision, "audioSha256": digest, "tag": tag,
            "timingSha256": hashlib.sha256(raw).hexdigest()}


def save_manifest(data):
    temporary = MANIFEST.with_suffix(".part")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf8")
    temporary.replace(MANIFEST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["discover", "publish"])
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf8"))
    if args.action == "discover":
        slugs = published_slugs()
        items, failed = discover(slugs, manifest)
        batch = limited_batch(items, int(time.time() // (6 * 3600)))
        args.plan.write_text(json.dumps(batch), encoding="utf8")
        if output := os.environ.get("GITHUB_OUTPUT"):
            with open(output, "a", encoding="utf8") as f:
                f.write(f"count={len(batch)}\nfailed={len(failed)}\n")
        print(f"Checked {len(slugs)} public English routes; {len(items)} recordings needed; "
              f"{len(batch)} selected; {len(failed)} inspection errors.")
        return
    plan = json.loads(args.plan.read_text(encoding="utf8"))
    if not isinstance(plan, list) or len(plan) > BATCH:
        raise ValueError("Invalid batch")
    speaker = None
    def render(lines, path):
        nonlocal speaker
        from render import load_model, write_audio
        from narration_words import align_words
        if speaker is None:
            speaker = load_model(Path(".models"))
        _, cues = write_audio(speaker, lines, path)
        return align_words(path, cues)
    failures = []
    with tempfile.TemporaryDirectory() as folder:
        for item in plan:
            try:
                if not re.fullmatch(SLUG, item["slug"]) or not all(re.fullmatch(SHA, item[k]) for k in ("spoken", "revision")):
                    raise ValueError("Invalid planned edition")
                receipt = publish_story(item, Path(folder), render)
                if receipt:
                    manifest[item["slug"]] = receipt
                    save_manifest(manifest)
                    print("Verified and indexed " + item["slug"], flush=True)
            except Exception as exc:
                failures.append(item["slug"])
                print(f"Could not publish {item['slug']}: {exc}", file=sys.stderr, flush=True)
    if failures:
        raise SystemExit("Unfinished editions: " + ", ".join(failures))


if __name__ == "__main__":
    main()

