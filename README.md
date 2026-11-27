# Knownable article narration

This publisher builds British English MP3 recordings with Kokoro's Emma voice. The catalogue contains the slugs and spoken text fingerprints of public stories on www.knownable.com, grouped by expected reading time. Each worker reads the article from its public canonical URL and checks the fingerprint before synthesis.

The manually dispatched workflow uses 16 standard Ubuntu runners and creates one draft release. Each group produces a ZIP of mono 24 kHz MP3s and a receipt for each article. A rerun reuses completed groups from the same workflow run. Knownable verifies the source and recording against the website before publication.

The incremental workflow checks Knownable's public English story sitemap every six hours and can also be run manually. A page qualifies only when it contains Knownable's Emma marker and its current text needs a recording. The worker checks the source before and after recording. It publishes at most four changes per run and retries unfinished articles on following runs.

Each entry in `editions.json` gives the source revision, full MP3 SHA256 and public release tag. The filename is the article slug, a dot, the first twelve characters of the audio SHA256 and `.mp3`. The workflow downloads and checks the public release asset before adding the receipt. Older recordings retain their original addresses. Browsers can use ordinary MP3 playback and seeking.

For a local check, install Python 3.11.9 and the locked Linux dependencies, then run `python render.py --shard 0 --check-only`. To synthesize that group, omit `--check-only`. Model and voice files are downloaded from the upstream release, checked against pinned SHA256 values and retained locally.

The [Kokoro model](https://huggingface.co/hexgrad/Kokoro-82M) uses the Apache 2.0 license. The [Kokoro ONNX conversion and runtime](https://github.com/thewh1teagle/kokoro-onnx) use the upstream model files and MIT licensed runtime. The renderer selects the `bf_emma` speaker and en-gb pronunciation. The [model release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0) supplies the weights and speaker bank. Software dependencies retain their upstream licenses. Article text and recordings remain subject to their publisher's rights.
