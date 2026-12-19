#!/usr/bin/env python3
"""Fetch a YouTube lesson's metadata, description and transcript as plain text.

Usage:
    python fetch_lesson.py <youtube-url-or-id> [--out lesson.txt] [--chunk 30]

Prints (or writes) a header with title / channel / duration / description / links,
followed by the transcript grouped into ~30-second blocks prefixed with [m:ss].

Needs: pip install youtube-transcript-api
Exit code 2 means the transcript could not be fetched (use the browser fallback in SKILL.md).
"""
import argparse
import json
import re
import sys
import urllib.parse
import urllib.request

UA = {"User-Agent": "Mozilla/5.0", "Accept-Language": "en-US,en;q=0.8"}


def video_id(url_or_id: str) -> str:
    if re.fullmatch(r"[\w-]{11}", url_or_id):
        return url_or_id
    u = urllib.parse.urlparse(url_or_id)
    if u.hostname and u.hostname.endswith("youtu.be"):
        return u.path.lstrip("/")[:11]
    qs = urllib.parse.parse_qs(u.query)
    if "v" in qs:
        return qs["v"][0]
    m = re.search(r"/(?:shorts|embed|live)/([\w-]{11})", u.path)
    if m:
        return m.group(1)
    sys.exit(f"Cannot extract a video id from {url_or_id!r}")


def get(url: str) -> str:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
        return r.read().decode("utf-8", "replace")


def metadata(vid: str) -> dict:
    meta = {"id": vid, "url": f"https://www.youtube.com/watch?v={vid}"}
    try:
        o = json.loads(get(f"https://www.youtube.com/oembed?format=json&url={urllib.parse.quote(meta['url'])}"))
        meta.update(title=o.get("title"), channel=o.get("author_name"))
    except Exception as e:  # noqa: BLE001 - metadata is best effort
        meta["oembed_error"] = str(e)
    try:
        html = get(meta["url"])
        m = re.search(r"ytInitialPlayerResponse\s*=\s*(\{.+?\});(?:var|</script>)", html)
        if m:
            vd = json.loads(m.group(1)).get("videoDetails", {})
            meta.setdefault("title", vd.get("title"))
            meta.setdefault("channel", vd.get("author"))
            meta["duration_s"] = int(vd.get("lengthSeconds", 0)) or None
            meta["description"] = vd.get("shortDescription") or ""
    except Exception as e:  # noqa: BLE001
        meta["page_error"] = str(e)
    meta["links"] = sorted(set(re.findall(r"https?://\S+", meta.get("description") or "")))
    return meta


def transcript(vid: str, chunk: int):
    from youtube_transcript_api import YouTubeTranscriptApi

    api = YouTubeTranscriptApi()
    tracks = list(api.list(vid))
    # Prefer a manual track over auto-generated; any language is fine (notes are written in English).
    tracks.sort(key=lambda t: t.is_generated)
    track = tracks[0]
    snippets = track.fetch().snippets
    blocks, cur, start = [], [], None
    for s in snippets:
        if start is None:
            start = s.start
        cur.append(s.text.replace("\n", " "))
        if s.start + s.duration - start >= chunk:
            blocks.append((start, " ".join(cur)))
            cur, start = [], None
    if cur:
        blocks.append((start, " ".join(cur)))
    return track.language_code, track.is_generated, blocks


def ts(sec: float) -> str:
    sec = int(sec)
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out")
    ap.add_argument("--chunk", type=int, default=30, help="seconds per transcript block")
    a = ap.parse_args()

    vid = video_id(a.video)
    meta = metadata(vid)
    lines = [f"{k}: {v}" for k, v in meta.items() if k not in ("description", "links")]
    lines += ["links_in_description:"] + [f"  - {l}" for l in meta["links"]]
    lines += ["description:", meta.get("description") or "(none)", ""]
    code = 0
    try:
        lang, generated, blocks = transcript(vid, a.chunk)
        lines.append(f"transcript (lang={lang}, auto_generated={generated}, blocks={len(blocks)}):")
        lines += [f"[{ts(t)}] {txt}" for t, txt in blocks]
    except Exception as e:  # noqa: BLE001
        lines.append(f"TRANSCRIPT_UNAVAILABLE: {type(e).__name__}: {e}")
        code = 2
    text = "\n".join(lines) + "\n"
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {a.out} ({len(text)} chars)")
    else:
        sys.stdout.write(text)
    sys.exit(code)


if __name__ == "__main__":
    main()
