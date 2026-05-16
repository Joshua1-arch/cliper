from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

import requests
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from yt_dlp import YoutubeDL

# Clear stale proxy environment variables that often cause connection failures on Windows.
for key in ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"]:
    os.environ.pop(key, None)

try:
    import imageio_ffmpeg
except Exception:  # pragma: no cover - optional runtime fallback
    imageio_ffmpeg = None


APP_DIR = Path(__file__).resolve().parent
DOWNLOAD_DIR = APP_DIR / "downloads"
CLIP_DIR = APP_DIR / "clips"
FRAME_DIR = APP_DIR / "frames"
for directory in (DOWNLOAD_DIR, CLIP_DIR, FRAME_DIR):
    directory.mkdir(exist_ok=True)

load_dotenv(APP_DIR / ".env")

AI_API_KEY = os.getenv("AI_API_KEY", "")
AI_BASE_URL = os.getenv("AI_BASE_URL", "https://api.freemodel.dev/v1")
AI_MODEL = os.getenv("AI_MODEL", "gpt-4o-mini")
TIKTOK_ACCESS_TOKEN = os.getenv("TIKTOK_ACCESS_TOKEN", "")
INSTAGRAM_GRAPH_API_TOKEN = os.getenv("INSTAGRAM_GRAPH_API_TOKEN", "")
INSTAGRAM_USER_ID = os.getenv("INSTAGRAM_USER_ID", "")
INSTAGRAM_PUBLIC_VIDEO_URL = os.getenv("INSTAGRAM_PUBLIC_VIDEO_URL", "")
X_BEARER_TOKEN = os.getenv("X_BEARER_TOKEN", "")
TIKTOK_PRIVACY_LEVEL = os.getenv("TIKTOK_PRIVACY_LEVEL", "SELF_ONLY")

REQUEST_TIMEOUT = 180
META_GRAPH_VERSION = "v24.0"
TIKTOK_CHUNK_SIZE = 10 * 1024 * 1024
X_CHUNK_SIZE = 5 * 1024 * 1024
MAX_ANALYSIS_FRAMES = 18


@dataclass(frozen=True)
class ViralMoment:
    start_timestamp: str
    end_timestamp: str
    caption: str

    @property
    def label(self) -> str:
        return f"{self.start_timestamp} - {self.end_timestamp}: {self.caption}"


class AppError(RuntimeError):
    """User-facing failure that should be displayed without a stack trace."""


def resolve_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    if imageio_ffmpeg is not None:
        try:
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass
    raise AppError("FFmpeg was not found. Install it or keep imageio-ffmpeg installed.")


def clean_caption(text: str, max_len: int = 2200) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text[:max_len].rstrip()


def cleanup_old_files(max_age_hours: int = 24) -> None:
    """Delete files in media directories older than max_age_hours."""
    now = time.time()
    for directory in (DOWNLOAD_DIR, CLIP_DIR, FRAME_DIR):
        for item in directory.glob("*"):
            if item.is_file() and (now - item.stat().st_mtime) > (max_age_hours * 3600):
                try:
                    item.unlink()
                except Exception:
                    pass


def clear_all_data() -> None:
    """Instantly delete all files in media directories and reset state."""
    for directory in (DOWNLOAD_DIR, CLIP_DIR, FRAME_DIR):
        for item in directory.glob("*"):
            if item.is_file():
                try:
                    item.unlink()
                except Exception:
                    pass
    # Reset video-related state
    keys_to_clear = ["source_video_path", "moments", "clip_path", "clip_caption", "viral_trends"]
    for key in keys_to_clear:
        if key in st.session_state:
            st.session_state[key] = None if key != "moments" and key != "viral_trends" else []
    st.rerun()


def search_viral_tweets(query: str) -> list[str]:
    if not X_BEARER_TOKEN or not query.strip():
        return []

    # Search for high-engagement, original tweets in the specified niche.
    clean_query = query.strip()
    api_query = f"{clean_query} -is:retweet min_faves:50 lang:en"
    url = "https://api.x.com/2/tweets/search/recent"
    params = {
        "query": api_query,
        "max_results": 10,
        "tweet.fields": "public_metrics",
    }
    headers = {"Authorization": f"Bearer {X_BEARER_TOKEN}"}

    try:
        # Use direct requests call for search to avoid the AppError wrapper during background prep
        response = requests.get(
            url,
            headers=headers,
            params=params,
            timeout=15,
            proxies={"http": None, "https": None},
        )
        if response.status_code == 200:
            data = response.json()
            return [t["text"] for t in data.get("data", [])]
    except Exception:
        pass
    return []


def run_checked(command: list[str], timeout: int = 180) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise AppError(f"Executable not found: {command[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise AppError(f"Command timed out after {timeout} seconds.") from exc

    if result.returncode != 0:
        message = (result.stderr or result.stdout or "").strip()
        raise AppError(message or f"Command failed with exit code {result.returncode}.")
    return result


def http_request(
    method: str,
    url: str,
    *,
    retries: int = 3,
    timeout: int = REQUEST_TIMEOUT,
    **kwargs: Any,
) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.request(
                method, url, timeout=timeout, proxies={"http": None, "https": None}, **kwargs
            )
            if response.status_code not in {429, 500, 502, 503, 504}:
                return response
            last_error = AppError(
                f"{method} {url} returned {response.status_code}: {response.text[:500]}"
            )
        except requests.RequestException as exc:
            last_error = exc
        if attempt < retries - 1:
            time.sleep(2**attempt)
    raise AppError(str(last_error) if last_error else f"{method} {url} failed.")


def assert_api_ok(response: requests.Response, platform: str) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError as exc:
        raise AppError(f"{platform} returned non-JSON response: {response.text[:500]}") from exc
    if response.status_code >= 400:
        raise AppError(f"{platform} API error {response.status_code}: {payload}")
    return payload


def download_video(video_url: str) -> Path:
    if not video_url.strip():
        raise AppError("Paste a video URL first.")

    ffmpeg = resolve_ffmpeg()
    download_id = uuid.uuid4().hex
    output_template = str(DOWNLOAD_DIR / f"{download_id}.%(ext)s")
    ydl_opts = {
        "format": (
            "bv*[height<=720][ext=mp4]+ba[ext=m4a]/"
            "b[height<=720][ext=mp4]/best[height<=720]/best"
        ),
        "merge_output_format": "mp4",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 3,
        "fragment_retries": 3,
        "socket_timeout": 30,
        "concurrent_fragment_downloads": 4,
        "ffmpeg_location": resolve_ffmpeg(),
        # Windows can keep stale proxy env vars such as 127.0.0.1:9.
        # Force yt-dlp to bypass system proxy settings for direct downloads.
        "proxy": "",
    }

    try:
        with YoutubeDL(ydl_opts) as ydl:
            ydl.extract_info(video_url, download=True)
    except Exception as exc:
        raise AppError(f"yt-dlp could not download this URL: {exc}") from exc

    mp4_path = DOWNLOAD_DIR / f"{download_id}.mp4"
    if mp4_path.exists():
        return mp4_path

    downloaded = sorted(DOWNLOAD_DIR.glob(f"{download_id}.*"), key=lambda p: p.stat().st_mtime)
    if not downloaded:
        raise AppError("Download finished but no video file was found.")

    source = downloaded[-1]
    run_checked([ffmpeg, "-y", "-i", str(source), "-c", "copy", str(mp4_path)], timeout=240)
    return mp4_path


def get_video_duration(video_path: Path) -> float:
    ffmpeg = resolve_ffmpeg()
    ffprobe = Path(ffmpeg).with_name("ffprobe.exe")
    if ffprobe.exists() or shutil.which("ffprobe"):
        probe_command = [
            str(ffprobe) if ffprobe.exists() else "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ]
        result = run_checked(probe_command, timeout=60)
        return float(result.stdout.strip())

    result = subprocess.run(
        [ffmpeg, "-i", str(video_path)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    match = re.search(
        r"Duration:\s*(?P<hours>\d+):(?P<minutes>\d+):(?P<seconds>\d+(?:\.\d+)?)",
        result.stderr or result.stdout,
    )
    if not match:
        raise AppError("Could not read video duration with FFmpeg.")
    return (
        int(match.group("hours")) * 3600
        + int(match.group("minutes")) * 60
        + float(match.group("seconds"))
    )


def parse_timestamp_to_seconds(value: str) -> float:
    value = str(value).strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        return float(value)
    parts = value.split(":")
    if len(parts) not in {2, 3}:
        raise ValueError(f"Invalid timestamp: {value}")
    seconds = float(parts[-1])
    minutes = int(parts[-2])
    hours = int(parts[-3]) if len(parts) == 3 else 0
    return hours * 3600 + minutes * 60 + seconds


def normalize_timestamp(value: str | float | int) -> str:
    total = float(value) if isinstance(value, (int, float)) else parse_timestamp_to_seconds(value)
    if total < 0:
        raise ValueError("Timestamp cannot be negative.")
    hours = int(total // 3600)
    minutes = int((total % 3600) // 60)
    seconds = total % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"


def extract_storyboard_frames(video_path: Path, duration: float) -> list[tuple[float, Path]]:
    """Sample frames so an OpenAI-compatible vision model can inspect the video cheaply."""
    ffmpeg = resolve_ffmpeg()
    run_id = uuid.uuid4().hex
    frame_count = max(1, min(MAX_ANALYSIS_FRAMES, int(duration // 8) or 1))
    timestamps = [
        min(duration - 0.2, max(0.0, (index + 0.5) * duration / frame_count))
        for index in range(frame_count)
    ]

    frames: list[tuple[float, Path]] = []
    for index, timestamp in enumerate(timestamps):
        frame_path = FRAME_DIR / f"{run_id}_{index:02d}_{int(timestamp)}.jpg"
        run_checked(
            [
                ffmpeg,
                "-y",
                "-ss",
                f"{timestamp:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-vf",
                "scale=640:-1",
                "-q:v",
                "5",
                str(frame_path),
            ],
            timeout=45,
        )
        if frame_path.exists() and frame_path.stat().st_size > 0:
            frames.append((timestamp, frame_path))
    if not frames:
        raise AppError("Could not extract frames for AI analysis.")
    return frames


def encode_image_data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def analyze_video_with_ai(video_path: Path, viral_context: list[str] | None = None) -> list[ViralMoment]:
    """Use the configured OpenAI-compatible API instead of Gemini."""
    if not AI_API_KEY:
        raise AppError("AI_API_KEY is missing in .env.")

    duration = get_video_duration(video_path)
    frames = extract_storyboard_frames(video_path, duration)
    timestamp_list = ", ".join(f"{normalize_timestamp(ts)}" for ts, _ in frames)

    context_block = ""
    if viral_context:
        context_block = "\n\nCURRENT VIRAL TRENDS IN THIS NICHE:\n- " + "\n- ".join(viral_context)

    prompt = f"""
You are analyzing sampled storyboard frames from a source video.
Video duration: {normalize_timestamp(duration)}.
Frame timestamps included: {timestamp_list}.
{context_block}

Pick the top 3 most viral-worthy short-form clip windows.
Use visual evidence from the frames and infer likely high-energy sections.
If viral trends are provided above, try to select moments that align with what's currently trending.

Return ONLY valid JSON in this exact shape:
{{
  "moments": [
    {{
      "START_TIMESTAMP": "HH:MM:SS.mmm",
      "END_TIMESTAMP": "HH:MM:SS.mmm",
      "SHORT_DESCRIPTION": "short social caption"
    }}
  ]
}}

Rules:
- Return exactly 3 moments.
- Keep each clip 10 to 60 seconds.
- Timestamps must stay within the video duration.
- Prefer moments centered around interesting frame timestamps.
- No markdown, no prose, no extra keys.
""".strip()

    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for timestamp, frame_path in frames:
        content.append({"type": "text", "text": f"Frame at {normalize_timestamp(timestamp)}"})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": encode_image_data_url(frame_path), "detail": "low"},
            }
        )

    # Use a custom httpx client to explicitly bypass system proxies.
    http_client = httpx.Client(trust_env=False, timeout=REQUEST_TIMEOUT)
    client = OpenAI(api_key=AI_API_KEY, base_url=AI_BASE_URL, http_client=http_client)
    try:
        response = client.chat.completions.create(
            model=AI_MODEL,
            messages=[{"role": "user", "content": content}],
            temperature=0.25,
            response_format={"type": "json_object"},
        )
        text = response.choices[0].message.content or ""
    except Exception as exc:
        raise AppError(f"AI analysis failed through {AI_BASE_URL}: {exc}") from exc

    return clamp_moments(parse_moments(text), duration)


def strip_code_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text).strip()
    return text


def parse_moments(raw_text: str) -> list[ViralMoment]:
    cleaned = strip_code_fence(raw_text)
    try:
        payload = json.loads(cleaned)
        rows = payload["moments"] if isinstance(payload, dict) else payload
    except Exception:
        rows = []
        pattern = re.compile(
            r"START_TIMESTAMP\s*[:=]\s*(?P<start>[0-9:.]+).*?"
            r"END_TIMESTAMP\s*[:=]\s*(?P<end>[0-9:.]+).*?"
            r"(?:SHORT_DESCRIPTION|CAPTION)\s*[:=]\s*(?P<caption>.+?)(?=\n\s*START_TIMESTAMP|\Z)",
            re.IGNORECASE | re.DOTALL,
        )
        for match in pattern.finditer(cleaned):
            rows.append(
                {
                    "START_TIMESTAMP": match.group("start"),
                    "END_TIMESTAMP": match.group("end"),
                    "SHORT_DESCRIPTION": match.group("caption").strip(),
                }
            )

    moments: list[ViralMoment] = []
    for row in rows:
        start = normalize_timestamp(row.get("START_TIMESTAMP") or row.get("start"))
        end = normalize_timestamp(row.get("END_TIMESTAMP") or row.get("end"))
        if parse_timestamp_to_seconds(end) <= parse_timestamp_to_seconds(start):
            continue
        caption = clean_caption(
            row.get("SHORT_DESCRIPTION")
            or row.get("caption")
            or row.get("description")
            or "Viral clip"
        )
        moments.append(ViralMoment(start, end, caption))

    if not moments:
        raise AppError(f"Could not parse AI response:\n{raw_text[:1000]}")
    return moments[:3]


def clamp_moments(moments: list[ViralMoment], duration: float) -> list[ViralMoment]:
    safe: list[ViralMoment] = []
    for moment in moments:
        start = max(0.0, min(parse_timestamp_to_seconds(moment.start_timestamp), duration - 1))
        end = max(start + 1.0, min(parse_timestamp_to_seconds(moment.end_timestamp), duration))
        safe.append(ViralMoment(normalize_timestamp(start), normalize_timestamp(end), moment.caption))
    return safe


def cut_clip(source_path: Path, moment: ViralMoment, watermark: str = "") -> Path:
    ffmpeg = resolve_ffmpeg()
    output_path = CLIP_DIR / f"clip_{uuid.uuid4().hex}.mp4"

    # If watermarking, we MUST re-encode. If not, we can use "copy" for speed.
    if watermark:
        # Draw text in bottom-right with a subtle shadow for readability.
        vf_filter = (
            f"drawtext=text='{watermark}':x=W-tw-20:y=H-th-20:"
            "fontsize=36:fontcolor=white@0.7:shadowcolor=black:shadowx=2:shadowy=2"
        )
        command = [
            ffmpeg,
            "-y",
            "-ss",
            moment.start_timestamp,
            "-to",
            moment.end_timestamp,
            "-i",
            str(source_path),
            "-vf",
            vf_filter,
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "22",
            "-c:a",
            "aac",
            "-avoid_negative_ts",
            "make_zero",
            str(output_path),
        ]
    else:
        command = [
            ffmpeg,
            "-y",
            "-ss",
            moment.start_timestamp,
            "-to",
            moment.end_timestamp,
            "-i",
            str(source_path),
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            str(output_path),
        ]

    run_checked(command, timeout=180)
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise AppError("FFmpeg produced an empty clip.")
    return output_path


def post_to_tiktok(video_path: Path, caption: str) -> dict[str, Any]:
    if not TIKTOK_ACCESS_TOKEN:
        raise AppError("TIKTOK_ACCESS_TOKEN is missing in .env.")

    file_size = video_path.stat().st_size
    chunk_size = min(TIKTOK_CHUNK_SIZE, file_size)
    total_chunks = math.ceil(file_size / chunk_size)
    headers = {
        "Authorization": f"Bearer {TIKTOK_ACCESS_TOKEN}",
        "Content-Type": "application/json; charset=UTF-8",
    }
    body = {
        "post_info": {
            "title": clean_caption(caption),
            "privacy_level": TIKTOK_PRIVACY_LEVEL,
            "disable_duet": False,
            "disable_comment": False,
            "disable_stitch": False,
            "video_cover_timestamp_ms": 1000,
        },
        "source_info": {
            "source": "FILE_UPLOAD",
            "video_size": file_size,
            "chunk_size": chunk_size,
            "total_chunk_count": total_chunks,
        },
    }

    payload = assert_api_ok(
        http_request(
            "POST",
            "https://open.tiktokapis.com/v2/post/publish/video/init/",
            headers=headers,
            json=body,
        ),
        "TikTok",
    )
    if payload.get("error", {}).get("code") not in {None, "ok"}:
        raise AppError(f"TikTok API error: {payload}")

    upload_url = payload.get("data", {}).get("upload_url")
    publish_id = payload.get("data", {}).get("publish_id")
    if not upload_url:
        raise AppError(f"TikTok did not return an upload URL: {payload}")

    with video_path.open("rb") as file_handle:
        for index in range(total_chunks):
            start = index * chunk_size
            chunk = file_handle.read(chunk_size)
            end = start + len(chunk) - 1
            upload_response = http_request(
                "PUT",
                upload_url,
                headers={
                    "Content-Type": "video/mp4",
                    "Content-Length": str(len(chunk)),
                    "Content-Range": f"bytes {start}-{end}/{file_size}",
                },
                data=chunk,
                timeout=180,
            )
            if upload_response.status_code >= 400:
                raise AppError(
                    f"TikTok upload failed {upload_response.status_code}: "
                    f"{upload_response.text[:500]}"
                )

    return {"publish_id": publish_id, "raw": payload}


def post_to_instagram_reels(caption: str) -> dict[str, Any]:
    if not INSTAGRAM_GRAPH_API_TOKEN:
        raise AppError("INSTAGRAM_GRAPH_API_TOKEN is missing in .env.")
    if not INSTAGRAM_USER_ID:
        raise AppError("INSTAGRAM_USER_ID is missing in .env.")
    if not INSTAGRAM_PUBLIC_VIDEO_URL:
        raise AppError("INSTAGRAM_PUBLIC_VIDEO_URL is missing in .env.")

    base_url = f"https://graph.facebook.com/{META_GRAPH_VERSION}"
    create_payload = assert_api_ok(
        http_request(
            "POST",
            f"{base_url}/{INSTAGRAM_USER_ID}/media",
            data={
                "media_type": "REELS",
                "video_url": INSTAGRAM_PUBLIC_VIDEO_URL,
                "caption": clean_caption(caption),
                "share_to_feed": "true",
                "access_token": INSTAGRAM_GRAPH_API_TOKEN,
            },
        ),
        "Instagram",
    )
    container_id = create_payload.get("id")
    if not container_id:
        raise AppError(f"Instagram did not return a media container ID: {create_payload}")

    deadline = time.time() + 300
    while time.time() < deadline:
        status_payload = assert_api_ok(
            http_request(
                "GET",
                f"{base_url}/{container_id}",
                params={
                    "fields": "status_code,status",
                    "access_token": INSTAGRAM_GRAPH_API_TOKEN,
                },
            ),
            "Instagram",
        )
        if status_payload.get("status_code") == "FINISHED":
            break
        if status_payload.get("status_code") == "ERROR":
            raise AppError(f"Instagram container processing failed: {status_payload}")
        time.sleep(10)
    else:
        raise AppError("Instagram container processing timed out.")

    return assert_api_ok(
        http_request(
            "POST",
            f"{base_url}/{INSTAGRAM_USER_ID}/media_publish",
            data={"creation_id": container_id, "access_token": INSTAGRAM_GRAPH_API_TOKEN},
        ),
        "Instagram",
    )


def upload_video_to_x(video_path: Path) -> str:
    if not X_BEARER_TOKEN:
        raise AppError("X_BEARER_TOKEN is missing in .env.")

    upload_url = "https://api.x.com/2/media/upload"
    headers = {"Authorization": f"Bearer {X_BEARER_TOKEN}"}
    file_size = video_path.stat().st_size
    init_payload = assert_api_ok(
        http_request(
            "POST",
            f"{upload_url}/initialize",
            headers={**headers, "Content-Type": "application/json"},
            json={
                "media_type": "video/mp4",
                "total_bytes": file_size,
                "media_category": "tweet_video",
            },
        ),
        "X",
    )
    media_id = init_payload.get("data", {}).get("id")
    if not media_id:
        raise AppError(f"X did not return a media ID: {init_payload}")

    with video_path.open("rb") as file_handle:
        segment_index = 0
        while True:
            chunk = file_handle.read(X_CHUNK_SIZE)
            if not chunk:
                break
            append_response = http_request(
                "POST",
                f"{upload_url}/{media_id}/append",
                headers=headers,
                data={"segment_index": str(segment_index)},
                files={"media": (f"chunk-{segment_index}.mp4", chunk, "video/mp4")},
                timeout=180,
            )
            if append_response.status_code >= 400:
                raise AppError(
                    f"X media append failed {append_response.status_code}: "
                    f"{append_response.text[:500]}"
                )
            segment_index += 1

    finalize_payload = assert_api_ok(
        http_request("POST", f"{upload_url}/{media_id}/finalize", headers=headers),
        "X",
    )
    wait_for_x_processing(media_id, finalize_payload.get("data", {}).get("processing_info"))
    return media_id


def wait_for_x_processing(media_id: str, processing_info: dict[str, Any] | None) -> None:
    if not processing_info:
        return

    upload_url = "https://api.x.com/2/media/upload"
    headers = {"Authorization": f"Bearer {X_BEARER_TOKEN}"}
    deadline = time.time() + 300
    while time.time() < deadline:
        state = processing_info.get("state")
        if state == "succeeded":
            return
        if state == "failed":
            raise AppError(f"X media processing failed: {processing_info}")
        time.sleep(int(processing_info.get("check_after_secs", 3)))
        status_payload = assert_api_ok(
            http_request("GET", f"{upload_url}/{media_id}", headers=headers),
            "X",
        )
        processing_info = status_payload.get("data", {}).get("processing_info", {})
    raise AppError("X media processing timed out.")


def post_to_x(video_path: Path, caption: str) -> dict[str, Any]:
    media_id = upload_video_to_x(video_path)
    return assert_api_ok(
        http_request(
            "POST",
            "https://api.x.com/2/tweets",
            headers={
                "Authorization": f"Bearer {X_BEARER_TOKEN}",
                "Content-Type": "application/json",
            },
            json={
                "text": clean_caption(caption, max_len=280),
                "media": {"media_ids": [media_id]},
            },
        ),
        "X",
    )


def auto_post(video_path: Path, caption: str) -> dict[str, Any]:
    results: dict[str, Any] = {}

    if TIKTOK_ACCESS_TOKEN:
        try:
            results["TikTok"] = post_to_tiktok(video_path, caption)
        except Exception as exc:
            results["TikTok"] = {"error": str(exc)}

    if INSTAGRAM_GRAPH_API_TOKEN:
        try:
            results["Instagram"] = post_to_instagram_reels(caption)
        except Exception as exc:
            results["Instagram"] = {"error": str(exc)}

    if X_BEARER_TOKEN:
        try:
            results["X"] = post_to_x(video_path, caption)
        except Exception as exc:
            results["X"] = {"error": str(exc)}

    if not results:
        raise AppError("Add at least one social token in .env.")
    return results


def init_state() -> None:
    defaults = {
        "source_video_path": None,
        "moments": [],
        "selected_moment_index": 0,
        "clip_path": None,
        "clip_caption": "",
        "viral_trends": [],
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def render_sidebar() -> None:
    st.sidebar.header("Configuration")
    st.sidebar.caption("Secrets are loaded from .env, not the browser.")

    st.sidebar.subheader("Output Settings")
    st.session_state.watermark_text = st.sidebar.text_input(
        "Watermark Text", value="@ViralClips", help="Added to bottom-right of clips"
    )
    st.session_state.cleanup_age = st.sidebar.slider(
        "Auto-Cleanup (Hours)", 1, 72, 24, help="Delete old files after X hours"
    )

    st.sidebar.divider()
    st.sidebar.subheader("Management")
    if st.sidebar.button("🔥 Clear All Media Data", use_container_width=True, type="primary"):
        clear_all_data()

    st.sidebar.divider()
    st.sidebar.write("AI:", "configured" if AI_API_KEY else "missing AI_API_KEY")
    st.sidebar.write("TikTok:", "configured" if TIKTOK_ACCESS_TOKEN else "not configured")
    st.sidebar.write("Instagram:", "configured" if INSTAGRAM_GRAPH_API_TOKEN else "not configured")
    st.sidebar.write("X:", "configured" if X_BEARER_TOKEN else "not configured")

    with st.sidebar.expander("Required .env keys", expanded=False):
        st.code(
            "AI_API_KEY=your_freemodel_key\n"
            "AI_BASE_URL=https://api.freemodel.dev/v1\n"
            "AI_MODEL=gpt-4o-mini\n"
            "TIKTOK_ACCESS_TOKEN=\n"
            "INSTAGRAM_GRAPH_API_TOKEN=\n"
            "INSTAGRAM_USER_ID=\n"
            "INSTAGRAM_PUBLIC_VIDEO_URL=\n"
            "X_BEARER_TOKEN=\n"
            "TIKTOK_PRIVACY_LEVEL=SELF_ONLY",
            language="dotenv",
        )


def render_history() -> None:
    """Display the last few clips from the clips directory."""
    st.divider()
    st.header("🎬 Recently Created Clips")
    clips = sorted(CLIP_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)

    if not clips:
        st.info("No clips created yet. Start by fetching and cutting a video!")
        return

    # Display clips in a 2-column grid
    cols = st.columns(2)
    for index, clip_path in enumerate(clips[:6]):  # Show the last 6 clips
        with cols[index % 2]:
            with st.container(border=True):
                st.video(str(clip_path))
                st.caption(f"File: {clip_path.name}")
                
                # Download button
                with clip_path.open("rb") as f:
                    st.download_button(
                        "📥 Download",
                        data=f,
                        file_name=clip_path.name,
                        mime="video/mp4",
                        key=f"history_dl_{clip_path.name}",
                        use_container_width=True,
                    )
                
                # Auto-post section for historical clips
                with st.expander("🚀 Post to Socials", expanded=False):
                    history_cap = st.text_area(
                        "Caption", 
                        value="Viral moment! #clips #ai", 
                        key=f"hist_cap_{clip_path.name}",
                        height=100
                    )
                    if st.button("Post to All Configured", key=f"hist_post_{clip_path.name}", use_container_width=True):
                        try:
                            with st.spinner("Posting historical clip..."):
                                results = auto_post(clip_path, history_cap)
                                st.success("Post workflow finished!")
                                st.json(results)
                        except Exception as exc:
                            st.error(str(exc))


def main() -> None:
    st.set_page_config(page_title="AI Viral Clip Factory", layout="wide")
    init_state()
    render_sidebar()

    st.title("AI Viral Clip Factory")
    cleanup_old_files(st.session_state.get("cleanup_age", 24))

    col1, col2 = st.columns([2, 1])
    with col1:
        video_url = st.text_input("Video URL", placeholder="YouTube, TikTok, or Twitch")
        uploaded_file = st.file_uploader("Or upload a video file", type=["mp4", "mov", "mkv"])
    with col2:
        niche = st.text_input("Viral Niche", placeholder="#crypto, gaming, etc.")

    if st.button("Fetch & Analyze", type="primary", use_container_width=True):
        try:
            with st.status("Initializing...", expanded=True) as status:
                if niche.strip() and X_BEARER_TOKEN:
                    status.update(label=f"Searching X for viral trends in '{niche}'...")
                    st.session_state.viral_trends = search_viral_tweets(niche)

                source_path = None
                if uploaded_file:
                    status.update(label="Saving uploaded video...", state="running")
                    source_path = DOWNLOAD_DIR / f"upload_{uuid.uuid4().hex}_{uploaded_file.name}"
                    source_path.write_bytes(uploaded_file.getbuffer())
                elif video_url.strip():
                    status.update(label="Downloading source video...", state="running")
                    source_path = download_video(video_url)
                else:
                    raise AppError("Provide a URL or upload a file.")

                st.session_state.source_video_path = str(source_path)

                status.update(label=f"Analyzing with {AI_MODEL}...", state="running")
                st.session_state.moments = analyze_video_with_ai(
                    source_path, st.session_state.viral_trends
                )
                st.session_state.clip_path = None
                status.update(label="Analysis complete.", state="complete")
        except Exception as exc:
            st.error(str(exc))

    if st.session_state.viral_trends:
        with st.expander("Current Viral Trends Found", expanded=False):
            for trend in st.session_state.viral_trends:
                st.caption(f"🐦 {trend[:200]}...")

    source_video_path = st.session_state.get("source_video_path")
    moments: list[ViralMoment] = st.session_state.get("moments", [])

    if source_video_path:
        st.caption(f"Source: {source_video_path}")

    if moments:
        selected = st.radio(
            "Viral moments",
            options=list(range(len(moments))),
            format_func=lambda index: moments[index].label,
        )
        st.session_state.selected_moment_index = selected

        if st.button("Cut & Preview", use_container_width=True):
            try:
                clip_path = cut_clip(
                    Path(source_video_path),
                    moments[selected],
                    st.session_state.get("watermark_text", ""),
                )
                st.session_state.clip_path = str(clip_path)
                st.session_state.clip_caption = moments[selected].caption
            except Exception as exc:
                st.error(str(exc))

    # Manual Override Section
    if source_video_path:
        with st.expander("✂️ Manual Clip Override", expanded=False):
            st.caption("Manually specify a timeline to cut a clip exactly where you want.")
            m_col1, m_col2 = st.columns(2)
            with m_col1:
                m_start = st.text_input("Start (HH:MM:SS)", value="00:00:00")
            with m_col2:
                m_end = st.text_input("End (HH:MM:SS)", value="00:00:10")
            
            m_caption = st.text_input("Manual Clip Caption", value="Viral moment!")
            
            if st.button("Cut Manual Clip", use_container_width=True, type="secondary"):
                try:
                    with st.status("Cutting manual clip...") as status:
                        manual_moment = ViralMoment(m_start, m_end, m_caption)
                        clip_path = cut_clip(
                            Path(source_video_path),
                            manual_moment,
                            st.session_state.get("watermark_text", ""),
                        )
                        st.session_state.clip_path = str(clip_path)
                        st.session_state.clip_caption = m_caption
                        status.update(label="Manual clip ready!", state="complete")
                        st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    clip_path = st.session_state.get("clip_path")
    if clip_path:
        st.subheader("Preview")
        st.video(clip_path)

        with Path(clip_path).open("rb") as f:
            st.download_button(
                "📥 Download Clip to Device",
                data=f,
                file_name=f"viral_clip_{int(time.time())}.mp4",
                mime="video/mp4",
                use_container_width=True,
            )

        st.text_area("Caption", value=st.session_state.clip_caption, key="caption_editor")

        if st.button("Auto-Post Video", type="primary", use_container_width=True):
            try:
                results = auto_post(Path(clip_path), st.session_state.caption_editor)
                st.success("Posting workflow finished.")
                st.json(results)
            except Exception as exc:
                st.error(str(exc))

    render_history()


if __name__ == "__main__":
    main()
