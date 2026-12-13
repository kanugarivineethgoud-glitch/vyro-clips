
import hashlib
import http.client
import ipaddress
import json
import logging
import os
import re
import secrets
import shutil
import socket
import sqlite3
import ssl
import subprocess
import threading
import uuid
import time

from pathlib import Path
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from urllib.parse import urlparse, parse_qs, urlencode, urlsplit, urlunsplit, urljoin, quote, unquote
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi import Request as ClientRequest  # alias: the name Request already means urllib.request.Request here
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel
from faster_whisper import WhisperModel
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector


# =========================================================
# VYRO CLIPS 4.0.3  (test build on top of the 4.0 engine, commit cc76591)
# UPLOAD + URL IMPORT + YOUTUBE INSPECTOR + LIVEPULSE + CHAT
# =========================================================

VERSION = "4.0.4"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("vyro")

app = FastAPI(
    title="VYRO CLIPS API",
    version=VERSION,
    description=(
        "Video highlight generation, YouTube inspection, "
        "LivePulse and live-chat analysis."
    )
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE = Path(__file__).resolve().parent / "storage"
UPLOADS = BASE / "uploads"
OUTPUTS = BASE / "clips"
DATABASE = BASE / "jobs.sqlite3"

UPLOADS.mkdir(parents=True, exist_ok=True)
OUTPUTS.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_SIZE = 250 * 1024 * 1024
MAX_CLIPS = 5
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}
# Containers ffprobe may report for the allowed formats (checked on the real file content)
ALLOWED_CONTAINERS = {"mov", "mp4", "matroska", "webm", "avi"}

executor = ThreadPoolExecutor(max_workers=1)
whisper_model = None

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "").strip()

YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}

VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")


# =========================================================
# REQUEST MODELS
# =========================================================

class YouTubeRequest(BaseModel):
    url: str


class YouTubeLiveChatRequest(BaseModel):
    url: str
    page_token: str | None = None


class UrlRequest(BaseModel):
    url: str


# =========================================================
# YOUTUBE URL VALIDATION
# =========================================================

def extract_youtube_video_id(raw_url):
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise HTTPException(400, "Please provide a YouTube URL.")

    raw_url = raw_url.strip()

    if len(raw_url) > 2048:
        raise HTTPException(400, "The supplied URL is too long.")

    try:
        parsed = urlparse(raw_url)
        if parsed.port:
            raise HTTPException(400, "Unsupported YouTube URL.")
    except ValueError:
        raise HTTPException(400, "Invalid URL.")

    if parsed.scheme.lower() != "https":
        raise HTTPException(400, "Please use an HTTPS YouTube URL.")

    if parsed.username or parsed.password:
        raise HTTPException(400, "Unsupported YouTube URL.")

    host = (parsed.hostname or "").lower()

    if host not in YOUTUBE_HOSTS:
        raise HTTPException(400, "Only supported YouTube URLs are accepted.")

    parts = [part for part in parsed.path.split("/") if part]
    video_id = None

    if host == "youtu.be":
        if parts:
            video_id = parts[0]
    elif parsed.path == "/watch":
        video_id = parse_qs(parsed.query).get("v", [None])[0]
    elif len(parts) >= 2 and parts[0] in {
        "shorts", "live", "embed", "v"
    }:
        video_id = parts[1]

    if not video_id or not VIDEO_ID_PATTERN.fullmatch(video_id):
        raise HTTPException(
            400,
            "Could not identify a valid YouTube video ID."
        )

    return video_id


def canonical_youtube_url(video_id):
    return (
        "https://www.youtube.com/watch?"
        + urlencode({"v": video_id})
    )


# =========================================================
# YOUTUBE API
# =========================================================

def youtube_api_get(endpoint, params):
    if not YOUTUBE_API_KEY:
        raise HTTPException(
            503,
            "YouTube API key is not configured on the server."
        )

    request_params = dict(params)
    request_params["key"] = YOUTUBE_API_KEY

    api_url = (
        "https://www.googleapis.com/youtube/v3/"
        + endpoint
        + "?"
        + urlencode(request_params)
    )

    request = Request(
        api_url,
        headers={"User-Agent": f"VYRO-CLIPS/{VERSION}"}
    )

    try:
        with urlopen(request, timeout=15) as response:
            return json.loads(
                response.read(2 * 1024 * 1024).decode("utf-8")
            )

    except HTTPError as error:
        reason = ""

        try:
            body = json.loads(
                error.read(256 * 1024).decode("utf-8")
            )
            errors = body.get("error", {}).get("errors", [])
            if errors:
                reason = errors[0].get("reason", "")
        except Exception:
            pass

        if reason == "quotaExceeded":
            raise HTTPException(
                429,
                "YouTube API quota reached. Please try again later."
            )

        if reason in {
            "liveChatDisabled",
            "liveChatEnded",
            "liveChatNotFound"
        }:
            raise HTTPException(
                409,
                "This live chat is disabled, ended or unavailable."
            )

        if error.code == 403:
            raise HTTPException(
                403,
                "YouTube denied access. Check the API key and quota."
            )

        if error.code == 404:
            raise HTTPException(404, "YouTube resource not found.")

        raise HTTPException(502, "YouTube returned an API error.")

    except (URLError, TimeoutError):
        raise HTTPException(
            502,
            "Could not connect to YouTube. Please try again."
        )

    except (ValueError, UnicodeDecodeError):
        raise HTTPException(
            502,
            "YouTube returned an invalid response."
        )


# =========================================================
# YOUTUBE INSPECTOR
# =========================================================

def fetch_youtube_metadata(video_id):
    video_url = canonical_youtube_url(video_id)

    oembed_url = (
        "https://www.youtube.com/oembed?"
        + urlencode({"url": video_url, "format": "json"})
    )

    request = Request(
        oembed_url,
        headers={"User-Agent": f"VYRO-CLIPS/{VERSION}"}
    )

    try:
        with urlopen(request, timeout=12) as response:
            payload = json.loads(
                response.read(1024 * 1024).decode("utf-8")
            )

    except HTTPError as error:
        if error.code in (400, 401, 403, 404):
            raise HTTPException(
                422,
                "YouTube could not provide public information for this video."
            )
        raise HTTPException(502, "YouTube metadata service error.")

    except (URLError, TimeoutError):
        raise HTTPException(502, "Could not reach YouTube.")

    except (ValueError, UnicodeDecodeError):
        raise HTTPException(502, "YouTube returned invalid metadata.")

    return {
        "ok": True,
        "provider": "YouTube",
        "video_id": video_id,
        "url": video_url,
        "title": payload.get("title"),
        "channel": payload.get("author_name"),
        "channel_url": payload.get("author_url"),
        "thumbnail": payload.get("thumbnail_url"),
        "live_status": "unknown",
        "live_chat": "not_checked",
        "footage_access": "not_provided",
        "message": (
            "Video information retrieved. Upload matching footage "
            "that you own or are authorised to use to create clips."
        )
    }


# =========================================================
# LIVEPULSE
# =========================================================

def fetch_youtube_live_status(video_id):
    data = youtube_api_get(
        "videos",
        {
            "part": "snippet,liveStreamingDetails",
            "id": video_id
        }
    )

    items = data.get("items", [])

    if not items:
        raise HTTPException(404, "YouTube did not return this video.")

    item = items[0]
    snippet = item.get("snippet", {})
    details = item.get("liveStreamingDetails", {})

    broadcast = snippet.get("liveBroadcastContent", "none")

    if broadcast == "live":
        status = "live"
    elif broadcast == "upcoming":
        status = "upcoming"
    else:
        status = "not_live"

    active_chat_id = details.get("activeLiveChatId")

    result = {
        "ok": True,
        "provider": "YouTube Data API v3",
        "video_id": video_id,
        "url": canonical_youtube_url(video_id),
        "title": snippet.get("title"),
        "channel": snippet.get("channelTitle"),
        "live_status": status,
        "live_chat_available": bool(active_chat_id),
        "live_chat_messages": "not_read",
        "footage_access": "not_provided",
        "message": (
            "Live status checked. Chat availability does not provide "
            "access to the video footage."
        )
    }

    for source_key, output_key in (
        ("actualStartTime", "actual_start_time"),
        ("scheduledStartTime", "scheduled_start_time"),
        ("concurrentViewers", "concurrent_viewers"),
    ):
        if details.get(source_key) is not None:
            result[output_key] = details[source_key]

    return result


# =========================================================
# LIVE CHAT ANALYSIS
# =========================================================

def analyse_live_chat_messages(items, actual_start_time=None):
    stop_words = {
        "the", "and", "for", "you", "are", "this", "that",
        "with", "have", "what", "when", "where", "why",
        "how", "who", "was", "were", "will", "would",
        "can", "could", "should", "just", "not", "but",
        "all", "they", "them", "his", "her", "she", "him",
        "its", "our", "your", "from", "there", "here",
        "about", "then", "than", "too", "very", "lol",
        "bro", "guys", "yeah", "yes", "no", "ok", "okay",
        "omg", "www", "http", "https"
    }

    messages = []
    topics = Counter()
    buckets = {}

    question_count = 0
    reaction_count = 0
    start_dt = None

    if actual_start_time:
        try:
            start_dt = datetime.fromisoformat(
                actual_start_time.replace("Z", "+00:00")
            )
        except (ValueError, TypeError):
            start_dt = None

    for item in items:
        snippet = item.get("snippet", {})

        message_text = (
            snippet.get("displayMessage")
            or snippet.get("textMessageDetails", {}).get(
                "messageText"
            )
            or ""
        )

        message_text = re.sub(
            r"\s+", " ", str(message_text)
        ).strip()[:500]

        if not message_text:
            continue

        published_at = snippet.get("publishedAt")
        relative_seconds = None

        if published_at and start_dt:
            try:
                published_dt = datetime.fromisoformat(
                    published_at.replace("Z", "+00:00")
                )
                relative_seconds = max(
                    0,
                    int((published_dt - start_dt).total_seconds())
                )
            except (ValueError, TypeError):
                pass

        lowered = message_text.lower()

        is_question = (
            "?" in message_text
            or lowered.startswith(
                ("why ", "how ", "what ", "when ", "where ")
            )
        )

        is_reaction = bool(
            re.search(
                r"😂|🤣|😭|🔥|❤️|😍|😮|😱|👏|💀|🎉|💯",
                message_text
            )
        )

        question_count += int(is_question)
        reaction_count += int(is_reaction)

        for word in re.findall(r"[a-zA-Z]{3,}", lowered):
            if word not in stop_words:
                topics[word] += 1

        if relative_seconds is not None:
            bucket_start = (relative_seconds // 30) * 30

            bucket = buckets.setdefault(
                bucket_start,
                {
                    "start_seconds": bucket_start,
                    "end_seconds": bucket_start + 30,
                    "messages": 0,
                    "questions": 0,
                    "reactions": 0
                }
            )

            bucket["messages"] += 1
            bucket["questions"] += int(is_question)
            bucket["reactions"] += int(is_reaction)

        messages.append({
            "text": message_text,
            "published_at": published_at,
            "is_question": is_question,
            "is_reaction": is_reaction,
            "relative_seconds": relative_seconds
        })

    moments = []

    for bucket in buckets.values():
        score = (
            bucket["messages"]
            + bucket["questions"] * 1.5
            + bucket["reactions"] * 0.75
        )

        moments.append({
            **bucket,
            "score": round(score, 2)
        })

    moments.sort(key=lambda item: item["score"], reverse=True)

    top_topics = [
        {"word": word, "count": count}
        for word, count in topics.most_common(10)
        if count >= 2
    ]

    return {
        "message_count": len(messages),
        "question_count": question_count,
        "reaction_count": reaction_count,
        "top_topics": top_topics,
        "highlight_moments": moments[:8],
        "sample_messages": messages[-30:]
    }


def fetch_youtube_live_chat(video_id, page_token=None):
    video_data = youtube_api_get(
        "videos",
        {
            "part": "snippet,liveStreamingDetails",
            "id": video_id
        }
    )

    video_items = video_data.get("items", [])

    if not video_items:
        raise HTTPException(404, "YouTube could not find this video.")

    video = video_items[0]
    snippet = video.get("snippet", {})
    details = video.get("liveStreamingDetails", {})
    chat_id = details.get("activeLiveChatId")

    if not chat_id:
        return {
            "ok": True,
            "chat_available": False,
            "live_status": snippet.get("liveBroadcastContent", "none"),
            "title": snippet.get("title"),
            "channel": snippet.get("channelTitle"),
            "message": (
                "No active live-chat ID was provided by YouTube. "
                "The stream may have ended or chat may be unavailable."
            ),
            "messages": {
                "message_count": 0,
                "question_count": 0,
                "reaction_count": 0,
                "top_topics": [],
                "highlight_moments": [],
                "sample_messages": []
            }
        }

    chat_params = {
        "liveChatId": chat_id,
        "part": "snippet",
        "maxResults": 200
    }

    if page_token:
        if len(page_token) > 2048:
            raise HTTPException(400, "Invalid chat page token.")
        chat_params["pageToken"] = page_token

    chat_data = youtube_api_get(
        "liveChat/messages",
        chat_params
    )

    analysis = analyse_live_chat_messages(
        chat_data.get("items", []),
        details.get("actualStartTime")
    )

    return {
        "ok": True,
        "chat_available": True,
        "provider": "YouTube Data API v3",
        "video_id": video_id,
        "title": snippet.get("title"),
        "channel": snippet.get("channelTitle"),
        "live_status": snippet.get("liveBroadcastContent", "none"),
        "messages": analysis,
        "polling_interval_ms": chat_data.get("pollingIntervalMillis"),
        "next_page_token": chat_data.get("nextPageToken"),
        "message": (
            "Live chat page analysed. Chat timestamps are not "
            "verified video clip timestamps."
        )
    }


# =========================================================
# DATABASE
# =========================================================

def get_db():
    connection = sqlite3.connect(DATABASE, timeout=30)
    connection.row_factory = sqlite3.Row
    return connection


@contextmanager
def db_session():
    """Commit on success, roll back on error and ALWAYS close the connection."""
    connection = get_db()
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def init_db():
    with db_session() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                clips TEXT NOT NULL DEFAULT '[]',
                error TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        columns = {
            row["name"]
            for row in db.execute("PRAGMA table_info(jobs)").fetchall()
        }

        additions = {
            "stage": "TEXT DEFAULT 'queued'",
            "progress": "INTEGER DEFAULT 0",
            "timings": "TEXT DEFAULT '{}'",
            "source_mode": "TEXT DEFAULT 'upload'",
            "youtube_url": "TEXT",
            "video_name": "TEXT",
            "client_key": "TEXT"
        }

        for name, definition in additions.items():
            if name not in columns:
                db.execute(
                    f"ALTER TABLE jobs ADD COLUMN {name} {definition}"
                )


def create_job(job_id, source_mode, youtube_url, video_name, client_key=None):
    with db_session() as db:
        db.execute(
            """
            INSERT INTO jobs (
                job_id, status, stage, progress,
                source_mode, youtube_url, video_name, client_key
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                "queued",
                "Waiting",
                0,
                source_mode,
                youtube_url,
                video_name,
                client_key
            )
        )


def public_error(error):
    """Text that is safe to show users: never raw commands, file paths or library internals."""
    text = str(error)
    if re.search(r"snapshot folder|huggingface|hf_hub|LocalEntryNotFound|Max retries|ConnectionError", text, re.I):
        return "The speech AI model could not be loaded. Please try again in a minute."
    if re.search(r"Command '\[|CalledProcessError|Traceback|/storage/|/home/|/app/|/tmp/|/root/", text):
        return "VYRO could not process this video. The file may be damaged or in an unsupported format."
    return text[:500]


def update_job(
    job_id,
    status=None,
    clips=None,
    error=None,
    stage=None,
    progress=None,
    timings=None
):
    updates = {
        "status": status,
        "clips": json.dumps(clips) if clips is not None else None,
        "error": public_error(error) if error is not None else None,
        "stage": stage,
        "progress": progress,
        "timings": json.dumps(timings) if timings is not None else None
    }

    fields = []
    values = []

    for field, value in updates.items():
        if value is not None:
            fields.append(f"{field} = ?")
            values.append(value)

    if not fields:
        return

    values.append(job_id)

    with db_session() as db:
        db.execute(
            f"UPDATE jobs SET {', '.join(fields)} WHERE job_id = ?",
            values
        )


def get_job(job_id):
    with db_session() as db:
        return db.execute(
            "SELECT * FROM jobs WHERE job_id = ?",
            (job_id,)
        ).fetchone()


init_db()


@app.on_event("startup")
def recover_interrupted_jobs():
    with db_session() as db:
        db.execute("""
            UPDATE jobs
            SET status = 'failed',
                stage = 'Interrupted',
                error = 'Processing was interrupted by a server restart. Please upload again.'
            WHERE status IN ('queued', 'analysing')
        """)


# =========================================================
# WHISPER
# =========================================================

def get_whisper():
    global whisper_model

    if whisper_model is None:
        logger.info("Loading VYRO Whisper model")

        whisper_model = WhisperModel(
            "tiny",
            device="cpu",
            compute_type="int8",
            cpu_threads=1,
            num_workers=1
        )

        logger.info("Whisper model ready")

    return whisper_model


# =========================================================
# VIDEO UTILITIES
# =========================================================

def get_video_duration(video_path):
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path)
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60
    )

    duration = float(result.stdout.strip())

    if duration <= 0:
        raise Exception("Invalid video duration.")

    return duration


def detect_scenes(video_path):
    video = open_video(str(video_path))
    manager = SceneManager()
    manager.add_detector(ContentDetector(threshold=27.0))
    manager.detect_scenes(video)
    return manager.get_scene_list()


# =========================================================
# HIGHLIGHT SCORING
# =========================================================

STRONG_PHRASES = [
    "no way", "oh my god", "i can't believe",
    "unbelievable", "let's go", "that's insane",
    "what just happened", "wait for it", "finally",
    "the best part", "the worst part", "you won't believe",
    "this is crazy", "that was amazing", "incredible",
    "what a moment"
]

STORY_PHRASES = [
    "but then", "because of that", "what happened next",
    "in the end", "as a result", "the truth is",
    "i realized", "i learned", "my biggest mistake",
    "the solution", "the problem was", "the reason is",
    "here is what happened", "the moment when"
]

EDUCATIONAL_PHRASES = [
    "here is how", "how to", "step by step",
    "one important thing", "a simple trick", "the secret",
    "you should know", "the difference is",
    "the important thing", "for example",
    "the main reason", "remember this"
]

EMOTION_WORDS = [
    "amazing", "awesome", "terrible", "shocking",
    "surprising", "exciting", "funny", "hilarious",
    "incredible", "beautiful", "fantastic", "ridiculous",
    "unbelievable", "serious", "dangerous"
]

FILLER_WORDS = ["um", "uh", "erm", "basically", "literally"]


def count_phrases(text, phrases):
    """Count case-insensitive whole-word and whole-phrase matches."""
    total = 0
    for phrase in phrases:
        pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"
        total += len(re.findall(pattern, text, flags=re.IGNORECASE))
    return total


def score_highlight(transcript, relevant, window_duration):
    text = transcript.lower().strip()
    words = re.findall(r"\b[\w']+\b", text)

    if not words:
        return 0

    score = 1.0

    score += min(count_phrases(text, STRONG_PHRASES), 3) * 2.5
    score += min(count_phrases(text, STORY_PHRASES), 4) * 2.0
    score += min(count_phrases(text, EDUCATIONAL_PHRASES), 4) * 1.8
    score += min(count_phrases(text, EMOTION_WORDS), 4) * 1.2

    score += min(transcript.count("?"), 3) * 0.7
    score += min(transcript.count("!"), 3) * 0.7

    spoken_seconds = sum(
        max(0, item["end"] - item["start"])
        for item in relevant
    )

    speech_ratio = min(
        1.0,
        spoken_seconds / max(window_duration, 1)
    )

    score += speech_ratio * 2

    word_count = len(words)

    if 25 <= word_count <= 110:
        score += 2
    elif 15 <= word_count < 25:
        score += 1
    elif word_count < 8:
        score -= 2

    unique_ratio = len(set(words)) / max(word_count, 1)

    if unique_ratio > 0.55:
        score += 1
    elif unique_ratio < 0.25:
        score -= 1.5

    filler_count = sum(
        len(re.findall(r"\b" + re.escape(filler) + r"\b", text))
        for filler in FILLER_WORDS
    )

    if filler_count / max(word_count, 1) > 0.15:
        score -= 1.5

    if window_duration < 8:
        score -= 2

    return round(max(0, score), 2)


def build_candidates(speech, duration):
    candidates = []

    if not speech or duration <= 0:
        return candidates

    target_length = min(35, max(12, duration * 0.32))
    target_length = min(target_length, duration)
    step = max(5, target_length * 0.5)

    starts = []
    current = 0.0

    while current + target_length <= duration:
        starts.append(current)
        current += step

    final_start = max(0, duration - target_length)

    if not starts or abs(starts[-1] - final_start) > 1:
        starts.append(final_start)

    for window_start in starts:
        window_end = min(duration, window_start + target_length)

        relevant = [
            item for item in speech
            if item["end"] > window_start
            and item["start"] < window_end
        ]

        if not relevant:
            continue

        transcript = " ".join(
            item["text"] for item in relevant
        ).strip()

        score = score_highlight(
            transcript,
            relevant,
            window_end - window_start
        )

        if score <= 0:
            continue

        first_speech = relevant[0]["start"]
        last_speech = relevant[-1]["end"]

        clip_start = max(window_start, first_speech - 1.5)
        clip_end = min(window_end, last_speech + 1.5)

        if clip_end - clip_start < 10:
            clip_start = window_start
            clip_end = window_end

        if clip_end > clip_start:
            candidates.append({
                "start": round(clip_start, 3),
                "end": round(clip_end, 3),
                "score": score,
                "transcript": transcript
            })

    return candidates


def build_fallback_candidates(duration):
    """Create up to MAX_CLIPS evenly distributed fallback clips."""
    if duration <= 0:
        return []

    count = min(MAX_CLIPS, max(1, int((duration + 29) // 30)))
    clip_length = min(35.0, duration / count)

    if count == 1:
        starts = [max(0.0, (duration - clip_length) / 2)]
    else:
        spacing = (duration - clip_length) / (count - 1)
        starts = [index * spacing for index in range(count)]

    return [
        {
            "start": round(start, 3),
            "end": round(min(duration, start + clip_length), 3),
            "score": 1,
            "transcript": ""
        }
        for start in starts
    ]


def select_best_candidates(candidates):
    ranked = sorted(
        candidates,
        key=lambda item: item["score"],
        reverse=True
    )

    selected = []

    for candidate in ranked:
        overlaps = False

        for existing in selected:
            overlap_start = max(
                candidate["start"],
                existing["start"]
            )
            overlap_end = min(
                candidate["end"],
                existing["end"]
            )

            overlap = max(0, overlap_end - overlap_start)

            shorter = min(
                candidate["end"] - candidate["start"],
                existing["end"] - existing["start"]
            )

            overlap_ratio = overlap / shorter if shorter > 0 else 0

            if overlap_ratio > 0.35:
                overlaps = True
                break

        if not overlaps:
            selected.append(candidate)

        if len(selected) >= MAX_CLIPS:
            break

    return sorted(selected, key=lambda item: item["start"])


# =========================================================
# VIDEO PROCESSING
# =========================================================

# =========================================================
# VIDEO VALIDATION AND JOB WRAPPER (added in 4.0.2)
# =========================================================
def validate_video_file(video_path):
    """Check that the file REALLY is a supported video (not just named like one)."""
    not_video = "This file is not a valid video. Please choose a real MP4, MOV, M4V, MKV, WEBM or AVI file."

    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries",
                "stream=codec_type:stream_disposition=attached_pic:format=format_name",
                "-of", "json", str(video_path)
            ],
            capture_output=True, text=True, timeout=60
        )
    except FileNotFoundError:
        raise ValueError("The server cannot check videos right now (ffprobe is missing).")
    except subprocess.TimeoutExpired:
        raise ValueError("The video could not be checked in time. Please try a smaller file.")

    if result.returncode != 0:
        raise ValueError(not_video)

    try:
        info = json.loads(result.stdout or "{}")
    except ValueError:
        raise ValueError(not_video)

    streams = [
        stream for stream in (info.get("streams") or [])
        if stream.get("codec_type") == "video"
        and not (stream.get("disposition") or {}).get("attached_pic")
    ]

    if not streams:
        raise ValueError("This file has no video track. Please use a video, not audio only.")

    containers = {
        name.strip()
        for name in str((info.get("format") or {}).get("format_name", "")).split(",")
    }

    if not containers & ALLOWED_CONTAINERS:
        raise ValueError(
            "This video format is not supported. Please use MP4, MOV, M4V, MKV, WEBM or AVI."
        )


def process_job_file(job_id, video_path):
    """Run the analysis, then always delete the source video (clips are already exported)."""
    try:
        analyse_video(job_id, video_path)
    finally:
        Path(video_path).unlink(missing_ok=True)


# =========================================================
# URL IMPORT (authorised footage only) - added in 4.0.2
# =========================================================
URL_CONNECT_TIMEOUT = 15
URL_READ_TIMEOUT = 30
URL_MAX_REDIRECTS = 5
URL_MAX_TOTAL_SECONDS = 900
URL_ALLOWED_PORTS = {80, 443}
URL_USER_AGENT = "VYROClips-Importer/1.0 (authorised footage only)"

PLATFORM_HOSTS = {
    "tiktok.com": "TikTok", "instagram.com": "Instagram", "facebook.com": "Facebook",
    "fb.watch": "Facebook", "twitch.tv": "Twitch", "vimeo.com": "Vimeo",
    "x.com": "X", "twitter.com": "X", "netflix.com": "Netflix",
    "primevideo.com": "Prime Video", "disneyplus.com": "Disney+", "hulu.com": "Hulu",
    "kick.com": "Kick", "dailymotion.com": "Dailymotion", "bilibili.com": "Bilibili",
    "reddit.com": "Reddit", "snapchat.com": "Snapchat",
}
DRIVE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{10,}$")
CONTENT_TYPE_EXTENSIONS = {
    "video/mp4": ".mp4", "video/quicktime": ".mov", "video/x-m4v": ".m4v",
    "video/x-matroska": ".mkv", "video/webm": ".webm", "video/x-msvideo": ".avi",
}
IMPORT_ALTERNATIVES = [
    "Upload the video file you own or have a licence for (section 03).",
    "Paste a direct link to the video file (a link that ends in .mp4, .mov, .mkv, .webm, .avi or .m4v).",
    "Share the file from Google Drive or Dropbox with 'Anyone with the link' and paste that link.",
]


class UrlImportError(Exception):
    """Message is always safe to show to the user."""


def parse_source_url(raw):
    raw = (raw or "").strip()

    if not raw:
        raise UrlImportError("Please paste a video link.")

    if len(raw) > 2048 or re.search(r"\s", raw):
        raise UrlImportError("This does not look like a valid link.")

    parts = urlsplit(raw)

    if parts.scheme.lower() not in {"http", "https"}:
        raise UrlImportError("Only http and https links are supported.")

    if not parts.hostname:
        raise UrlImportError("This does not look like a valid link.")

    if parts.username or parts.password:
        raise UrlImportError("Links that contain a username or password are not supported.")

    try:
        parts.port
    except ValueError:
        raise UrlImportError("This link has an invalid port number.")

    return parts


def classify_source_url(raw):
    """Decide what kind of link this is and which address may be fetched."""
    parts = parse_source_url(raw)
    host = parts.hostname.lower().rstrip(".")

    if host in YOUTUBE_HOSTS:
        return {
            "kind": "youtube", "host": host, "fetch_url": None,
            "message": (
                "YouTube does not allow downloading its videos through VYRO. "
                "Use the YouTube inspector above for details, then upload the footage "
                "you own (for your own videos, download the original from YouTube Studio)."
            )
        }

    if host in {"drive.google.com", "docs.google.com"}:
        match = re.search(r"/file/(?:u/\d+/)?d/([^/?#]+)", parts.path)
        file_id = match.group(1) if match else (parse_qs(parts.query).get("id") or [""])[0]

        if "/folders/" in parts.path or not DRIVE_ID_PATTERN.match(file_id or ""):
            return {
                "kind": "unsupported", "host": host, "fetch_url": None,
                "message": (
                    "This Google link is not a single shared video file. Share one video file "
                    "with 'Anyone with the link' and paste that file's link."
                )
            }

        return {
            "kind": "google_drive", "host": host,
            "fetch_url": "https://drive.google.com/uc?export=download&id=" + file_id,
            "message": "Google Drive file link (must be shared with 'Anyone with the link')."
        }

    if host in {"www.dropbox.com", "dropbox.com"}:
        query = [(key, value) for key, value in parse_qs(parts.query).items() if key not in {"dl", "raw"}]
        flat = [(key, values[0]) for key, values in query] + [("dl", "1")]
        return {
            "kind": "dropbox", "host": host,
            "fetch_url": urlunsplit((parts.scheme, "www.dropbox.com", parts.path, urlencode(flat), "")),
            "message": "Dropbox shared file link."
        }

    for platform_host, name in PLATFORM_HOSTS.items():
        if host == platform_host or host.endswith("." + platform_host):
            return {
                "kind": "platform", "host": host, "fetch_url": None, "platform": name,
                "message": (
                    f"{name} only allows downloads through its own tools or by the video's owner, "
                    "so VYRO cannot fetch it from a link."
                )
            }

    return {
        "kind": "direct", "host": host, "fetch_url": raw.strip(),
        "message": "Direct media link."
    }


def _test_allow_hostport():
    # Tests only: lets the automated tests reach ONE local test server. Never set on Render.
    return os.getenv("VYRO_TEST_ALLOW_HOSTPORT", "").strip()


def resolve_public_ips(host, port):
    """Resolve the host and refuse private, internal and special addresses (SSRF protection)."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError):
        raise UrlImportError("The address of this link could not be found.")

    addresses = []
    for info in infos:
        address = ipaddress.ip_address(info[4][0].split("%")[0])
        if address.version == 6 and address.ipv4_mapped:
            address = address.ipv4_mapped
        addresses.append(address)

    if not addresses:
        raise UrlImportError("The address of this link could not be found.")

    if f"{host}:{port}" == _test_allow_hostport():
        return [str(addresses[0])]

    for address in addresses:
        if not address.is_global or address.is_multicast:
            raise UrlImportError(
                "This link points to a private or internal address, which VYRO does not open."
            )

    return [str(address) for address in addresses]


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """Connects to an address that was already checked, so DNS cannot change it afterwards."""
    def __init__(self, host, port, ip, timeout):
        super().__init__(host, port, timeout=timeout)
        self._pinned_ip = ip

    def connect(self):
        self.sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host, port, ip, timeout):
        super().__init__(host, port, timeout=timeout, context=ssl.create_default_context())
        self._pinned_ip = ip

    def connect(self):
        sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


def open_remote(url, method="GET"):
    """Open a link and follow redirects by hand; every hop is checked again."""
    current = url

    for _ in range(URL_MAX_REDIRECTS + 1):
        parts = parse_source_url(current)
        host = parts.hostname.lower().rstrip(".")
        secure = parts.scheme.lower() == "https"
        port = parts.port or (443 if secure else 80)

        if port not in URL_ALLOWED_PORTS and f"{host}:{port}" != _test_allow_hostport():
            raise UrlImportError("Only standard web links (ports 80 and 443) are supported.")

        ips = resolve_public_ips(host, port)
        connection_class = _PinnedHTTPSConnection if secure else _PinnedHTTPConnection
        connection = connection_class(host, port, ips[0], URL_CONNECT_TIMEOUT)

        path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~")
        if parts.query:
            path += "?" + quote(parts.query, safe="/%:@!$&'()*+,;=-._~?")

        try:
            connection.request(
                method, path,
                headers={"User-Agent": URL_USER_AGENT, "Accept": "*/*", "Accept-Encoding": "identity"}
            )
            connection.sock.settimeout(URL_READ_TIMEOUT)
            response = connection.getresponse()
        except (OSError, http.client.HTTPException, UnicodeError):
            connection.close()
            raise UrlImportError("The server for this link could not be reached.")

        if response.status in {301, 302, 303, 307, 308}:
            location = response.getheader("Location")
            connection.close()

            if not location:
                raise UrlImportError("The link redirected without a destination.")

            current = urljoin(current, location)
            continue

        return response, connection, current

    raise UrlImportError("The link redirects too many times.")


def safe_filename(name, fallback="video-from-link"):
    name = unquote(name or "").strip().replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name)[:120].strip(" .")
    return name or fallback


def describe_response(response, final_url):
    """Turn a server answer into facts, or raise a clear error."""
    if response.status in {401, 403}:
        raise UrlImportError("This link needs a login or does not allow downloads.")
    if response.status == 404:
        raise UrlImportError("Nothing was found at this link (404).")
    if response.status != 200:
        raise UrlImportError(f"The server answered with an error ({response.status}).")

    content_type = (response.getheader("Content-Type") or "").split(";")[0].strip().lower()

    if content_type in {"text/html", "application/xhtml+xml", "text/plain", "application/json"}:
        raise UrlImportError(
            "This link opens a web page, not a video file. For Google Drive or Dropbox, "
            "share the file with 'Anyone with the link'. Otherwise paste a direct link to the video file."
        )

    try:
        size = int(response.getheader("Content-Length") or 0)
    except ValueError:
        size = 0

    if size > MAX_UPLOAD_SIZE:
        raise UrlImportError("This video is larger than the 250 MB limit.")

    disposition = response.getheader("Content-Disposition") or ""
    match = re.search(r"filename\*?=(?:UTF-8'')?\"?([^\";]+)", disposition, re.I)
    name = safe_filename(match.group(1) if match else Path(urlsplit(final_url).path).name)
    extension = Path(name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        extension = CONTENT_TYPE_EXTENSIONS.get(content_type, ".mp4")

    return {"filename": name, "size": size, "content_type": content_type, "extension": extension}


def inspect_remote(fetch_url):
    response, connection, final_url = open_remote(fetch_url, "HEAD")

    try:
        if response.status in {400, 403, 404, 405, 501}:
            connection.close()
            response, connection, final_url = open_remote(fetch_url, "GET")

        return describe_response(response, final_url)
    finally:
        connection.close()


def download_remote_video(job_id, fetch_url, destination):
    response, connection, final_url = open_remote(fetch_url, "GET")
    started = time.monotonic()
    total = 0
    last_percent = -1

    try:
        info = describe_response(response, final_url)

        with Path(destination).open("wb") as output:
            while True:
                chunk = response.read(1024 * 1024)

                if not chunk:
                    break

                total += len(chunk)

                if total > MAX_UPLOAD_SIZE:
                    raise UrlImportError("This video is larger than the 250 MB limit.")

                if time.monotonic() - started > URL_MAX_TOTAL_SECONDS:
                    raise UrlImportError("The download took too long. Please try a smaller file.")

                output.write(chunk)

                if info["size"]:
                    percent = int(total * 100 / info["size"])
                    if percent != last_percent and percent % 5 == 0:
                        last_percent = percent
                        update_job(
                            job_id,
                            stage=f"Downloading video ({percent}%)",
                            progress=1 + int(percent * 0.03)
                        )

        if total == 0:
            raise UrlImportError("The link returned an empty file.")

        if info["size"] and total != info["size"]:
            raise UrlImportError("The download was incomplete. Please try again.")

        return info

    except (OSError, http.client.HTTPException):
        raise UrlImportError("The download was interrupted. Please try again.")
    finally:
        connection.close()


def process_url_job(job_id, fetch_url):
    partial = UPLOADS / f"{job_id}.part"
    final_path = None

    try:
        update_job(job_id, status="analysing", stage="Downloading video", progress=1)
        info = download_remote_video(job_id, fetch_url, partial)

        update_job(job_id, stage="Checking video", progress=4)
        validate_video_file(partial)

        final_path = UPLOADS / f"{job_id}{info['extension']}"
        partial.replace(final_path)

    except (UrlImportError, ValueError) as error:
        partial.unlink(missing_ok=True)
        update_job(job_id, status="failed", stage="Failed", error=str(error))
        return

    except Exception:
        logger.exception("URL import failed for job %s", job_id)
        partial.unlink(missing_ok=True)
        update_job(
            job_id, status="failed", stage="Failed",
            error="The video could not be imported from this link."
        )
        return

    process_job_file(job_id, final_path)


# ---------------------------------------------------------
# ABUSE PROTECTION: client identification, rate limits, queue cap
# ---------------------------------------------------------
def _env_int(name, default):
    try:
        return max(1, int(os.getenv(name, str(default))))
    except ValueError:
        return default


def _env_hops():
    try:
        return min(5, max(0, int(os.getenv("VYRO_TRUSTED_PROXY_HOPS", "1"))))
    except ValueError:
        return 1


# Number of reverse proxies between the internet and this app that ADD an address to
# X-Forwarded-For (Render's proxy: 1). 0 = never read the header.
TRUSTED_PROXY_HOPS = _env_hops()
URL_INSPECT_LIMIT = _env_int("VYRO_URL_INSPECT_PER_MINUTE", 15)           # per client, 60 seconds
URL_IMPORT_LIMIT = _env_int("VYRO_URL_IMPORT_PER_10_MINUTES", 5)          # per client, 10 minutes
URL_IMPORT_GLOBAL_LIMIT = _env_int("VYRO_URL_IMPORT_PER_HOUR_ALL", 30)    # whole server, 1 hour
MAX_PENDING_JOBS = _env_int("VYRO_MAX_PENDING_JOBS", 5)                   # waiting + running, everyone
MAX_PENDING_PER_CLIENT = _env_int("VYRO_MAX_PENDING_PER_CLIENT", 2)       # waiting + running, one client
RATE_KEY_LIMIT = 10000
CLIENT_SALT = secrets.token_hex(8)
QUEUE_LOCK = threading.Lock()


class SlidingWindowLimiter:
    """Counts hits per key inside a time window. In memory, thread safe, bounded size."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._hits = {}
        self._windows = {}
        self._lock = threading.Lock()

    def _prune(self, key, window, now):
        hits = self._hits.get(key)

        if hits is None:
            if len(self._hits) >= RATE_KEY_LIMIT:
                self._purge(now)
            hits = self._hits[key] = deque()

        self._windows[key] = window

        while hits and now - hits[0] >= window:
            hits.popleft()

        return hits

    def _purge(self, now):
        for key in [k for k, h in self._hits.items()
                    if not h or now - h[-1] >= self._windows.get(k, 0)]:
            self._hits.pop(key, None)
            self._windows.pop(key, None)

        if len(self._hits) >= RATE_KEY_LIMIT:  # still full: drop the least recently used half
            oldest = sorted(self._hits, key=lambda k: self._hits[k][-1])[: RATE_KEY_LIMIT // 2]
            for key in oldest:
                self._hits.pop(key, None)
                self._windows.pop(key, None)

    def check_all(self, rules):
        """rules = [(key, limit, window_seconds)]. Records a hit only if EVERY rule allows it.
        Returns 0 when allowed, otherwise how many seconds to wait."""
        now = self._clock()

        with self._lock:
            waits = []

            for key, limit, window in rules:
                hits = self._prune(key, window, now)
                if len(hits) >= limit:
                    waits.append(int(window - (now - hits[0])) + 1)

            if waits:
                return max(1, max(waits))

            for key, _limit, _window in rules:
                self._hits[key].append(now)

            return 0


RATE_LIMITER = SlidingWindowLimiter()


def reset_rate_limits():
    global RATE_LIMITER
    RATE_LIMITER = SlidingWindowLimiter()


def get_client_ip(http_request):
    """Best safe guess of the visitor's address.

    The address of the direct connection is the only thing a visitor cannot fake. The
    X-Forwarded-For header is believed ONLY when that direct connection comes from a private
    network address (Render's own proxy), and then only the entry that our trusted proxy added:
    counted from the RIGHT. Anything a visitor types on the left of the list is ignored.
    """
    peer = http_request.client.host if http_request.client else ""

    try:
        peer_ip = ipaddress.ip_address(peer)
    except ValueError:
        return "unknown"

    chosen, source = str(peer_ip), "peer"

    if TRUSTED_PROXY_HOPS and not peer_ip.is_global:
        entries = []
        for header in http_request.headers.getlist("x-forwarded-for"):
            entries += [item.strip() for item in header.split(",") if item.strip()]

        if len(entries) >= TRUSTED_PROXY_HOPS:
            try:
                chosen = str(ipaddress.ip_address(entries[-TRUSTED_PROXY_HOPS]))
                source = "forwarded"
            except ValueError:
                pass

    if os.getenv("VYRO_CLIENT_IP_DEBUG") == "1":  # owner diagnostics: counts only, never addresses
        logger.info(
            "client-ip debug: peer_is_private=%s forwarded_entries=%d hops=%d source=%s",
            not peer_ip.is_global,
            len(http_request.headers.getlist("x-forwarded-for")),
            TRUSTED_PROXY_HOPS, source
        )

    return chosen


def client_key(http_request):
    """Anonymous key for one client (hashed, and IPv6 grouped by /64 so one home counts once)."""
    ip = get_client_ip(http_request)

    if ":" in ip:
        try:
            ip = str(ipaddress.ip_network(ip + "/64", strict=False).network_address)
        except ValueError:
            pass

    return hashlib.sha256((CLIENT_SALT + ip).encode()).hexdigest()[:16]


def human_wait(seconds):
    return f"{seconds} seconds" if seconds < 120 else f"{(seconds + 59) // 60} minutes"


def limit_error(status, message, wait):
    return HTTPException(status, message, headers={"Retry-After": str(wait)})


def pending_job_counts(client):
    base = (
        "SELECT COUNT(*) FROM jobs WHERE status IN ('queued', 'analysing') "
        "AND created_at > datetime('now', '-2 hours')"
    )

    with db_session() as db:
        total = db.execute(base).fetchone()[0]
        mine = db.execute(base + " AND client_key = ?", (client,)).fetchone()[0]

    return total, mine


def check_queue_space(client):
    total, mine = pending_job_counts(client)

    if mine >= MAX_PENDING_PER_CLIENT:
        raise limit_error(
            429,
            "You already have videos being processed. Please wait until they finish, then try again.",
            30
        )

    if total >= MAX_PENDING_JOBS:
        raise limit_error(
            503,
            "VYRO is busy processing other videos right now. Please try again in a few minutes.",
            60
        )


def enforce_inspect_limit(http_request):
    wait = RATE_LIMITER.check_all(
        [(("inspect", client_key(http_request)), URL_INSPECT_LIMIT, 60)]
    )

    if wait:
        raise limit_error(
            429,
            f"You are checking links too quickly. Please wait {human_wait(wait)} and try again.",
            wait
        )


def enforce_import_limits(http_request):
    client = client_key(http_request)
    wait = RATE_LIMITER.check_all([
        (("import", client), URL_IMPORT_LIMIT, 600),
        (("import-all", "*"), URL_IMPORT_GLOBAL_LIMIT, 3600),
    ])

    if wait:
        raise limit_error(
            429,
            f"Too many link imports right now. Please wait {human_wait(wait)} and try again.",
            wait
        )

    return client


def inspect_source_url(raw, http_request):
    enforce_inspect_limit(http_request)

    try:
        info = classify_source_url(raw)
    except UrlImportError as error:
        raise HTTPException(400, str(error))

    if info["kind"] not in {"direct", "google_drive", "dropbox"}:
        return {
            "ok": True, "kind": info["kind"], "can_import": False,
            "message": info["message"], "alternatives": IMPORT_ALTERNATIVES
        }

    try:
        remote = inspect_remote(info["fetch_url"])
    except UrlImportError as error:
        raise HTTPException(400, str(error))

    return {
        "ok": True, "kind": info["kind"], "can_import": True,
        "filename": remote["filename"], "size_bytes": remote["size"] or None,
        "content_type": remote["content_type"] or None,
        "message": "Video file found. VYRO can import it and create clips."
    }


def start_url_import(raw, http_request):
    client = enforce_import_limits(http_request)
    check_queue_space(client)  # cheap early check, before any network call

    try:
        info = classify_source_url(raw)
    except UrlImportError as error:
        raise HTTPException(400, str(error))

    if info["kind"] not in {"direct", "google_drive", "dropbox"}:
        raise HTTPException(400, info["message"])

    try:
        remote = inspect_remote(info["fetch_url"])
    except UrlImportError as error:
        raise HTTPException(400, str(error))

    job_id = str(uuid.uuid4())

    with QUEUE_LOCK:  # the final count and the insert happen together, so the cap cannot be beaten
        check_queue_space(client)
        create_job(job_id, "url", None, remote["filename"][:255], client)

    executor.submit(process_url_job, job_id, info["fetch_url"])

    return {
        "job_id": job_id,
        "status": "queued",
        "source_mode": "url",
        "youtube_url": None,
        "video_name": remote["filename"][:255],
        "message": "Link accepted. VYRO is downloading the video."
    }



def analyse_video(job_id, video_path):
    started = time.perf_counter()

    timings = {
        "model_load_seconds": 0,
        "transcription_seconds": 0,
        "selection_seconds": 0,
        "export_seconds": 0
    }

    try:
        update_job(
            job_id,
            status="analysing",
            stage="Checking video",
            progress=5,
            timings=timings
        )

        duration = get_video_duration(video_path)

        model_start = time.perf_counter()
        model = get_whisper()

        timings["model_load_seconds"] = round(
            time.perf_counter() - model_start,
            2
        )

        update_job(
            job_id,
            stage="Understanding speech",
            progress=15,
            timings=timings
        )

        transcription_start = time.perf_counter()

        segments, info = model.transcribe(
            str(video_path),
            beam_size=1,
            best_of=1,
            temperature=0,
            condition_on_previous_text=False,
            vad_filter=True
        )

        speech = []

        for segment in segments:
            text = segment.text.strip()

            if text:
                speech.append({
                    "start": float(segment.start),
                    "end": float(segment.end),
                    "text": text
                })

        timings["transcription_seconds"] = round(
            time.perf_counter() - transcription_start,
            2
        )

        update_job(
            job_id,
            stage="Finding interesting moments",
            progress=55,
            timings=timings
        )

        selection_start = time.perf_counter()
        candidates = build_candidates(speech, duration)

        if not candidates and duration >= 120:
            try:
                update_job(
                    job_id,
                    stage="Checking scene changes",
                    progress=58
                )

                scenes = detect_scenes(video_path)

                for scene_start, scene_end in scenes:
                    start = max(0, scene_start.get_seconds())
                    end = min(duration, scene_end.get_seconds())

                    if end - start >= 10:
                        candidates.append({
                            "start": start,
                            "end": end,
                            "score": 1,
                            "transcript": ""
                        })

            except Exception:
                logger.exception("Scene detection failed for %s", job_id)

        if not candidates:
            candidates = build_fallback_candidates(duration)

        selected = select_best_candidates(candidates)

        timings["selection_seconds"] = round(
            time.perf_counter() - selection_start,
            2
        )

        if not selected:
            raise Exception("No clips could be selected.")

        update_job(
            job_id,
            stage="Creating video clips",
            progress=65,
            timings=timings
        )

        export_start = time.perf_counter()
        results = []

        for index, clip in enumerate(selected, start=1):
            output = OUTPUTS / f"{job_id}_clip_{index}.mp4"
            clip_duration = clip["end"] - clip["start"]

            if clip_duration <= 0:
                continue

            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel", "error",
                    "-y",
                    "-ss", str(clip["start"]),
                    "-i", str(video_path),
                    "-t", str(clip_duration),
                    "-threads", "1",
                    "-c:v", "libx264",
                    "-preset", "ultrafast",
                    "-crf", "23",
                    "-pix_fmt", "yuv420p",
                    "-c:a", "aac",
                    "-movflags", "+faststart",
                    str(output)
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=600
            )

            if not output.is_file() or output.stat().st_size == 0:
                raise Exception(f"Clip {index} was not exported correctly.")

            results.append({
                "clip": index,
                "start": round(clip["start"], 2),
                "end": round(clip["end"], 2),
                "score": clip["score"],
                "transcript": clip["transcript"],
                "download": f"/clips/{output.name}"
            })

            progress = 65 + int(index / len(selected) * 30)

            update_job(
                job_id,
                stage=f"Exporting clip {index} of {len(selected)}",
                progress=min(progress, 95)
            )

        timings["export_seconds"] = round(
            time.perf_counter() - export_start,
            2
        )

        if not results:
            raise Exception("No clips could be generated.")

        timings["total_seconds"] = round(
            time.perf_counter() - started,
            2
        )

        update_job(
            job_id,
            status="completed",
            stage="Completed",
            progress=100,
            clips=results,
            timings=timings
        )

        logger.info("Job %s completed: %s", job_id, timings)

    except Exception as error:
        logger.exception("Processing failed for job %s", job_id)

        update_job(
            job_id,
            status="failed",
            stage="Failed",
            error=str(error)
        )


# =========================================================
# API ROUTES
# =========================================================

@app.get("/")
def home():
    return {
        "message": "VYRO CLIPS API is running",
        "version": VERSION,
        "engine": (
            "VYRO AI Highlight Intelligence + YouTube Inspector "
            "+ LivePulse + Live Chat Intelligence"
        ),
        "features": {
            "video_upload": True,
            "direct_upload_clipping": True,
            "youtube_link_with_authorised_footage": True,
            "ai_highlight_detection": True,
            "clip_export": True,
            "youtube_inspector": True,
            "youtube_live_status": True,
            "youtube_chat_reading": True,
            "youtube_footage_download": False,
            "url_import": True,
            "url_import_sources": ["direct_media_link", "google_drive_shared_file", "dropbox_shared_file"],
            "chat_timestamp_video_sync": False
        }
    }


@app.get("/health")
def health():
    storage_ready = (
        UPLOADS.is_dir() and OUTPUTS.is_dir()
        and os.access(UPLOADS, os.W_OK) and os.access(OUTPUTS, os.W_OK)
    )
    return {
        "ok": True,
        "service": "VYRO CLIPS API",
        "version": VERSION,
        "storage_ready": bool(storage_ready),
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
        "ffprobe_available": shutil.which("ffprobe") is not None,
        "youtube_api_configured": bool(YOUTUBE_API_KEY),
        "url_import": True
    }


@app.post("/youtube/inspect")
def inspect_youtube_video(request: YouTubeRequest):
    video_id = extract_youtube_video_id(request.url)
    return fetch_youtube_metadata(video_id)


@app.post("/youtube/live-status")
def youtube_live_status(request: YouTubeRequest):
    video_id = extract_youtube_video_id(request.url)
    return fetch_youtube_live_status(video_id)


@app.post("/youtube/live-chat")
def youtube_live_chat(request: YouTubeLiveChatRequest):
    video_id = extract_youtube_video_id(request.url)

    return fetch_youtube_live_chat(
        video_id,
        request.page_token
    )


@app.post("/upload")
async def upload_video(
    http_request: ClientRequest,
    video: UploadFile = File(...),
    source_mode: str = Form("upload"),
    youtube_url: str = Form("")
):
    client = client_key(http_request)
    check_queue_space(client)

    filename = video.filename or ""
    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            400,
            "Unsupported video format. Use MP4, MOV, M4V, MKV, WEBM or AVI."
        )

    if source_mode not in {"upload", "youtube"}:
        raise HTTPException(400, "Invalid video source mode.")

    youtube_url = youtube_url.strip()

    if source_mode == "youtube":
        if not youtube_url:
            raise HTTPException(
                400,
                "Please provide the YouTube link for this footage."
            )
        extract_youtube_video_id(youtube_url)

    elif youtube_url:
        extract_youtube_video_id(youtube_url)

    job_id = str(uuid.uuid4())
    video_path = UPLOADS / f"{job_id}{extension}"
    total_size = 0

    try:
        with video_path.open("wb") as buffer:
            while True:
                chunk = await video.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        413,
                        "Video exceeds the 250 MB upload limit."
                    )

                buffer.write(chunk)

        if total_size == 0:
            raise HTTPException(400, "Uploaded video is empty.")

        try:
            await run_in_threadpool(validate_video_file, video_path)
        except ValueError as error:
            raise HTTPException(400, str(error))

        # Recheck under the shared queue lock so concurrent uploads/imports
        # cannot exceed the global or per-client pending-job limits.
        with QUEUE_LOCK:
            check_queue_space(client)
            create_job(
                job_id,
                source_mode,
                youtube_url or None,
                filename[:255],
                client
            )

        executor.submit(
            process_job_file,
            job_id,
            video_path
        )

        return {
            "job_id": job_id,
            "status": "queued",
            "source_mode": source_mode,
            "youtube_url": youtube_url or None,
            "video_name": filename[:255],
            "message": "Video uploaded. VYRO analysis started."
        }

    except HTTPException:
        video_path.unlink(missing_ok=True)
        raise

    except Exception:
        video_path.unlink(missing_ok=True)
        logger.exception("Upload failed")  # full details stay in the server log only
        raise HTTPException(500, "Upload failed. Please try again in a moment.")

    finally:
        await video.close()


@app.post("/url/inspect")
def url_inspect(request: UrlRequest, http_request: ClientRequest):
    return inspect_source_url(request.url, http_request)


@app.post("/url/import")
def url_import(request: UrlRequest, http_request: ClientRequest):
    return start_url_import(request.url, http_request)


@app.get("/status/{job_id}")
def job_status(job_id: str):
    job = get_job(job_id)

    if job is None:
        raise HTTPException(404, "Job not found.")

    clips = json.loads(job["clips"])

    # Extra fields so every page version can read the clips (the original fields stay unchanged).
    for clip in clips:
        if not isinstance(clip, dict):
            continue
        try:
            span = max(0.0, float(clip.get("end") or 0) - float(clip.get("start") or 0))
        except (TypeError, ValueError):
            span = 0.0
        clip.setdefault("duration", round(span, 2))
        link = clip.get("download")
        if isinstance(link, str) and link:
            clip.setdefault("download_url", link)
            clip.setdefault("filename", Path(link).name)

    response = {
        "job_id": job["job_id"],
        "status": job["status"],
        "clips": clips,
        "stage": job["stage"],
        "progress": job["progress"],
        "timings": json.loads(job["timings"] or "{}"),
        "source_mode": job["source_mode"],
        "youtube_url": job["youtube_url"],
        "video_name": job["video_name"]
    }

    if job["error"]:
        response["error"] = job["error"]

    return response


@app.get("/clips/{filename}")
def download_clip(filename: str):
    if Path(filename).name != filename:
        raise HTTPException(400, "Invalid filename.")

    if not filename.lower().endswith(".mp4"):
        raise HTTPException(400, "Invalid clip file.")

    path = OUTPUTS / filename

    if not path.is_file():
        raise HTTPException(404, "Clip not found.")

    return FileResponse(
        path,
        media_type="video/mp4",
        filename=filename
    )
