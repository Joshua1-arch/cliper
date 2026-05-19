---
title: Clip Factory
emoji: 🎥
colorFrom: blue
colorTo: indigo
sdk: streamlit
app_file: app.py
pinned: false
---
# AI Viral Clip Factory

Lightweight Streamlit app that downloads a source video, samples frames with FFmpeg, asks the configured OpenAI-compatible API for viral moments, cuts the selected moment, previews it, and posts to connected platforms.

## Setup

```powershell
cd C:\Users\Joshua\Desktop\clip
python -m pip install -r requirements.txt
```

Put private credentials in `.env`. Do not post or share `.env`.

```dotenv
AI_API_KEY=your_freemodel_key_here
AI_BASE_URL=https://api.freemodel.dev/v1
AI_MODEL=gpt-4o-mini

TIKTOK_ACCESS_TOKEN=
TIKTOK_PRIVACY_LEVEL=SELF_ONLY

INSTAGRAM_GRAPH_API_TOKEN=
INSTAGRAM_USER_ID=
INSTAGRAM_PUBLIC_VIDEO_URL=

X_BEARER_TOKEN=
```

`.env.example` is safe to share. `.env` is ignored by `.gitignore`.

## Run

```powershell
cd C:\Users\Joshua\Desktop\clip
python -m streamlit run app.py
```

Open http://localhost:8501.

## FFmpeg

The app first looks for a global `ffmpeg` command. If it is not installed globally, it falls back to the FFmpeg binary provided by `imageio-ffmpeg`.

This workspace also includes `bin/ffmpeg.cmd`, which points to the installed packaged FFmpeg binary.

## Platform Requirements

- AI: uses `AI_API_KEY`, `AI_BASE_URL`, and `AI_MODEL` from `.env`.
- TikTok: needs a user access token authorized for the Content Posting API.
- Instagram: Graph API publishing requires an Instagram professional account, Graph API token, IG user ID, and a public HTTPS URL for the video file.
- X: needs a token with media upload and post write permissions.

Downloaded sources are stored in `downloads/`; generated clips are stored in `clips/`; sampled analysis frames are stored in `frames/`.
