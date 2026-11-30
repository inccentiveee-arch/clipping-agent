# clipping-agent

An autonomous team of AI agents that runs several short-form clip pages at the same time. It studies what's going viral in each niche, works out *why*, turns long-form videos from the creators you clip for into vertical clips in the winning style, posts them on a schedule to TikTok, YouTube Shorts and Instagram Reels, and learns from its own results.

```
            ┌────────────── every page runs this in parallel ──────────────┐
            │                                                               │
 Scout ───► Analyst ───► Strategist ───► Producer ───► Editor ───► Publisher
  finds      breaks down   writes the      picks the      renders     posts on
  outlier    why it held   page's          best moments   9:16 clips  schedule
  clips in   attention:    playbook +      in your        in the      (or exports
  the niche  hook, pacing, exact edit      creators'      playbook's  in dry run)
             captions,     style           long videos    style + QA       │
             structure          ▲                                          │
                                └──────────── Tracker ◄────────────────────┘
                                   real views / retention of our own posts
```

| Agent | What it does |
|---|---|
| **Scout** | Lists recent posts of competitor clip pages (TikTok / YouTube Shorts) and, optionally, YouTube keyword search. Scores each clip against *its own page's median* (a 10x outlier says more than raw views). |
| **Analyst** | Downloads the top outliers, measures cut rate, speech pace, time to first word and dead air, transcribes them, grabs frames (dense in the first 3s), and has Claude explain the hook, retention mechanics and editing system with concrete numbers. Deletes the media afterwards. |
| **Strategist** | Merges recent breakdowns and our own post performance into a versioned **playbook** per page: moments to hunt, hook formulas, target length, titles, and a machine-readable **edit style** (font, caption chunking, colors, layout, punch-ins) that the editor renders directly. Runs an A/B between a main and an alternate style. |
| **Producer** | Pulls new long-form videos from the creators you're authorized to clip, transcribes them with word timestamps, and has Claude pick standalone moments with exact in/out points, optional cold-open teasers, hook banner, title, caption and hashtags. |
| **Editor** | Face-tracked 16:9 to 9:16 reframe (blurred-background fallback for gameplay or screen content), word-by-word animated captions, hook banner, emphasis punch-in zooms, optional progress bar, loudness normalized to -14 LUFS. Claude then checks frames from every render and fixes or discards bad ones. |
| **Publisher** | Spreads each page's clips across its posting windows and uploads through the official APIs. In dry run, it exports each clip with its caption for posting by hand. |
| **Tracker** | Pulls views, likes, comments and shares at about 2h, 24h, 72h and 7 days, plus retention where the platform exposes it, and feeds them back to the strategist. |

## Ground rules built in

- **Only authorized creators get clipped.** Every source needs an `authorization` note (clipping campaign, written permission). Competitor clips are downloaded only to analyze them, then deleted, and are never reposted.
- **Official posting APIs only.** No browser automation and no evading platform detection, so the pages stay safe.
- **Budget cap.** Claude spend stops at `settings.llm.daily_budget_usd` per rolling 24h. Rendering and posting keep going.
- **Dry run by default.** Nothing is posted until you set `dry_run: false`.

## Quick start

Needs Python 3.11+ and ffmpeg built with libass (any normal Linux/macOS ffmpeg). Docker is easiest for a server (see below).

```bash
pip install -e .
```

```bash
clipper init
```

Next, edit **`config/config.yaml`**. For each page, fill in its niche, the `competitor_accounts` to learn from (profile URLs of top clip pages in that niche) and the `sources` you clip (creators' YouTube channels or a local folder, each with an authorization note). Put your `ANTHROPIC_API_KEY` in **`.env`**.

```bash
clipper doctor
```

```bash
clipper daily
```

`clipper daily` runs the whole pipeline once for every page in parallel. In dry run, finished clips land in `data/exports/<page>/<date>/`, with a `.txt` caption next to each video. Look at them, adjust the config, and run it again.

```bash
clipper serve
```

`clipper serve` keeps running: the daily research and production run, posting every 30s, metrics hourly, and top-ups when a page's queue runs low.

When the output looks right, connect the platforms (below), set `dry_run: false`, and leave `clipper serve` running.

### Running on a server (recommended)

```bash
docker compose up -d --build
```

```bash
docker compose logs -f
```

`config/` and `data/` are mounted, so state, tokens and renders survive restarts. A 4-8 vCPU VPS handles five pages at two posts per page per day. Whisper `small` on CPU transcribes an hour of audio in about 10-15 minutes, and a 60s render takes about 30-60s. Raise `max_heavy_jobs` on bigger machines, or use a GPU and whisper `large-v3` for better captions.

## Connecting the platforms

Each page posts as its own account. Connect each (page, platform) pair once:

**YouTube Shorts**
1. In Google Cloud Console, create a project, enable *YouTube Data API v3* and *YouTube Analytics API*, and create an OAuth client of type *Desktop app*. Set `GOOGLE_CLIENT_SECRETS` in `.env` to its JSON file.
2. `clipper auth youtube --account <page-id>`, then sign in with that page's channel. On a remote server, run `ssh -L 8765:localhost:8765 <server>` first.
3. Unverified API projects can only upload **private** videos. Submit the project for Google's API audit to post publicly. The default quota is 10,000 units per day and each upload costs about 1,600, so request a quota increase for more than ~6 uploads per day per project.

**TikTok**
1. At developers.tiktok.com, create an app with **Content Posting API (Direct Post)** and Login Kit, with scopes `user.info.basic`, `video.publish` and `video.list`. Put the client key, secret and redirect URI in `.env`.
2. `clipper auth tiktok --account <page-id>`, then open the link, approve as that page, and paste back the URL you land on.
3. Until TikTok audits the app, posts can only be private: set `tiktok_privacy_level: SELF_ONLY` for that page and apply for the audit.

**Instagram Reels**
1. The Instagram account must be a Business or Creator account linked to a Facebook Page.
2. Create a Meta app with `instagram_basic`, `instagram_content_publish`, `instagram_manage_insights` and `pages_read_engagement`. In development mode it works for accounts that have a role on the app. A System User token from Business Settings doesn't expire.
3. `clipper auth instagram --account <page-id> --ig-user-id <id> --token <token>`

A page/platform that isn't connected yet falls back to exporting, so the rest keep posting.

## Running many pages at once

- Every page in `accounts:` gets its own research, playbook, A/B test, queue, posting windows and platform logins, and they all run concurrently (`max_parallel_accounts`).
- CPU-heavy work (transcription, rendering) shares a limit (`max_heavy_jobs`) so five pages don't overload the machine.
- One page failing (a bad source URL, an expired token) never stops the others; it shows in `clipper status`.
- Pages that study the same viral clip share one analysis, and pages clipping the same creator share one download.
- Add a page by adding a block to the config; remove it by setting `enabled: false`.

## Commands

| Command | |
|---|---|
| `clipper daily [-a page]` | Full pipeline once, all pages in parallel |
| `clipper serve` | Run forever (what Docker runs) |
| `clipper status` | Queue per page, next post, last 24h spend, recent problems |
| `clipper playbook -a page` | The page's current playbook and edit style |
| `clipper breakdowns -a page` | Recent "why it went viral" analyses |
| `clipper scout / analyze / strategize / produce / render / schedule / post / track` | Run one step (add `-a page`, `--limit`, `--force`) |
| `clipper clip video.mp4 --start 120 --end 165 -a page --hook "..."` | Render one clip by hand in the page's style (no Claude call) |
| `clipper auth youtube\|tiktok\|instagram -a page` | Connect a page's account |
| `clipper doctor` | Check tools, keys, config, connections |

## Cost

All agent roles use Claude (`claude-opus-5-5` by default). Rough cost at defaults with five pages: about $4/day for analyses (4 per page), $2-3/day for clip planning, about $1/day for strategy and $0.50/day for render QA, so **about $8-10/day**, capped by `daily_budget_usd`. To halve it, set `settings.llm.model: claude-sonnet-5-5` or lower `scout.analyze_per_day`. `clipper status` shows actual spend.

## Limits to know

- **Retention of other people's videos isn't public.** The analyst infers it from structure and engagement ratios. Your own posts get real retention: YouTube Analytics gives average % viewed, and Instagram gives average watch time. TikTok's API gives counts only.
- **Trending sounds** can't be attached through TikTok's API. Clips keep the original audio.
- **Competitor scouting** works best with TikTok and YouTube profile URLs. Instagram profiles usually need a login to list, so the scout logs a warning and moves on. If a site changes and listing breaks, run `pip install -U yt-dlp`.
- Platform audits (YouTube API audit, TikTok Direct Post audit) are one-time approvals that only you can request. Until then, posts are private.

## Layout

```
clipper/
  agents/        scout, analyst, strategist, producer, editor, publisher, tracker
  media/         download (yt-dlp), transcribe (faster-whisper), probe/cuts, reframe (YuNet face tracking),
                 captions (ASS), render (ffmpeg)
  platforms/     youtube, tiktok, instagram, export (dry run)
  orchestrator.py  runs pages in parallel; `serve` loop
  schemas.py     what agents hand each other: VideoBreakdown -> Playbook/EditStyle -> ClipPlan -> QAResult
  llm.py         Claude calls (structured outputs, fallbacks, cost tracking, budget)
  store.py       SQLite state for every page
assets/          caption fonts (OFL) and the YuNet face model (MIT)
config/          config.example.yaml
tests/           unit tests + an offline end-to-end run of two pages
```
