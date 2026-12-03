# clipping-agent

An autonomous team of AI agents that runs several short-form clip pages at the same time, built for clipping streamers (Lacy, TJR and the like) through their clipping campaigns. It studies what's going viral for each streamer, works out *why*, finds the moments in hours-long Twitch / Kick / YouTube VODs, turns them into vertical clips in the winning style, posts them on a schedule to TikTok, YouTube Shorts and Instagram Reels, and learns from its own results.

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
| **Producer** | Pulls new VODs from the streamers you're authorized to clip, finds the hype moments (below), and has Claude pick standalone clips with exact in/out points, optional cold-open teasers, hook banner, title, caption and hashtags, following the campaign's rules. |
| **Editor** | Picks a layout per clip: **split screen** (facecam on top, gameplay or chart below) when the streamer is a small facecam overlay, a face-tracked crop for just-chatting and IRL, a blurred background when there's no face. Adds word-by-word animated captions, a hook banner, emphasis punch-in zooms, an optional progress bar, and normalizes loudness to -14 LUFS. Claude then checks frames from every render and fixes or discards bad ones. |
| **Publisher** | Spreads each page's clips across its posting windows and uploads through the official APIs. In dry run, it exports each clip with its caption for posting by hand. |
| **Tracker** | Pulls views, likes, comments and shares at about 2h, 24h, 72h and 7 days, plus retention where the platform exposes it, and feeds them back to the strategist. |

## How a stream becomes clips: the chat radar (Twitch)

Chat is the audience voting in real time, so for Twitch streamers the producer finds moments the way a human stream clipper does, by watching chat:

1. **Read chat.** It samples the VOD's chat replay (one page of messages every 8 seconds of stream) and measures how fast chat is moving against that stream's own normal pace (a rolling 10-minute baseline).
2. **Find what chat reacted to.** A moment scores high when chat speeds up several times over, floods with one reaction (funny: KEKW, 💀, ICANT; shock: ???, WTF, NO WAY; W / L; hype; "CLIP IT"), or spams the same line ("ur a dirty scammer" x15, with the invisible characters chatters add to dodge Twitch's duplicate filter stripped). Community clips that viewers cut from the VOD add weight.
3. **Download only those minutes.** Each moment becomes a window (about 100 s before chat's reaction, since chat reacts 3-10 s late, and 40 s after). Only those minutes are downloaded (low resolution) and transcribed.
4. **Claude picks the clips.** Every window opens with what chat did ("chat x8.2 speed, mostly shock; top lines: "he's trolling" x6, "LACY BELIEVES IT" x4") and every transcript line carries a `{chat x6: funny x9}` marker. Each clip plan must name a **share trigger**: why viewers would comment, repost or tag a friend (drama to take sides on, a hater getting cooked, a W fans repost). Plans without one are dropped; a clip that only shows something happening doesn't travel.
5. **Video for the clip only.** The editor downloads just the clip's seconds at 1080p straight from the VOD's playlist.

**Live streams.** While a page's streamer is live, `clipper serve` (or `clipper watch`) runs this every `live_poll_minutes` (5 by default) on the VOD that is still recording: it reads only the new chat, waits until a moment's aftermath is recorded, and plans, renders and queues the clip. Clips are ready a few minutes after the moment happens; posting still follows each page's approval setting.

## Other long streams (Kick, YouTube)

Without a usable chat replay, the producer falls back to loudness:

1. **Audio only.** It downloads just the audio of a new VOD (a few hundred MB instead of many GB) and skips streams that are still live.
2. **Hype map.** It scores every second of the VOD. Loudness is measured against the streamer's own rolling baseline, so yelling, rage and laughing fits stand out. Chat activity from the chat replay (where the platform provides one) adds weight, with extra for hype messages like LMAO, KEKW, W, 💀 and "clip it".
3. **Windows.** It takes the top spikes (12 per pass by default), each with about 2.5 minutes of setup before the spike and 1.5 minutes after, and transcribes only those.
4. **Claude picks the clips.** Each window's transcript is marked with `LOUD +12dB` / `chat x4` markers. Claude also sees the streamer's most-viewed community clips this week (Twitch/Kick) to catch running jokes and storylines, plus the campaign rules.
5. **Video for the clip only.** It downloads just those seconds of video. The section is aligned to the audio so captions stay frame-accurate.

Later passes over the same VOD skip windows already used, and a VOD is retired once it stops producing good clips. Sources shorter than `long_source_minutes` (podcasts, YouTube videos, local files) use the plain full-transcript path.

## Editing styles

Each page starts from a style based on what actually performs for that kind of streamer. The research is in [docs/style-research.md](docs/style-research.md): the top Shorts from Lacy's and TJR's own channels and fan clip pages, Nov 2026.

| `style_preset` | Looks like | Main style | A/B alternate |
|---|---|---|---|
| `trading_split` | TJR's channel | Facecam on top (52%), chart / P&L below, one persistent TikTok-style headline on the seam ("TJR puts 1 MILLION dollars into NVIDIA earnings 😳") plus an optional quote line, no word captions | Same, plus single-word captions |
| `irl_streamer` | Lacy pages | Stack: small full-width cam (~26%) at the very top, game/screen filling the rest, plain white-box headline on the seam, 2-word yellow-highlight captions, huge numbers, `*SCREAMING*`-style sound captions, still frame with one cam punch-in on the big reaction | Lacy's own channel look: raw full-frame / split, one word at a time in condensed caps, no banner |
| `default` | generic | Two-word pop captions + 3s hook banner | Three-word karaoke captions |

Headlines are rendered with TikTok Sans and real color emoji. From there the strategist keeps or changes the style based on what your posts actually do.

## Campaign rules

Each streamer source carries its campaign's requirements:

```yaml
sources:
  - name: Lacy
    kind: twitch                    # twitch | kick | youtube_streams | youtube_channel | video | local_dir
    url: https://www.twitch.tv/lacy
    authorization: "Content Rewards: <campaign name>"
    required_in_caption: ["Lacy", "#LACY"]   # added to every caption that's missing them
    campaign_rules: "Lacy must be the main focus of every clip."   # given to the producer
```

Campaign briefs change often (budgets run out, tags change), so update these when you join a new round.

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

Next, edit **`config/config.yaml`**. It comes set up with a Lacy page (Twitch) and a TJR page (YouTube live streams), plus three disabled slots for more streamers. For each page, fill in the campaign you joined (`authorization`, `required_in_caption`, `campaign_rules`) and the `competitor_accounts` to learn from: TikTok or YouTube profile URLs of other pages already posting that streamer's clips. Put your `ANTHROPIC_API_KEY` in **`.env`**.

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

`clipper serve` keeps running: the daily research and production run, live clipping of Twitch streams every 5 minutes while a streamer is live, posting every 30s, metrics hourly, and top-ups when a page's queue runs low.

```bash
clipper watch -a lacy-clips
```

`clipper watch` runs only the live part in the foreground and prints what it clips (`--once` checks once and exits).

When the output looks right, connect the platforms (below), set `dry_run: false`, and leave `clipper serve` running.

### Running on a server (recommended)

```bash
docker compose up -d --build
```

```bash
docker compose logs -f
```

`config/` and `data/` are mounted, so state, tokens and renders survive restarts. A 4-8 vCPU VPS handles five pages at two posts per page per day. Because only hype windows are transcribed, a VOD pass costs about 45-60 minutes of audio, which whisper `small` does in roughly 10-15 minutes on CPU. A 60s render takes about 30-60s. Stream audio is noisy (game sound, music, alerts), so on a GPU machine use whisper `medium` or `large-v3` for noticeably better captions, and raise `max_heavy_jobs`. Budget about 1 GB of disk per VOD for audio and clip sections.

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
| `clipper watch [-a page] [--once]` | Clip live Twitch streams from chat reactions, a few minutes behind live |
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
- **YouTube often blocks video downloads from server IPs** ("Sign in to confirm you're not a bot"). Lacy and most streamers stream on Twitch or Kick, so their VODs aren't affected. When a YouTube clip can't be downloaded for analysis, the analyst falls back to YouTube's public preview frames (opening frame plus the 25/50/75% marks), which show the edit but not the audio or pacing. If you need YouTube-hosted sources, run the pipeline from a home connection.
- **Chat replay**: Twitch chat is read from the public web player's own chat replay, sampled rather than downloaded message by message, which is plenty to measure speed, reactions and spam. Kick chat replays usually can't be fetched, so Kick streams use loudness plus the community clips list. Live chat (IRC) isn't used: the recording VOD's chat replay is a minute or two behind live, which is fine for clipping.
- **Streamer layouts**: Lacy-style streams switch between a desktop with a facecam overlay and a full-screen camera. The editor detects the switch (frame-accurate, including OBS fades) and uses the cam-on-top layout for desktop parts and a face-tracked crop for camera parts of the same clip.
- **Twitch VODs expire** (typically 7-60 days, depending on the streamer's settings). The daily run picks up new VODs well within that.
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
