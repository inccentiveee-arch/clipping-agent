# Editing-style research: top Lacy and TJR clips (Nov 30, 2026)

**Method.** I listed the latest 60 Shorts on each channel below and ranked them by views relative to that channel's own median (the outlier ratio). For each top clip plus one median clip per channel, I looked at four full-resolution frames from YouTube's public previews: the opening frame and the 25%, 50% and 75% marks.

**Limits.** Audio, cut rate and retention couldn't be measured, because YouTube refused full video access from this server. Fourteen clips is a small sample. Treat these as starting points that the strategist will test, not rules.

## Clips studied

| Channel | Clip | Views | vs. channel median |
|---|---|---|---|
| Lacy (official, 1.05M subs) | [Lacy Had to FIRE His Cameraman](https://www.youtube.com/shorts/oJvlpT688Ug) | 810K | 23.5x |
| Lacy (official) | [Lacy Bought ANOTHER Car](https://www.youtube.com/shorts/g6y75yO4ncA) | 326K | 9.4x |
| Lacy (official) | [EVERYBODY Getting a Fortnite Skin But Lacy](https://www.youtube.com/shorts/yta0BvOKdfA) | 253K | 7.3x |
| Lacy (official) | [Marlon & Adapt Were Not Messing With Lacy's Joke](https://www.youtube.com/shorts/TJYpALLT1y4) | 176K | 5.1x |
| Lacy (official), median | [Lacy DROPPED His Richard Mille](https://www.youtube.com/shorts/AaOjSzrSUOU) | 36K | 1.0x |
| Apollowaffles (fan) | [Core Adapt Has ZERO Rizz](https://www.youtube.com/shorts/lvEdTlScmiA) | 49K | 10.2x |
| Apollowaffles (fan) | [Lacy and Marlon act zesty](https://www.youtube.com/shorts/Lz9BP5EzbWQ) | 20K | 4.2x |
| TJR (official) | [TJR](https://www.youtube.com/shorts/mdsm1HqTlJY) (selfie with his girlfriend) | 225K | 7.4x |
| TJR (official) | [Fullporting CPI](https://www.youtube.com/shorts/hXfa4yBnxn8) | 191K | 6.3x |
| TJR (official) | [Crazy](https://www.youtube.com/shorts/5DtWxvTKX0k) ($1M into NVIDIA earnings) | 135K | 4.4x |
| TJR (official) | [Profitable in GTA 6??](https://www.youtube.com/shorts/wIO8-C8nVc8) | 115K | 3.8x |
| TJR (official), median | [Height mogged](https://www.youtube.com/shorts/E_kG7pHyd2s) | 31K | 1.0x |
| TJR Live | [#tjrtrades #tjr](https://www.youtube.com/shorts/TLGB7jjVdwc) ("same age btw.") | 30K | 94x |
| TJR Clips (fan) | [bro's $3.5m car came with a window breaker](https://www.youtube.com/shorts/16p35sKDyiI) | 33K | 29x |

## TJR: what the winners do

1. **Split screen, facecam on top.** The cam panel takes about 50-55% of the height and is framed tight on his face. The bottom shows the chart, the P&L, the order ticket, or a game's stock screen. His shocked face is the hook; the screen is the proof.
2. **One persistent headline on the seam,** in TikTok's native text style: a white rounded box with black sentence-case text, CAPS on the stakes, and one emoji at the end. It stays up for the whole clip. Examples: "TJR puts 1 MILLION dollars into NVIDIA earnings 😳", "#1 daytrader reaction when he saw TRADING was in GTA 6 😳".
3. **An optional quote line** in white under the headline: "TJR FULLPORTED CPI 😭" / *"I blew all of the accounts"*.
4. **No word-by-word captions** on any of the top trading clips.
5. **Stakes, numbers and news** drive the hooks: CPI, earnings, $1M positions, blowing accounts.
6. **The YouTube title is almost empty** ("Crazy", "Can't believe it") plus `#tjrtrades #tjr`. The on-screen headline does the work.
7. **Lifestyle and meme formats also hit.** Examples: a selfie with no text (his #1 clip), a "same age btw." comparison meme (someone else's "I graduated from Harvard" video stacked over his "I bought a $3.5M Koenigsegg at 23"), and black-and-white meme edits.
8. **The fan page format** that outperforms its own median by 29x: a bold white headline on black at the top ("Bro's $3.5M car came with a window breaker 💀"), the 16:9 video letterboxed in the middle, and small source subtitles.

## Lacy: what the winners do

1. **Raw, native footage:** vertical phone or IRL video, a full-frame crop of the room cam, or a split for reactions (room cam on top, the thing he's reacting to below).
2. **One word on screen at a time** (two at most), in tall condensed heavy all-caps (Anton / Bebas-like), white with a thin dark outline. Captions sit around mid-frame, above the head in selfies, or on the seam in splits.
3. **Each speaker gets their own caption color:** Lacy in white, his friends in yellow or cyan.
4. **Non-speech moments are captioned in asterisks:** `*CRASH FALLS*`, `*FORTNITE SKIN*`, `*RICHARD MILLIE*`.
5. **No headline banner on the official channel.** The title carries the hook: Title Case with one word in CAPS ("Lacy Had to FIRE His Cameraman", "EVERYBODY Getting a Fortnite Skin But Lacy").
6. **Storylines beat gameplay:** purchases, firing the cameraman, pranks with Marlon and Adapt, skins and awards.
7. **Fan page format (Apollowaffles, 10x its median):** the 16:9 clip centered over a blurred copy of itself, with a persistent TikTok-style context headline at the top in a casual tone with emoji ("Adapt attempts to spit game but it backfires quick😭💔") and no word captions.

## What the system now does with this

- **`style_preset: trading_split` (TJR page):**
  - Split with a 52% facecam panel, a persistent TikTok-style headline on the seam with an optional quote line, and captions off.
  - The A/B alternate adds single-word captions under the chart.
- **`style_preset: irl_streamer` (Lacy page), revised after the practice clips:**
  - Main look is the `stack` layout:
    - a short full-width facecam at the very top (about 26% of the frame; the first try at 48% was too big);
    - the game or screen beside the cam filling the rest of the frame;
    - a plain TikTok white-box headline on the cam/game seam, with no yellow marker and no emoji burned in (see below);
    - two-word Poppins Black captions with the active word in yellow and a pop, no trailing commas or periods;
    - numbers on their own caption at 2.3x size in yellow (countdowns, money);
    - a still frame: at most one or two punch-ins, held on the facecam panel only, on the biggest reaction. The earlier slow push-in plus full-frame punch-ins read as glitching, because zoompan snaps to whole pixels and full-frame zooms moved the seam under the headline;
    - a compressor before loudness normalization, so screams don't drown the speech.
  - The A/B alternate is Lacy's own channel look: one huge Anton word at a time and no headline.
- **Emoji:**
  - Viewers read anything but Apple's emoji as "Android", and Apple's artwork isn't licensed for commercial use.
  - So headlines carry no burned-in emoji by default (`hook_banner_emoji: false`), and the emoji goes in the post title and caption, where each viewer's phone draws its own.
  - A pack you hold the rights to can be used with `CLIPPER_EMOJI_DIR` (PNGs named by codepoint, e.g. `1f62d.png`).
- **Producer:**
  - Writes headlines in the style above: sentence case, CAPS on the stakes, one emoji (which also goes in the title).
  - Pushes the curiosity gap with the most extreme true detail, but never claims anything the clip doesn't show.
  - The first 3 seconds are already the story.
  - For a build-up with a payoff (countdown, reveal, a bet resolving), it starts on the build and doesn't cold-open on the payoff. The GTA 6 practice clip lost its hook that way.
  - It keeps only the last beats of the build, so the payoff lands within about 7 seconds: count from 3, not 10.
  - Adds quote lines and `*SOUND*` descriptors for non-speech moments.
- **Analyst:** now records speaker color coding, sound-descriptor captions, persistent headlines and split ratio, so future breakdowns capture these traits automatically.

## Not reproduced yet

- **Per-speaker caption colors.** This needs speaker diarization; Whisper doesn't separate speakers.
- **Black-and-white meme endings and comparison memes** ("same age btw."). These need a second source video.
- **Title formulas.** The producer writes titles, but the official channels' Title-Case-with-one-CAPS-word pattern only lives in the playbook's title templates.
