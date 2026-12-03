"""Command line: `clipper <command>`. Run `clipper --help` for the list."""

from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import os
import shutil
import sys
from datetime import timedelta
from pathlib import Path

from .config import FONTS_DIR, REPO_ROOT, default_config_path, load_config

log = logging.getLogger("clipper")


def _setup_logging(data_dir: Path | None, verbose: bool) -> None:
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(threadName)-12s %(message)s", "%H:%M:%S")
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(fmt)
    root.addHandler(h)
    if data_dir:
        (data_dir / "logs").mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(data_dir / "logs" / "clipper.log", maxBytes=10_000_000,
                                                  backupCount=5)
        fh.setFormatter(fmt)
        root.addHandler(fh)
    for noisy in ("httpx", "httpx2", "googleapiclient", "urllib3", "faster_whisper", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _team(args):
    from .orchestrator import Team

    return Team(load_config(args.config))


def _accounts(team, args):
    return team.ctx.config.active_accounts(args.account or None)


# --------------------------------------------------------------------------- commands
def cmd_init(args) -> None:
    cfg = default_config_path() if args.config is None else args.config
    example = REPO_ROOT / "config" / "config.example.yaml"
    if cfg.exists():
        print(f"{cfg} already exists; leaving it alone")
    else:
        cfg.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(example, cfg)
        print(f"created {cfg}: fill in your pages, creators and competitor accounts")
    env = REPO_ROOT / ".env"
    if not env.exists():
        shutil.copy(REPO_ROOT / ".env.example", env)
        print(f"created {env}: add your API keys")


def cmd_doctor(args) -> None:
    import subprocess

    ok = True

    def check(label: str, passed: bool, hint: str = "") -> None:
        nonlocal ok
        ok &= passed
        print(f"  [{'ok' if passed else '!!'}] {label}" + (f"  -> {hint}" if hint and not passed else ""))

    print("System")
    check("ffmpeg installed", shutil.which("ffmpeg") is not None, "install ffmpeg")
    filters = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout \
        if shutil.which("ffmpeg") else ""
    check("ffmpeg has libass (captions)", " ass " in filters, "use an ffmpeg build with libass")
    check("caption fonts present", len(list(FONTS_DIR.glob("*.ttf"))) >= 4, "assets/fonts is missing files")
    try:
        import cv2

        from .media.reframe import YUNET_PATH
        cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320))
        check("face detector loads", True)
    except Exception as e:  # noqa: BLE001
        check("face detector loads", False, str(e))
    try:
        import faster_whisper  # noqa: F401

        check("faster-whisper installed", True)
    except ImportError:
        check("faster-whisper installed", False, "pip install faster-whisper")

    print("Keys")
    check("ANTHROPIC_API_KEY set", bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")),
          "add it to .env")
    print(f"  [{'ok' if os.environ.get('YOUTUBE_API_KEY') else '--'}] YOUTUBE_API_KEY (optional: keyword scouting)")

    print("Config")
    try:
        cfg = load_config(args.config)
        check(f"{len(cfg.accounts)} pages configured", bool(cfg.accounts))
        print(f"  mode: {'DRY RUN, clips are exported to data/exports' if cfg.settings.dry_run else 'LIVE posting'}")
        data = cfg.settings.resolved_data_dir()
        for a in cfg.accounts:
            parts = []
            for t in a.platforms:
                f = data / "credentials" / a.id / f"{t.platform}.json"
                parts.append(f"{t.platform}:{'connected' if f.exists() else 'not connected'}")
            print(f"  - {a.id} ({a.posts_per_day}/day, {len(a.sources)} creators, "
                  f"{len(a.competitor_accounts)} competitors): {', '.join(parts)}")
            if not a.competitor_accounts and not a.niche_keywords:
                print("      !! no competitor_accounts or niche_keywords: the scout has nothing to study")
    except Exception as e:  # noqa: BLE001
        check("config valid", False, str(e))
    print("\nall good" if ok else "\nfix the items marked !!")


def cmd_daily(args) -> None:
    team = _team(args)
    res = team.daily(args.account or None)
    for aid, r in res.items():
        print(f"{aid}: {r}")


def cmd_serve(args) -> None:
    _team(args).serve()


def cmd_watch(args) -> None:
    """Follow live Twitch streams: every few minutes read the new chat, clip what it reacts to, render it and
    queue it (posting still follows each page's approval setting). `clipper serve` does this too."""
    import time as _time

    team = _team(args)
    every = (args.every or team.ctx.settings.producer.live_poll_minutes) * 60
    while True:
        for aid, r in team.live(args.account or None).items():
            if r:
                print(f"{aid}: {r}", flush=True)
        if args.once:
            return
        _time.sleep(every)


def cmd_step(args) -> None:
    from .agents.analyst import Analyst
    from .agents.editor import Editor
    from .agents.producer import Producer
    from .agents.publisher import Publisher
    from .agents.scout import Scout
    from .agents.strategist import Strategist
    from .agents.tracker import Tracker
    from .concurrency import run_per_account

    team = _team(args)
    ctx = team.ctx
    step = args.step
    if step == "post":
        print(f"posted {Publisher(ctx).post_due()}")
        return
    if step == "track":
        print(f"captured {Tracker(ctx).run()} snapshots")
        return
    fns = {
        "scout": lambda a: Scout(ctx).run(a),
        "analyze": lambda a: Analyst(ctx).run(a, args.limit),
        "strategize": lambda a: Strategist(ctx).run(a, force=args.force),
        "produce": lambda a: (Producer(ctx).ingest_sources(a), Producer(ctx).run(a, args.limit or a.posts_per_day * 2)),
        "render": lambda a: Editor(ctx).run(a, args.limit or a.posts_per_day * 2),
        "schedule": lambda a: Publisher(ctx).schedule(a),
    }
    res = run_per_account(_accounts(team, args), fns[step], ctx.settings.max_parallel_accounts, step)
    for aid, r in res.items():
        print(f"{aid}: {r}")


def cmd_auth(args) -> None:
    cfg = load_config(args.config)
    acct = cfg.account(args.account)
    path = cfg.settings.resolved_data_dir() / "credentials" / acct.id / f"{args.platform}.json"
    if args.platform == "youtube":
        from .platforms.youtube import authorize

        authorize(path, port=args.port)
    elif args.platform == "tiktok":
        from .platforms.tiktok import authorize

        authorize(path)
    else:
        from .platforms.instagram import save_credentials

        if not (args.ig_user_id and args.token):
            sys.exit("instagram needs --ig-user-id and --token (see README)")
        save_credentials(path, args.ig_user_id, args.token)


def cmd_status(args) -> None:
    from .store import utcnow

    team = _team(args)
    st, ctx = team.ctx.store, team.ctx
    spent = st.spend_since(utcnow() - timedelta(hours=24))
    print(f"mode: {'DRY RUN' if ctx.settings.dry_run else 'LIVE'} | Claude spend last 24h: ${spent:.2f} "
          f"(budget ${ctx.settings.llm.daily_budget_usd:.2f})\n")
    for a in _accounts(team, args):
        counts = {r["status"]: r["n"] for r in st.q(
            "SELECT status, COUNT(*) n FROM clips WHERE account_id=? GROUP BY status", a.id)}
        nxt = st.one("SELECT scheduled_for, platform FROM posts WHERE account_id=? AND status='scheduled' "
                     "ORDER BY scheduled_for LIMIT 1", a.id)
        posted = st.one("SELECT COUNT(*) n FROM posts WHERE account_id=? AND status IN ('posted','exported') "
                        "AND posted_at >= ?", a.id, (utcnow() - timedelta(hours=24)).isoformat())["n"]
        pb = st.latest_playbook(a.id)
        scouted = st.one("SELECT COUNT(*) n FROM scouted WHERE account_id=?", a.id)["n"]
        analyzed = st.one("SELECT COUNT(*) n FROM breakdowns WHERE account_id=?", a.id)["n"]
        print(f"[{a.id}] {a.display_name}")
        print(f"  research: {scouted} scouted, {analyzed} analyzed, playbook v{pb[0] if pb else '-'}")
        print(f"  clips: {json.dumps(counts)} | posted last 24h: {posted} | next: "
              f"{(nxt['scheduled_for'] + ' ' + nxt['platform']) if nxt else '-'}")
        for e in st.q("SELECT at, agent, level, message FROM events WHERE account_id=? AND level IN ('warn','error') "
                      "ORDER BY id DESC LIMIT 3", a.id):
            print(f"  ! {e['at']} {e['agent']}: {e['message'][:160]}")
        print()


def cmd_playbook(args) -> None:
    team = _team(args)
    for a in _accounts(team, args):
        version, pb = team.ctx.playbook(a)
        print(f"# {a.display_name}: playbook v{version}\n")
        print(pb.model_dump_json(indent=2))


def cmd_breakdowns(args) -> None:
    team = _team(args)
    for a in _accounts(team, args):
        rows = team.ctx.store.q(
            "SELECT b.video_id, b.breakdown_json, s.url, s.views, s.outlier FROM breakdowns b "
            "LEFT JOIN scouted s ON s.id=b.video_id AND s.account_id=b.account_id "
            "WHERE b.account_id=? ORDER BY b.id DESC LIMIT ?", a.id, args.limit or 5)
        print(f"# {a.display_name}")
        for r in rows:
            bd = json.loads(r["breakdown_json"])
            print(f"\n## {r['url']}  ({r['views']} views, {r['outlier']}x page median)")
            print(f"{bd['one_line_summary']}\nHook ({bd['hook_type']}, lands {bd['seconds_until_hook_lands']}s): "
                  f"{bd['spoken_hook']!r}")
            print("Why it performed:\n" + "\n".join(f"  - {x}" for x in bd["why_it_performed"]))
            print("Lessons:\n" + "\n".join(f"  - {x}" for x in bd["replicable_lessons"]))


def cmd_clip(args) -> None:
    """Render one clip by hand with the page's current style (no Claude calls). Good for checking the look."""
    from .agents.editor import Editor, place_text
    from .media.captions import build_ass, map_words, write_ass
    from .media.overlay import render_headline
    from .media.probe import probe
    from .media.reframe import default_stack
    from .media.render import RenderJob, render
    from .media.transcribe import transcribe

    team = _team(args)
    acct = team.ctx.config.account(args.account[0] if args.account else team.ctx.config.accounts[0].id)
    _, pb = team.ctx.playbook(acct)
    style = pb.alt_edit_style if args.alt else pb.edit_style
    src = Path(args.video)
    info = probe(src)
    tr = transcribe(src, team.ctx.settings.whisper, language=acct.language or None)
    top_h = int(min(max(style.split_cam_share, 0.35), 0.6) * 1920) // 2 * 2
    stack = default_stack(cam_share=min(max(style.split_cam_share, 0.18), 0.34)) if style.layout == "stack" else None
    src_cfg = next((s for s in acct.sources if s.facecam_box), None)
    cam_box = tuple(src_cfg.facecam_box) if src_cfg else None
    content_box = tuple(src_cfg.content_box) if src_cfg and src_cfg.content_box else None
    pieces, _, reframes = Editor.plan_pieces(src, info, [(args.start, args.end)], 0.0, style, top_h, cam_box,
                                             content_box, stack)
    duration = args.end - args.start
    words = map_words(tr.words_between(args.start, args.end), pieces)
    out = Path(args.out or team.ctx.path("renders", acct.id) / f"manual_{src.stem}_{int(args.start)}.mp4")
    headline, hh = None, 0
    if args.hook and style.hook_banner:
        headline, hh = render_headline(args.hook, style.hook_banner_style, out.with_name(out.stem + "_headline.png"),
                                       quote=args.quote or "", emoji=style.hook_banner_emoji)
    overlays, regions = place_text(headline, hh, style, reframes, pieces, info, duration)
    ass = write_ass(out.with_suffix(".ass"), build_ass(words, style, duration, reframes[-1].mode,
                                                       watermark=acct.watermark, regions=regions))
    render(RenderJob(src=src, info=info, pieces=pieces, reframes=reframes, ass_path=ass, out_path=out,
                     style=style, overlays=overlays))
    print(f"rendered {out} (layout {' -> '.join(r.mode for r in reframes)})")


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env")
    except ImportError:
        pass

    p = argparse.ArgumentParser(prog="clipper", description="Autonomous multi-page clipping team")
    p.add_argument("--config", type=Path, default=None, help="config file (default config/config.yaml)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    def with_accounts(sp):
        sp.add_argument("--account", "-a", action="append", help="limit to these page ids (repeatable)")
        return sp

    sub.add_parser("init", help="create config/config.yaml and .env from the examples").set_defaults(fn=cmd_init)
    sub.add_parser("doctor", help="check tools, keys, config and connections").set_defaults(fn=cmd_doctor)
    with_accounts(sub.add_parser("daily", help="run the full pipeline once for every page")).set_defaults(fn=cmd_daily)
    sub.add_parser("serve", help="run forever: daily pipeline, posting, tracking").set_defaults(fn=cmd_serve)

    for name in ("scout", "analyze", "strategize", "produce", "render", "schedule", "post", "track"):
        sp = with_accounts(sub.add_parser(name, help=f"run only the {name} step"))
        sp.add_argument("--limit", type=int, default=None)
        sp.add_argument("--force", action="store_true", help="strategize even without new data")
        sp.set_defaults(fn=cmd_step, step=name)

    sp = with_accounts(sub.add_parser("watch", help="clip live Twitch streams from chat reactions, a few minutes "
                                                    "behind live"))
    sp.add_argument("--every", type=float, default=None, help="minutes between checks (default: settings)")
    sp.add_argument("--once", action="store_true", help="check once and exit")
    sp.set_defaults(fn=cmd_watch)
    sp = sub.add_parser("auth", help="connect a page's platform account")
    sp.add_argument("platform", choices=["youtube", "tiktok", "instagram"])
    sp.add_argument("--account", "-a", required=True)
    sp.add_argument("--ig-user-id")
    sp.add_argument("--token")
    sp.add_argument("--port", type=int, default=8765)
    sp.set_defaults(fn=cmd_auth)

    with_accounts(sub.add_parser("status", help="queues, next posts, spend, recent problems")).set_defaults(fn=cmd_status)
    with_accounts(sub.add_parser("playbook", help="print each page's current playbook")).set_defaults(fn=cmd_playbook)
    sp = with_accounts(sub.add_parser("breakdowns", help="print recent video breakdowns"))
    sp.add_argument("--limit", type=int, default=5)
    sp.set_defaults(fn=cmd_breakdowns)

    sp = with_accounts(sub.add_parser("clip", help="render one clip by hand with a page's style"))
    sp.add_argument("video")
    sp.add_argument("--start", type=float, required=True)
    sp.add_argument("--end", type=float, required=True)
    sp.add_argument("--hook", default="", help="headline text (emoji welcome)")
    sp.add_argument("--quote", default="", help="optional quote line under the headline")
    sp.add_argument("--alt", action="store_true", help="use the A/B alternate style")
    sp.add_argument("--out")
    sp.set_defaults(fn=cmd_clip)

    args = p.parse_args(argv)
    data_dir = None
    if args.cmd not in ("init",):
        try:
            data_dir = load_config(args.config).settings.resolved_data_dir()
        except Exception:  # noqa: BLE001 - doctor reports config problems itself
            data_dir = None
    _setup_logging(data_dir, args.verbose)
    args.fn(args)


if __name__ == "__main__":
    main()
