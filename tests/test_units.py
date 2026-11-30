from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pytest

from clipper.agents.producer import Producer, choose_variant
from clipper.agents.publisher import slot_times
from clipper.agents.scout import Scout, score_video
from clipper.agents.strategist import Strategist
from clipper.config import Account, Config
from clipper.llm import ClaudeLLM, LLMRefused, estimate_cost
from clipper.config import LLMSettings
from clipper.media.captions import ass_color, build_ass, chunk_words, map_words, TimedWord
from clipper.media.reframe import CropSegment, ReframePlan
from clipper.media.transcribe import Word
from clipper.schemas import ClipPlan, QAResult, default_edit_style, default_playbook
from clipper.store import Store

from .conftest import make_transcript


def _account(**kw) -> Account:
    base = {
        "id": "p", "display_name": "P", "niche": "n",
        "sources": [{"name": "c", "url": "/tmp", "kind": "local_dir", "authorization": "ok"}],
        "platforms": [{"platform": "tiktok"}],
    }
    base.update(kw)
    return Account.model_validate(base)


def test_source_requires_authorization():
    with pytest.raises(ValueError):
        _account(sources=[{"name": "c", "url": "/tmp", "authorization": "  "}])


def test_duplicate_page_ids_rejected():
    a = _account().model_dump()
    with pytest.raises(ValueError):
        Config.model_validate({"accounts": [a, a]})


def test_slot_times_spread_and_deterministic():
    acct = _account(posts_per_day=4, posting_windows=["11:00-13:00", "18:00-22:00"])
    d = date(2026, 12, 1)
    a = slot_times(acct, d, "America/New_York")
    assert a == slot_times(acct, d, "America/New_York")
    assert len(a) == 4 and a == sorted(a)
    local = [t.astimezone(__import__("zoneinfo").ZoneInfo("America/New_York")) for t in a]
    for t in local:
        hm = t.hour * 60 + t.minute
        assert 11 * 60 <= hm <= 13 * 60 or 18 * 60 <= hm <= 22 * 60
    assert len({t for t in a}) == 4


def test_score_prefers_outliers_and_recency():
    assert score_video(100_000, 10, 1) > score_video(100_000, 2, 1)
    assert score_video(100_000, 5, 1) > score_video(100_000, 5, 30)


def test_scout_filter(tmp_path):
    ctx = SimpleNamespace(settings=Config.model_validate({"accounts": [_account().model_dump()]}).settings)
    s = Scout(ctx)
    vids = [
        {"id": "t:1", "views": 900_000, "outlier": 9.0, "duration": 40, "published_at": None},
        {"id": "t:2", "views": 10_000, "outlier": 9.0, "duration": 40},     # too few views
        {"id": "t:3", "views": 900_000, "outlier": 1.1, "duration": 40},    # not an outlier
        {"id": "t:4", "views": 900_000, "outlier": 5.0, "duration": 900},   # too long
    ]
    assert [v["id"] for v in s.filter_and_rank(vids)] == ["t:1"]


def test_producer_validate_snaps_and_rejects():
    tr = make_transcript(120)
    pb = default_playbook(20, 60)
    acct = _account(min_clip_seconds=15, max_clip_seconds=60)
    plan = ClipPlan(start=3.1, end=27.3, cold_open_start=12.0, cold_open_end=14.5, hook_formula="x",
                    on_screen_hook="one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen", quote_line="", sound_captions=[], title="t" * 200,
                    description="d", hashtags=["#a", "b c"], why_it_will_retain="", predicted_score=14,
                    experiment="", punch_in_times=[0.1, 3.0, 100.0])
    out = Producer.validate(plan, tr, 120, pb, acct, taken=[])
    assert out is not None
    starts = {w.start for w in tr.words}
    assert any(abs(out.start - (s - 0.08)) < 1e-6 for s in starts)
    assert out.predicted_score == 10
    assert out.punch_in_times == [3.0]
    assert out.hashtags == ["a", "bc"]
    assert len(out.on_screen_hook.split()) <= 14 and len(out.title) <= 95
    assert out.start + 2 <= out.cold_open_start < out.cold_open_end <= out.end
    # Overlap with an existing clip is rejected; too short is rejected.
    assert Producer.validate(plan, tr, 120, pb, acct, taken=[(out.start, out.end)]) is None
    short = plan.model_copy(update={"start": 3.0, "end": 8.0})
    assert Producer.validate(short, tr, 120, pb, acct, taken=[]) is None
    # A cold open outside the clip is dropped, not fatal.
    bad = plan.model_copy(update={"cold_open_start": 90.0, "cold_open_end": 93.0})
    fixed = Producer.validate(bad, tr, 120, pb, acct, taken=[])
    assert fixed and fixed.cold_open_start == fixed.cold_open_end == 0.0


def test_variant_split_is_roughly_the_share():
    alts = sum(choose_variant(f"c{i}", 0.25) == "alt" for i in range(2000))
    assert 380 < alts < 620


def test_captions_map_and_chunk():
    words = [Word(10.0, 10.3, "Hello"), Word(10.4, 10.7, "world."), Word(20.0, 20.3, "Later")]
    tw = map_words(words, [(20.0, 21.0), (10.0, 11.0)])
    assert [(round(w.start, 2), w.text) for w in tw] == [(0.0, "Later"), (1.0, "Hello"), (1.4, "world.")]
    chunks = chunk_words([TimedWord(0, 0.2, "a"), TimedWord(0.3, 0.5, "b."), TimedWord(0.6, 0.8, "c")], 3)
    assert [[w.text for w in c] for c in chunks] == [["a", "b."], ["c"]]


def test_ass_output_has_styles_and_events():
    style = default_edit_style()
    words = [TimedWord(0, 0.4, "nobody"), TimedWord(0.45, 0.8, "tells")]
    ass = build_ass(words, style, 5.0, "face_crop", watermark="@page")
    assert "Style: Cap,Poppins Black" in ass
    assert ass.count("Dialogue: 1,") == 2 and "NOBODY" in ass and "@page" in ass
    assert ass_color("#FFE600") == "&H0000E6FF"
    # Captions off (TJR style): no caption events at all.
    off = style.model_copy(deep=True)
    off.captions.enabled = False
    assert build_ass(words, off, 5.0, "split").count("Dialogue: 1,") == 0
    # Captions move out of the way of a persistent headline band.
    y_default = int(build_ass(words, style, 5.0, "split", split_top_h=960).split("\\pos(540,")[1].split(")")[0])
    y_avoid = int(build_ass(words, style, 5.0, "split", split_top_h=960, avoid=(900, 1020)).split("\\pos(540,")[1].split(")")[0])
    assert y_default == 960 and y_avoid > 1020


def test_sound_captions_fill_gaps_only():
    from clipper.media.captions import add_sound_captions
    words = [TimedWord(0.0, 0.5, "hey"), TimedWord(3.0, 3.4, "bro")]
    out = add_sound_captions(words, [(1.0, "screams"), (3.1, "*CRASH*")], 6.0)
    sfx = [w for w in out if w.sfx]
    assert [(w.text, w.start) for w in sfx] == [("*screams*", 1.0)]  # the one on top of speech is dropped
    chunks = chunk_words(out, 3)
    assert ["*screams*"] in [[w.text for w in c] for c in chunks]


def test_crop_expression_piecewise():
    plan = ReframePlan("face_crop", [CropSegment(0, 2, 0.25), CropSegment(2, 5, 0.75)])
    expr = plan.x_expr(1920, 608)
    assert expr.startswith("if(lt(t,2.000),") and expr.count("if(") == 1
    single = ReframePlan("face_crop", [CropSegment(0, 5, 0.0)]).x_expr(1920, 608)
    assert single == "0"  # clamped to the frame


def test_strategist_sanitize_clamps():
    pb = default_playbook()
    pb.target_min_seconds, pb.target_max_seconds = 1, 500
    pb.alt_style_share = 0.9
    pb.edit_style.captions.words_per_chunk = 9
    pb.edit_style.punch_in_zoom = 3.0
    out = Strategist.sanitize(pb, _account(min_clip_seconds=15, max_clip_seconds=75))
    assert (out.target_min_seconds, out.target_max_seconds) == (15, 75)
    assert out.alt_style_share == 0.5 and out.edit_style.captions.words_per_chunk == 4
    assert out.edit_style.punch_in_zoom == 1.25


def test_store_playbook_versions_and_spend(tmp_path):
    st = Store(tmp_path / "db.sqlite")
    assert st.save_playbook("p", {"a": 1}) == 1
    assert st.save_playbook("p", {"a": 2}) == 2
    assert st.latest_playbook("p") == (2, {"a": 2})
    st.record_usage(account_id="p", agent="x", model="claude-opus-5-5", usage={"input_tokens": 1}, cost=1.5)
    from datetime import timedelta
    from clipper.store import utcnow
    assert st.spend_since(utcnow() - timedelta(hours=1)) == pytest.approx(1.5)


# ---------------------------------------------------------------- Claude wrapper
class _FakeStream:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.msg


class _FakeClient:
    def __init__(self, msg):
        self.kwargs = None
        outer = self

        class _Messages:
            def stream(self, **kw):
                outer.kwargs = kw
                return _FakeStream(msg)

        self.beta = SimpleNamespace(messages=_Messages())


def _msg(stop="end_turn", parsed=None):
    usage = SimpleNamespace(input_tokens=1000, output_tokens=500, cache_read_input_tokens=0,
                            cache_creation_input_tokens=0)
    return SimpleNamespace(stop_reason=stop, parsed_output=parsed, usage=usage, model="claude-opus-5-5",
                           stop_details=SimpleNamespace(category="cyber"))


def test_claude_wrapper_request_shape_and_costing(tmp_path):
    st = Store(tmp_path / "db.sqlite")
    client = _FakeClient(_msg(parsed=QAResult(passed=True, issues=[], fix="none")))
    llm = ClaudeLLM(LLMSettings(), st, client=client)
    out = llm.structured(agent="qa", account_id="p", system="sys", content="hi", schema=QAResult, effort="low")
    assert out.passed
    kw = client.kwargs
    assert kw["model"] == "claude-opus-5-5" and kw["output_format"] is QAResult
    assert kw["output_config"] == {"effort": "low"}
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "thinking" not in kw and "temperature" not in kw
    row = st.one("SELECT * FROM llm_usage")
    assert row["cost_usd"] == pytest.approx(estimate_cost("claude-opus-5-5", {"input_tokens": 1000, "output_tokens": 500}))


def test_claude_wrapper_refusal_and_budget(tmp_path):
    st = Store(tmp_path / "db.sqlite")
    llm = ClaudeLLM(LLMSettings(), st, client=_FakeClient(_msg(stop="refusal")))
    with pytest.raises(LLMRefused):
        llm.structured(agent="a", account_id=None, system="s", content="c", schema=QAResult, effort="low")
    st.record_usage(account_id=None, agent="x", model="m", usage={}, cost=999)
    from clipper.llm import BudgetExceeded
    with pytest.raises(BudgetExceeded):
        llm.structured(agent="a", account_id=None, system="s", content="c", schema=QAResult, effort="low")
