"""Offline end-to-end: two pages run the whole pipeline in parallel (Claude faked, no network)."""

from __future__ import annotations

from pathlib import Path

from clipper.agents.publisher import Publisher
from clipper.media.probe import probe
from clipper.orchestrator import Team
from clipper.store import Store

from .conftest import FakeLLM


def test_two_pages_end_to_end(config, tmp_path):
    llm = FakeLLM()
    team = Team(config, store=Store(tmp_path / "data" / "clipper.db"), llm=llm)

    results = team.daily()
    assert set(results) == {"page-a", "page-b"}
    for aid, summary in results.items():
        assert not isinstance(summary, BaseException), summary
        assert summary["produce"] == 2, summary  # third plan overlapped and was rejected
        assert summary["render"] == 2, summary
        assert summary["schedule"] >= 1, summary

    st = team.ctx.store
    for aid in ("page-a", "page-b"):
        clips = st.q("SELECT * FROM clips WHERE account_id=?", aid)
        assert len(clips) == 2
        for c in clips:
            assert c["status"] in ("rendered", "scheduled")
            info = probe(Path(c["render_path"]))
            assert (info.width, info.height) == (1080, 1920)
            assert info.has_audio
        # The clip with a cold open is longer than its main segment.
        durations = sorted(probe(Path(c["render_path"])).duration for c in clips)
        assert 23 < durations[0] < 26 and 26 < durations[1] < 29, durations

    # Each scheduled slot posts to every platform of that page.
    posts = st.q("SELECT * FROM posts")
    assert posts and all(p["platform"] in ("tiktok", "youtube") for p in posts)

    # Make everything due and post (dry run -> export).
    st.x("UPDATE posts SET scheduled_for='2000-01-01T00:00:00+00:00'")
    posted = Publisher(team.ctx).post_due()
    assert posted == len(posts)
    assert all(r["status"] == "exported" for r in st.q("SELECT status FROM posts"))
    exports = list((tmp_path / "data" / "exports").rglob("*.mp4"))
    captions = list((tmp_path / "data" / "exports").rglob("*.txt"))
    assert len(exports) == len(posts) and len(captions) == len(posts)
    txt = captions[0].read_text()
    assert "#money" in txt and "##" not in txt

    # Agents that ran, per page.
    agents = {(a, p) for a, p in llm.calls}
    assert ("producer", "page-a") in agents and ("producer", "page-b") in agents
    assert ("qa", "page-a") in agents

    # A second daily run must not double-book slots.
    before = st.one("SELECT COUNT(*) n FROM posts")["n"]
    team.daily()
    assert st.one("SELECT COUNT(*) n FROM posts WHERE status='scheduled' AND scheduled_for='2000-01-01T00:00:00+00:00'")["n"] == 0
    assert st.one("SELECT COUNT(*) n FROM posts")["n"] >= before
