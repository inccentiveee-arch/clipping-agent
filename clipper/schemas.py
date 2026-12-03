"""Structured outputs exchanged between agents.

The analyst writes VideoBreakdowns; the strategist turns them (plus our own post
performance) into a Playbook; the producer reads the Playbook and writes
ClipPlans; the editor renders using Playbook.edit_style directly, so what the
analyst learns about editing actually changes the pixels we post.

Fields are all required (no defaults) to keep the JSON schema simple for
structured outputs. Use "" / 0 / [] for "none".
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

HookType = Literal[
    "bold_claim",
    "question",
    "controversy",
    "cold_open_punchline",
    "in_media_res_story",
    "visual_shock",
    "curiosity_gap",
    "relatable_pain",
    "authority_flex",
    "list_or_number",
    "other",
]

CaptionFont = Literal["Poppins Black", "Poppins ExtraBold", "Anton", "Bebas Neue"]


# --------------------------------------------------------------------------- analyst
class StructureBeat(BaseModel):
    start: float
    end: float
    role: Literal["hook", "context", "build", "tension", "payoff", "twist", "cta", "loop", "other"]
    description: str


class TimedNote(BaseModel):
    at_seconds: float
    mechanic: str = Field(description="e.g. open loop, pattern interrupt, reveal, payoff, re-hook")
    note: str


class ObservedCaptions(BaseModel):
    present: bool
    words_per_chunk: int
    letter_case: Literal["upper", "sentence", "lower", "mixed", "none"]
    position: Literal["upper", "center", "lower_third", "bottom", "none"]
    primary_color: str = Field(description="hex like #FFFFFF, or '' if none")
    highlight_color: str = Field(description="hex of the active-word color, or ''")
    animation: Literal["none", "karaoke_highlight", "pop_scale", "word_by_word", "typewriter", "other"]
    font_feel: str
    uses_emojis: bool
    speaker_color_coding: bool = Field(description="Different caption colors per speaker")
    sound_descriptor_captions: bool = Field(description="Non-speech moments captioned like *CRASH FALLS*")


class ObservedEditing(BaseModel):
    layout: Literal["face_crop", "blur_pad", "split_screen", "native_vertical", "screen_recording", "other"]
    cuts_per_minute: float
    zoom_punch_ins: bool
    broll_or_memes: bool
    sound_effects: bool
    background_music: Literal["none", "subtle", "prominent", "unknown"]
    progress_bar: bool
    on_screen_hook_banner: bool
    persistent_headline: bool = Field(description="A text headline that stays on screen the whole clip")
    headline_style: str = Field(description="e.g. 'TikTok white box, black sentence case + emoji, at the seam'; '' if none")
    split_cam_share: float = Field(description="Fraction of frame height used by the top (facecam) panel in split layouts; 0 if not split")
    visual_notes: str
    captions: ObservedCaptions


class VideoBreakdown(BaseModel):
    one_line_summary: str
    topic: str
    content_angle: str
    hook_type: HookType
    spoken_hook: str
    on_screen_hook_text: str
    seconds_until_hook_lands: float
    why_hook_stops_scroll: str
    structure: list[StructureBeat]
    retention_mechanics: list[TimedNote]
    editing: ObservedEditing
    why_it_performed: list[str]
    retention_estimate: Literal["very_high", "high", "medium", "low"]
    retention_reasoning: str
    title_formula: str
    caption_formula: str
    hashtags: list[str]
    replicable_lessons: list[str] = Field(description="Concrete, actionable instructions for our editors")
    avoid: list[str]
    clip_selection_signal: str = Field(
        description="What kind of moment inside a long-form video would produce a clip like this one"
    )


# --------------------------------------------------------------------------- strategist
class CaptionSpec(BaseModel):
    enabled: bool = Field(description="Word-by-word captions on/off (top TJR clips use a headline and no captions)")
    font: CaptionFont
    font_size: int = Field(description="Pixel size on a 1080x1920 canvas; 85-125 is typical")
    words_per_chunk: int = Field(description="1-4 words on screen at once")
    uppercase: bool
    position: Literal["upper", "center", "lower_third"]
    primary_color: str
    highlight_color: str
    outline_color: str
    outline_width: int
    animation: Literal["karaoke_highlight", "pop_scale", "none"]


class EditStyle(BaseModel):
    layout: Literal["auto", "face_crop", "blur_pad", "split", "stack"]
    split_cam_share: float = Field(description="Height share of the facecam panel: split 0.35-0.6; stack 0.2-0.32")
    pad_background: Literal["blur", "black"] = Field(description="Background behind a centered 16:9 frame")
    captions: CaptionSpec
    hook_banner: bool
    hook_banner_seconds: float = Field(description="How long the headline shows; 0 = the whole clip")
    hook_banner_style: Literal["tiktok_box", "plain_white", "black_box", "white_box"]
    hook_banner_emoji: bool = Field(
        default=False,
        description="Draw the headline's emoji into the video. Off by default: only Microsoft/Google emoji can be "
                    "used commercially and viewers read them as 'Android'; the emoji goes in the post title instead.")
    punch_in_zoom: float = Field(description="Zoom factor for emphasis punch-ins; 1.0 disables")
    punch_in_every_seconds: float = Field(description="Fallback rhythm when the clip plan gives no times; 0 = off")
    progress_bar: bool
    progress_bar_color: str


class HookFormula(BaseModel):
    name: str
    template: str
    example: str
    why_it_works: str


class Experiment(BaseModel):
    name: str
    hypothesis: str
    producer_instructions: str
    share_of_clips: float


class Playbook(BaseModel):
    thesis: str = Field(description="What is winning in this niche right now, in 2-4 sentences")
    target_min_seconds: int
    target_max_seconds: int
    hook_formulas: list[HookFormula]
    moments_to_hunt: list[str]
    moments_to_avoid: list[str]
    pacing_rules: list[str]
    structure_template: list[str]
    title_templates: list[str]
    description_templates: list[str]
    hashtags: list[str]
    edit_style: EditStyle
    alt_edit_style: EditStyle
    alt_style_hypothesis: str
    alt_style_share: float = Field(description="Fraction of clips (0-0.5) rendered with alt_edit_style for A/B")
    experiments: list[Experiment]
    learnings_from_our_posts: list[str]
    changes_from_previous: list[str]


# --------------------------------------------------------------------------- producer
class SoundCaption(BaseModel):
    at: float = Field(description="Seconds from the clip start (main segment)")
    text: str = Field(description="Non-speech moment in asterisks, e.g. *SCREAMS*, *CRASH FALLS*, *FORTNITE SKIN*")


class ClipPlan(BaseModel):
    start: float = Field(description="Seconds into the source video")
    end: float
    cold_open_start: float = Field(description="Optional teaser shown first (pulled from inside the clip); 0 if none")
    cold_open_end: float
    hook_formula: str
    on_screen_hook: str = Field(description="Headline text: sentence case, key words in CAPS, may end with one emoji")
    quote_line: str = Field(description="Optional short quote shown under the headline, e.g. I blew all of the accounts; '' for none")
    sound_captions: list[SoundCaption]
    title: str
    description: str
    hashtags: list[str]
    why_it_will_retain: str
    share_trigger: str = Field(default="", description=(
        "Why a viewer would comment, repost or tag a friend: drama to take sides on, someone getting cooked, "
        "a relatable L, a W fans repost, a line people will quote. '' if there is none (the clip is dropped)"))
    predicted_score: int = Field(description="1-10 likelihood this outperforms the page median")
    experiment: str = Field(description="Experiment name from the playbook, or ''")
    punch_in_times: list[float] = Field(description="Emphasis moments, seconds from clip start")


class ClipPlanBatch(BaseModel):
    clips: list[ClipPlan]
    notes: str


# --------------------------------------------------------------------------- QA
class QAResult(BaseModel):
    passed: bool
    issues: list[str]
    fix: Literal["none", "switch_to_blur_pad", "move_captions_up", "move_captions_down", "shrink_captions", "discard"]


def default_edit_style() -> EditStyle:
    """Proven baseline until the strategist has enough data to write a playbook."""
    return EditStyle(
        layout="auto",
        split_cam_share=0.5,
        pad_background="blur",
        captions=CaptionSpec(
            enabled=True,
            font="Poppins Black",
            font_size=104,
            words_per_chunk=2,
            uppercase=True,
            position="center",
            primary_color="#FFFFFF",
            highlight_color="#FFE600",
            outline_color="#000000",
            outline_width=6,
            animation="pop_scale",
        ),
        hook_banner=True,
        hook_banner_seconds=3.0,
        hook_banner_style="white_box",
        punch_in_zoom=1.12,
        punch_in_every_seconds=0,
        progress_bar=False,
        progress_bar_color="#FFE600",
    )


def default_playbook(min_s: int = 20, max_s: int = 60) -> Playbook:
    style = default_edit_style()
    alt = style.model_copy(deep=True)
    alt.captions.animation = "karaoke_highlight"
    alt.captions.words_per_chunk = 3
    alt.captions.position = "lower_third"
    return Playbook(
        thesis="Baseline: strong spoken hook in the first 2 seconds, one idea per clip, payoff before the end.",
        target_min_seconds=min_s,
        target_max_seconds=max_s,
        hook_formulas=[
            HookFormula(
                name="bold_claim",
                template="Open on the most surprising sentence in the segment.",
                example="Nobody tells you this about getting rich.",
                why_it_works="Pattern interrupt plus implied secret.",
            ),
            HookFormula(
                name="cold_open_punchline",
                template="Flash the punchline or reaction first, then rewind to the setup.",
                example="(laughter) ...so here's what happened.",
                why_it_works="Viewer stays to understand the payoff they already saw.",
            ),
        ],
        moments_to_hunt=["Strong opinions", "Stories with a clear payoff", "Specific numbers or results"],
        moments_to_avoid=["Inside jokes needing context", "Ad reads", "Slow intros"],
        pacing_rules=["No dead air over 0.6s", "Hook lands within 2s"],
        structure_template=["Hook", "Context in one line", "Build", "Payoff", "End on a line that loops"],
        title_templates=["{surprising claim}"],
        description_templates=["{one-line tease} #fyp"],
        hashtags=[],
        edit_style=style,
        alt_edit_style=alt,
        alt_style_hypothesis="Three-word lower-third karaoke captions keep faces visible and may retain better.",
        alt_style_share=0.25,
        experiments=[],
        learnings_from_our_posts=[],
        changes_from_previous=[],
    )


# --------------------------------------------------------------------------- researched presets
# From the top-performing Shorts of Lacy's and TJR's own channels and their fan clip pages
# (Nov 2026; details in docs/style-research.md). A page's config picks one with `style_preset`;
# the strategist then evolves it from real results.

def _style(**kw) -> EditStyle:
    base = default_edit_style().model_dump()
    caps = kw.pop("captions", {})
    base.update(kw)
    base["captions"].update(caps)
    return EditStyle.model_validate(base)


def preset_playbook(name: str, min_s: int = 20, max_s: int = 60) -> Playbook:
    pb = default_playbook(min_s, max_s)
    if name == "trading_split":
        # TJR official: facecam on top (~half the frame, tight on his face), chart / P&L / order ticket
        # below, ONE persistent TikTok-style headline on the seam (white box, black text, CAPS on the
        # stakes, one emoji), optional quote line, no word-by-word captions. The reaction face is the hook.
        pb.edit_style = _style(
            layout="split", split_cam_share=0.52, hook_banner=True, hook_banner_seconds=0,
            hook_banner_style="tiktok_box", punch_in_zoom=1.0,
            captions={"enabled": False},
        )
        # Fan-page variant to A/B: same headline + single-word captions.
        pb.alt_edit_style = _style(
            layout="split", split_cam_share=0.5, hook_banner=True, hook_banner_seconds=0,
            hook_banner_style="tiktok_box", punch_in_zoom=1.08,
            captions={"enabled": True, "font": "Anton", "font_size": 92, "words_per_chunk": 1,
                      "uppercase": True, "position": "lower_third", "animation": "none", "outline_width": 5},
        )
        pb.alt_style_hypothesis = "Adding single-word captions under the chart may lift retention for viewers watching muted."
        pb.thesis = ("Top TJR clips are live-trading stakes moments: a big number or a risky move (fullporting CPI, $1M into "
                     "NVIDIA earnings) plus his genuine reaction face. The headline states the stakes; the chart proves it.")
        pb.hook_formulas = [
            HookFormula(name="stakes_number", template="TJR <did risky thing> with <big number> on <event> + emoji",
                        example="TJR puts 1 MILLION dollars into NVIDIA earnings 😳",
                        why_it_works="Concrete stakes + suspense about the outcome; the chart pays it off."),
            HookFormula(name="blew_it_quote", template="Short headline of the disaster + his own quote underneath",
                        example="TJR FULLPORTED CPI 😭 / \"I blew all of the accounts\"",
                        why_it_works="Loss stories travel; the quote adds his voice before the viewer hears it."),
            HookFormula(name="reaction_to_news", template="#1 daytrader reaction when he saw <surprising thing>",
                        example="#1 daytrader reaction when he saw TRADING was in GTA 6 😳",
                        why_it_works="Authority + a relatable trending topic + reaction face."),
        ]
        pb.moments_to_hunt = ["Entering or exiting a big position live", "Big win or big loss reveal with his reaction",
                              "Market-moving news hitting during the stream (CPI, FOMC, earnings)",
                              "Lifestyle flexes and purchases (cars, height jokes) - perform on his main channel",
                              "Blunt lessons or hot takes about trading discipline"]
        pb.moments_to_avoid = ["Long chart explanations with no stakes", "Anything that portrays him negatively",
                               "Course/ad pitches"]
        pb.title_templates = ["Crazy", "Can't believe it", "{2-4 word reaction}"]
        pb.description_templates = ["{headline} #TJR #tjrtrades #daytrading"]
    elif name == "irl_streamer":
        # Lacy official: native vertical IRL footage or a full-frame crop of the room cam; split (room cam
        # top, screen content bottom) for reactions. ONE word at a time, tall condensed caps, white with a
        # thin outline, mid-frame; *SOUND DESCRIPTORS* for non-speech moments; no headline banner (the post
        # title carries the hook).
        # Main look (Dec 2026 practice-clip feedback: cam was too big, plain headline didn't pop):
        # stack layout = bold TikTok-box headline with a yellow-highlighted key phrase and 3D emoji on top,
        # a short full-width cam (~26%), the full-width game/content under it; 2-word Poppins captions with a
        # yellow active word and pop, big yellow numbers, slow push-in plus punch-ins.
        pb.edit_style = _style(
            layout="stack", split_cam_share=0.26, hook_banner=True, hook_banner_seconds=0,
            hook_banner_style="tiktok_box", punch_in_zoom=1.07,
            captions={"enabled": True, "font": "Poppins Black", "font_size": 104, "words_per_chunk": 2,
                      "uppercase": True, "position": "center", "primary_color": "#FFFFFF",
                      "highlight_color": "#FFD600", "outline_width": 7, "animation": "pop_scale"},
        )
        # Lacy's own channel look, kept as the A/B challenger: raw layout, ONE word at a time in tall
        # condensed caps (single words ~35-45% of frame width), no headline - the title carries the hook.
        pb.alt_edit_style = _style(
            layout="auto", split_cam_share=0.48, hook_banner=False, punch_in_zoom=1.06,
            captions={"enabled": True, "font": "Anton", "font_size": 180, "words_per_chunk": 1, "uppercase": True,
                      "position": "center", "primary_color": "#FFFFFF", "highlight_color": "#FFFFFF",
                      "outline_width": 6, "animation": "none"},
        )
        pb.alt_style_hypothesis = "Lacy's own raw one-word-caption look may feel more authentic to his core fans."
        pb.thesis = ("Top Lacy clips are personal storylines and IRL moments with his friends (Marlon, Adapt, the CORE crew): "
                     "big purchases, pranks, crashouts, award/event moments. Titles name the conflict in caps "
                     "('Lacy Had to FIRE His Cameraman'), the edit stays raw and fast with one-word captions.")
        pb.hook_formulas = [
            HookFormula(name="caps_conflict_title", template="Lacy <did dramatic thing> with one word in CAPS",
                        example="Lacy Had to FIRE His Cameraman", why_it_works="Clear conflict + curiosity about why."),
            HookFormula(name="everyone_but_lacy", template="EVERYBODY <gets X> But Lacy",
                        example="EVERYBODY Getting a Fortnite Skin But Lacy", why_it_works="Underdog/FOMO framing."),
            HookFormula(name="cold_open_reaction", template="Open on the scream/laugh, then rewind to the setup",
                        example="*CRASH FALLS* ... READY? HE CRASHED!", why_it_works="Peak emotion first."),
        ]
        pb.moments_to_hunt = ["Friends roasting or pranking each other", "Big purchases and reveals",
                              "Crashouts and rage", "Reactions to news/drops about him (skins, awards)",
                              "IRL chaos with a clear payoff"]
        pb.moments_to_avoid = ["Long gameplay with no reaction", "Moments where Lacy isn't the focus"]
        pb.title_templates = ["Lacy {Did Something} {CAPS word}", "EVERYBODY {X} But Lacy"]
        pb.description_templates = ["{title} Lacy #LACY"]
    return pb


def upgrade_playbook(data: dict) -> Playbook:
    """Fill fields added after a playbook was saved, so older playbooks keep loading."""
    base = default_playbook().model_dump()

    def merge(dst: dict, defaults: dict) -> dict:
        for k, v in defaults.items():
            if k not in dst:
                dst[k] = v
            elif isinstance(v, dict) and isinstance(dst[k], dict):
                merge(dst[k], v)
        return dst

    for key in ("edit_style", "alt_edit_style"):
        if key in data:
            merge(data[key], base["edit_style"])
    return Playbook.model_validate(merge(data, base))
