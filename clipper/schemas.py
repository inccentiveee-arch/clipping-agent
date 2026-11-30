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


class ObservedEditing(BaseModel):
    layout: Literal["face_crop", "blur_pad", "split_screen", "native_vertical", "screen_recording", "other"]
    cuts_per_minute: float
    zoom_punch_ins: bool
    broll_or_memes: bool
    sound_effects: bool
    background_music: Literal["none", "subtle", "prominent", "unknown"]
    progress_bar: bool
    on_screen_hook_banner: bool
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
    layout: Literal["auto", "face_crop", "blur_pad", "split"]
    captions: CaptionSpec
    hook_banner: bool
    hook_banner_seconds: float
    hook_banner_style: Literal["white_box", "black_box", "outline"]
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
class ClipPlan(BaseModel):
    start: float = Field(description="Seconds into the source video")
    end: float
    cold_open_start: float = Field(description="Optional teaser shown first (pulled from inside the clip); 0 if none")
    cold_open_end: float
    hook_formula: str
    on_screen_hook: str = Field(description="Hook banner text, max ~8 words")
    title: str
    description: str
    hashtags: list[str]
    why_it_will_retain: str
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
        captions=CaptionSpec(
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
