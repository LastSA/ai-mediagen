"""Selected lesson 2.4 cells, adapted into functions. See course/LICENSE and README."""
from pathlib import Path

from pydantic_ai import Agent

FIXTURES = Path(__file__).resolve().parent / "fixtures"

brief = """
Idea: Emma's Christmas card. Emma, 7, wished for a telescope: the telescope on snow under
a starry night sky, with a small decorated Christmas tree and wrapped presents,
in a whimsical children's-book style

Must show: the telescope, snow on the ground, the night sky with stars
Must not show: people or faces, readable text or letters, logos or brand names

""".strip()

from typing import Literal

from pydantic import BaseModel, model_validator


class Review(BaseModel):
    verdict: Literal["PASS", "RETRY"]
    problems: list[str]
    fix: str

    @model_validator(mode="after")
    def retry_says_what_to_change(self):
        if self.verdict == "RETRY" and not (self.problems and self.fix.strip()):
            raise ValueError("A RETRY needs at least one problem and a fix for the prompt.")
        return self

from pydantic_ai import BinaryContent


def image_content(path: Path) -> BinaryContent:
    return BinaryContent(data=path.read_bytes(), media_type=f"image/{path.suffix[1:]}")


async def judge(agent: Agent, image: Path, **kwargs):
    """One judge call on one image. Returns the run: .output is the Review."""
    return await agent.run(["Review this image.", image_content(image)], **kwargs)

CASES = {  # image -> its reference verdict
    "02-first-image.png": "PASS",  # 1.2: the telescope on snow under the stars
    "2b_gift_under_stars.webp": "RETRY",  # 1.1: everything the brief asks for, and Emma
    "h100_k01_illustration.png": "RETRY",  # 1.4: a signature in the bottom-right corner
}

from dataclasses import dataclass, field

# The replay: what a recorded run returned, in this order
KEYFRAME_BATCHES = [
    ["2b_gift_under_stars.webp", "h100_k01_illustration.png"],  # a person; a signature
    ["02-first-image.png"],  # meets the brief
]
CLIP = "h100_k01_clip.mp4"  # 1.4's clip


@dataclass
class Card:
    max_options: int = 4  # prompts per keyframe batch
    max_batches: int = 2  # new keyframe batches per card
    batches: dict[tuple, list[str]] = field(default_factory=dict)  # prompts -> the batch's images
    reviews: dict[str, Review] = field(default_factory=dict)  # image -> its saved Review
    clips: list[str] | None = None  # the video, once generate_video made it

    def options(self) -> list[str]:
        return [name for batch in self.batches.values() for name in batch]

from pydantic_ai import ModelRetry, RunContext


def generate_keyframe_options(ctx: RunContext[Card], prompts: list[str]) -> list[str] | str:
    """
    Generate one image per prompt as keyframe options for the card, and return their file names.
    Send different prompts for the same brief, then check each image with review_image.
    """
    card = ctx.deps
    if not 1 <= len(prompts) <= card.max_options:
        raise ModelRetry(f"Send between 1 and {card.max_options} prompts.")
    key = tuple(prompts)
    if key in card.batches:  # the same prompts again: the same images, and the batch counts once
        return card.batches[key]
    if len(card.batches) >= card.max_batches:
        return "Stop: no keyframe batches left. Make the video from a keyframe that got PASS, or tell the user none did."
    # A real tool starts a GPU Job here, as in 2.3. The replay returns the next recorded batch
    card.batches[key] = KEYFRAME_BATCHES[len(card.batches) % len(KEYFRAME_BATCHES)]
    return card.batches[key]

def gate(card: Card, keyframe: str) -> str | None:
    """Why this keyframe can't become the card's video, or None if it can."""
    if card.clips is not None:
        return "This card already has its video. Tell the user its name and stop."
    if keyframe not in card.options():
        return f"{keyframe} isn't one of this card's keyframe options."
    review = card.reviews.get(keyframe)
    if review is None:
        return f"{keyframe} hasn't been reviewed. Check it with review_image first."
    if review.verdict != "PASS":
        return (
            f"{keyframe} got RETRY: {'; '.join(review.problems)}. Fix for the prompt: {review.fix}"
        )
    return None

def generate_video(ctx: RunContext[Card], prompt: str, keyframe: str) -> str:
    """
    Make a 5-second clip from a keyframe that got PASS from review_image, and return the clip's name.
    The prompt says what moves in the clip.
    """
    card = ctx.deps
    refusal = gate(card, keyframe)
    if refusal:
        raise ModelRetry(refusal)
    # A real tool starts a GPU Job here. The replay returns the recorded clip
    card.clips = [CLIP]
    return CLIP

def build_judge(model, short=False):
    target = brief.replace(", readable text or letters, logos or brand names", "") if short else brief
    IMAGE_JUDGE = 'You review keyframes for an animated Christmas card. Compare the image with the brief:\n\n{brief}\n\nPASS only if everything in "Must show" is clearly visible and nothing\nfrom "Must not show" is in the image. Otherwise RETRY: list the problems\nand say how to change the image prompt to fix them.'.format(brief=target)
    return Agent(model=model, name="image_judge", output_type=Review, instructions=IMAGE_JUDGE)

media_instructions = """
You make an animated Christmas card from the brief the user gives you.

1. Write 4 different prompts for the keyframe and generate them with one call
   to generate_keyframe_options.
2. Check every option with review_image.
3. If no option got PASS, call generate_keyframe_options once more, with prompts
   changed by the reviews' fix, and check the new options with review_image.
4. If an option got PASS, call generate_video once, with that keyframe and a prompt
   that says what moves: a slow camera drift, softly falling snow, twinkling lights.
   No people, no faces, no text.
5. Tell the user the clip's name and which keyframe passed. Nobody reviewed the clip
   itself, so don't say the clip is good.
6. If no option got PASS, tell the user why there is no video.
""".strip()

def build_media(model, image_judge, judge=judge):
    async def review_image(ctx: RunContext[Card], image: str) -> Review:
        """
        Check a keyframe option against the brief before making a video from it.
        Pass one of the file names generate_keyframe_options returned.
        Returns PASS, or RETRY with the problems and a fix for the prompt.
        """
        card = ctx.deps
        if image not in card.options():
            raise ModelRetry("Pass one of the file names generate_keyframe_options returned.")
        if image not in card.reviews:  # one review per image: asking again is no second vote
            card.reviews[image] = (await judge(image_judge, FIXTURES / image, usage=ctx.usage)).output
        return card.reviews[image]
    return Agent(
        name="media_agent", model=model, deps_type=Card,
        tools=[generate_keyframe_options, review_image, generate_video],
        instructions=media_instructions,
    )
