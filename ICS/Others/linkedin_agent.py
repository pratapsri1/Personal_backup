"""
LinkedIn post agent (LangGraph).

Flow:
    idea -> writer -> compatibility check -> reviewer
                ^                               |
                |_____ revise (if problems) ____|
                                                v
                                    finalize (print + save)

Install:
    pip install langgraph langchain-anthropic langchain-core pydantic

Run:
    export ANTHROPIC_API_KEY="your-key"
    python linkedin_agent.py
"""

import re
from typing import List, TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

# ---------------------------------------------------------------
# Settings. LinkedIn's rules and best practices can change, so
# adjust these values if the platform changes.
# ---------------------------------------------------------------
MODEL = "claude-sonnet-5-5"
MAX_CHARS = 3000          # LinkedIn post length limit
HOOK_MAX_CHARS = 140      # first line should be short; feed cuts text after a few lines
MIN_HASHTAGS, MAX_HASHTAGS = 3, 5
MAX_EMOJIS = 5
MAX_PARAGRAPH_CHARS = 350
MIN_PARAGRAPHS = 4
PASS_SCORE = 8            # reviewer score (1-10) needed to approve
MAX_REVISIONS = 2         # extra rewrites allowed after the first draft
FOLD_PREVIEW_CHARS = 210  # roughly what shows before "see more" (varies by device)

writer_llm = ChatAnthropic(model=MODEL, temperature=0.7)
reviewer_llm = ChatAnthropic(model=MODEL, temperature=0)


# ---------------------------------------------------------------
# 1. State shared by all nodes
# ---------------------------------------------------------------
class PostState(TypedDict, total=False):
    idea: str
    audience: str
    tone: str
    draft: str
    compat_issues: List[str]
    review_issues: List[str]
    review_score: int
    approved: bool
    revisions: int
    final_post: str


# ---------------------------------------------------------------
# 2. Helpers
# ---------------------------------------------------------------
def to_text(content) -> str:
    """Model output can be a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") if isinstance(block, dict) else str(block)
        for block in content
    )


def clean_output(text: str) -> str:
    """Remove code fences if the model wrapped the post in them."""
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*\n", "", text)
    text = re.sub(r"\n```$", "", text)
    return text.strip()


EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")


def check_compatibility(post: str) -> List[str]:
    """Deterministic checks against LinkedIn formatting. Plain Python, no model."""
    issues = []
    stripped = post.strip()

    if len(stripped) > MAX_CHARS:
        issues.append(
            f"Post is {len(stripped)} characters; LinkedIn allows {MAX_CHARS}. Shorten it."
        )

    first_line = stripped.split("\n")[0]
    if len(first_line) > HOOK_MAX_CHARS:
        issues.append(
            f"Hook (first line) is {len(first_line)} characters; keep it under {HOOK_MAX_CHARS} "
            "so it is not cut off in the feed."
        )

    if re.search(r"\*\*|__|^#{1,6}\s|```|^\s*[-*]\s", stripped, re.M):
        issues.append(
            "Contains markdown (bold, headers, code or '-'/'*' bullets). LinkedIn does not "
            "render markdown; use plain text and line breaks. Use '•' or '→' for lists."
        )

    hashtags = re.findall(r"#\w+", stripped)
    if not (MIN_HASHTAGS <= len(hashtags) <= MAX_HASHTAGS):
        issues.append(
            f"Has {len(hashtags)} hashtags; use {MIN_HASHTAGS}-{MAX_HASHTAGS}, placed at the end."
        )
    elif hashtags and not re.search(r"#\w+", stripped.split("\n")[-1]):
        issues.append("Hashtags should be on the last line of the post.")

    if len(EMOJI_RE.findall(stripped)) > MAX_EMOJIS:
        issues.append(f"More than {MAX_EMOJIS} emojis; reduce them to look professional.")

    if re.search(r"https?://", stripped):
        issues.append(
            "Contains a link in the body. Links can reduce reach; mention 'link in comments' instead."
        )

    paragraphs = [p for p in re.split(r"\n\s*\n", stripped) if p.strip()]
    if len(paragraphs) < MIN_PARAGRAPHS:
        issues.append(
            f"Only {len(paragraphs)} paragraph(s); use short paragraphs separated by blank lines "
            "for readability."
        )
    if any(len(p) > MAX_PARAGRAPH_CHARS for p in paragraphs):
        issues.append(
            f"A paragraph exceeds {MAX_PARAGRAPH_CHARS} characters; split it into shorter ones."
        )

    if "?" not in stripped:
        issues.append("No question or call to action to invite comments. Add one near the end.")

    return issues


class Review(BaseModel):
    score: int = Field(ge=1, le=10, description="Overall quality from 1 (poor) to 10 (excellent)")
    approved: bool = Field(description="True only if the post is ready to publish as is")
    issues: List[str] = Field(
        description="Specific, actionable problems to fix. Empty list if none."
    )


structured_reviewer = reviewer_llm.with_structured_output(Review)

WRITER_SYSTEM = """You are an expert LinkedIn ghostwriter.

Write posts that follow these rules:
- Plain text only. No markdown: no **bold**, no # headers, no code blocks, no '-' or '*' bullets.
  If a list helps, use the characters '•' or '→'.
- Line 1 is a strong hook under 120 characters that makes people click 'see more'.
- Short paragraphs of 1-3 sentences, separated by a blank line.
- 150-250 words, well under 3000 characters.
- At most 3 emojis, used sparingly.
- Concrete and specific; one clear idea. Share a lesson, example or insight.
- Do NOT invent statistics, quotes, clients or personal experiences that the idea does not provide.
  If a detail is missing, write around it instead of making it up.
- End with one genuine question or call to action.
- Put 3-5 relevant hashtags on the final line.
- No links in the body.

Return ONLY the post text. No title, no explanation, no quotation marks around it."""

REVIEWER_SYSTEM = """You are a strict LinkedIn content editor. Judge the post on:
1. Hook strength: would it stop the scroll?
2. Clarity: one clear idea, easy to scan.
3. Fit with the requested audience and tone.
4. Authenticity: no clichés, no buzzword filler, no invented facts or statistics.
5. Value to the reader and a natural call to action.

Be specific in 'issues': say what is wrong and how to fix it. Approve only if it is
publishable as is. Do not nitpick formatting that is already correct."""


# ---------------------------------------------------------------
# 3. Nodes
# ---------------------------------------------------------------
def writer_node(state: PostState):
    """INFERENCE: write the first draft, or revise using feedback."""
    n = state.get("revisions", 0)

    if n == 0:
        prompt = (
            f"Write a LinkedIn post.\n\nIdea: {state['idea']}\n"
            f"Target audience: {state['audience']}\nTone: {state['tone']}"
        )
        print("[writer] writing first draft...")
    else:
        feedback = "\n".join(
            f"- {issue}" for issue in state["compat_issues"] + state["review_issues"]
        )
        prompt = (
            f"Revise this LinkedIn post.\n\nOriginal idea: {state['idea']}\n"
            f"Target audience: {state['audience']}\nTone: {state['tone']}\n\n"
            f"Current draft:\n{state['draft']}\n\n"
            f"Fix these problems:\n{feedback}\n\n"
            "Keep what already works. Return only the revised post."
        )
        print(f"[writer] revising (revision {n})...")

    response = writer_llm.invoke([SystemMessage(content=WRITER_SYSTEM), HumanMessage(content=prompt)])
    return {"draft": clean_output(to_text(response.content)), "revisions": n + 1}


def compat_node(state: PostState):
    """No model call: rule-based LinkedIn compatibility check."""
    issues = check_compatibility(state["draft"])
    print(f"[compat] {len(issues)} issue(s) found")
    return {"compat_issues": issues}


def reviewer_node(state: PostState):
    """INFERENCE: editor-style review with structured output."""
    prompt = (
        f"Audience: {state['audience']}\nTone requested: {state['tone']}\n"
        f"Original idea: {state['idea']}\n\nPost to review:\n{state['draft']}"
    )
    result = structured_reviewer.invoke(
        [SystemMessage(content=REVIEWER_SYSTEM), HumanMessage(content=prompt)]
    )
    approved = result.approved and result.score >= PASS_SCORE and not state["compat_issues"]
    print(f"[reviewer] score {result.score}/10, approved={approved}")
    return {
        "review_score": result.score,
        "review_issues": result.issues,
        "approved": approved,
    }


def finalize_node(state: PostState):
    """Save the final post to a file."""
    post = state["draft"].strip()
    with open("linkedin_post.txt", "w", encoding="utf-8") as f:
        f.write(post + "\n")
    return {"final_post": post}


def route_after_review(state: PostState) -> str:
    if state["approved"]:
        return "finalize"
    if state["revisions"] > MAX_REVISIONS:  # out of revision attempts
        return "finalize"
    return "writer"


# ---------------------------------------------------------------
# 4. Build the graph
# ---------------------------------------------------------------
builder = StateGraph(PostState)
builder.add_node("writer", writer_node)
builder.add_node("compat", compat_node)
builder.add_node("reviewer", reviewer_node)
builder.add_node("finalize", finalize_node)

builder.add_edge(START, "writer")
builder.add_edge("writer", "compat")
builder.add_edge("compat", "reviewer")
builder.add_conditional_edges(
    "reviewer", route_after_review, {"writer": "writer", "finalize": "finalize"}
)
builder.add_edge("finalize", END)

graph = builder.compile()


# ---------------------------------------------------------------
# 5. Run it
# ---------------------------------------------------------------
def show_result(state: PostState):
    post = state["final_post"]
    hashtags = re.findall(r"#\w+", post)
    bar = "=" * 60

    print(f"\n{bar}\nLINKEDIN POST (ready to copy)\n{bar}\n")
    print(post)
    print(f"\n{bar}")
    print(
        f"Characters: {len(post)}/{MAX_CHARS} | Hashtags: {len(hashtags)} | "
        f"Drafts: {state['revisions']} | Reviewer score: {state['review_score']}/10"
    )
    print(f"\nVisible before 'see more' (approx.):\n{post[:FOLD_PREVIEW_CHARS]}...")

    remaining = state["compat_issues"] + state["review_issues"]
    if state["approved"]:
        print("\nStatus: APPROVED. Saved to linkedin_post.txt")
    else:
        print("\nStatus: NOT fully approved after the maximum revisions. Saved to linkedin_post.txt")
        print("Remaining points to check by hand:")
        for issue in remaining:
            print(f"  - {issue}")


def main():
    print("LinkedIn post agent\n")
    idea = input("Your idea: ").strip()
    if not idea:
        print("An idea is required.")
        return
    audience = input("Target audience [professionals in my field]: ").strip() or "professionals in my field"
    tone = input("Tone [professional but conversational]: ").strip() or "professional but conversational"

    print()
    result = graph.invoke(
        {"idea": idea, "audience": audience, "tone": tone, "revisions": 0},
        config={"recursion_limit": 30},
    )
    show_result(result)


if __name__ == "__main__":
    main()
