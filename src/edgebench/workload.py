"""Deterministic prompt construction with exact token counts."""

from __future__ import annotations

PLACEHOLDER = "<<<EDGEBENCH_FILLER>>>"

# Original, synthetic filler text (no copyrighted source). Repeated with section
# numbers so long contexts are not a single repeated n-gram.
_PARAGRAPHS = [
    "The night crew recalibrated the north telescope after the dome motor reported a drift of two degrees.",
    "A technician replaced the cooling pump on the spectrograph and logged a stable detector temperature by midnight.",
    "Clouds rolled in from the west, so the team paused observations and used the time to back up the archive drives.",
    "The weather station recorded light wind, falling humidity and a clear sky returning shortly before three in the morning.",
    "An automated script flagged a corrupted image file; the operator re-ran the exposure and verified the new checksum.",
    "Visitors from the regional school toured the control room and asked how the mirror segments are kept aligned.",
    "The power monitor showed a brief voltage dip, but the backup batteries carried the instruments without interruption.",
    "Engineers scheduled a firmware update for the guide camera and wrote a rollback plan in case the update failed.",
]


def filler_text(min_words: int) -> str:
    parts, n, section = [], 0, 1
    while n < min_words:
        for p in _PARAGRAPHS:
            parts.append(f"[{section}] {p}")
            n += len(p.split()) + 1
            section += 1
    return " ".join(parts)


def chat_text(tokenizer, user_content: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_content}], tokenize=False, add_generation_prompt=True)


def encode_chat(tokenizer, user_content: str) -> list[int]:
    """Chat-templated prompt as token ids (template already contains special tokens)."""
    return list(tokenizer.encode(chat_text(tokenizer, user_content), add_special_tokens=False))


def build_context_prompt(tokenizer, target_tokens: int) -> list[int]:
    """A chat prompt of exactly `target_tokens` tokens: template + filler (trimmed) + instruction."""
    content = ("Read the following observatory maintenance log.\n\n" + PLACEHOLDER +
               "\n\nSummarise the main events of the log above in plain prose.")
    pre, post = chat_text(tokenizer, content).split(PLACEHOLDER)
    pre_ids = list(tokenizer.encode(pre, add_special_tokens=False))
    post_ids = list(tokenizer.encode(post, add_special_tokens=False))
    budget = target_tokens - len(pre_ids) - len(post_ids)
    if budget <= 0:
        raise ValueError(f"target {target_tokens} tokens is shorter than the prompt template")
    words = max(budget, 64)
    while True:
        fill = list(tokenizer.encode(filler_text(words), add_special_tokens=False))
        if len(fill) >= budget:
            break
        words *= 2
    return pre_ids + fill[:budget] + post_ids
