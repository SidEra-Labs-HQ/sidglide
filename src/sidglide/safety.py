"""Decide whether an action can run straight away, needs the user's OK, or must not run.

These are rules, not a guarantee. They catch the common ways an agent does something you can't undo: sending,
posting, buying, paying, deleting, or typing a secret. The model is also asked to flag such steps itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sidglide.actions import Action

OK, CONFIRM, BLOCK = "ok", "confirm", "block"

# Words in the model's stated intent that mean the step is hard to undo or reaches other people.
_RISKY_INTENT = re.compile(
    r"\b(send|sending|sent|submit|submitting|post|posting|publish|tweet|reply|forward|share|"
    r"delete|deleting|remove|removing|erase|wipe|empty (?:the )?(?:trash|recycle bin)|permanently|uninstall|format|"
    r"buy|buying|purchase|checkout|check out|pay|payment|place (?:the )?order|order now|subscribe|transfer|"
    r"confirm|sign out|log out|accept)\b",
    re.IGNORECASE,
)

# Key presses that commonly send or permanently delete.
_RISKY_COMBOS = {
    ("shift", "delete"): "Shift+Delete deletes permanently",
    ("ctrl", "enter"): "Ctrl+Enter sends in many mail and chat apps",
    ("alt", "s"): "Alt+S sends in Outlook",
    ("ctrl", "shift", "delete"): "Ctrl+Shift+Delete clears browser data",
    ("alt", "f4"): "Alt+F4 closes the app and may lose unsaved work",
}

# Typed text that would wreck things if run in a terminal.
_DANGEROUS_COMMAND = re.compile(
    r"(\brm\s+-[a-z]*r[a-z]*f|\brm\s+-[a-z]*f[a-z]*r|\bdel\s+/[sq]|\brd\s+/s|\brmdir\s+/s|remove-item\b.*-recurse|"
    r"\bformat\s+[a-z]:|\bmkfs\b|\bdd\s+if=|\bshutdown\b|\breg\s+delete\b|\bdiskpart\b|"
    r"\bgit\s+push\b.*--force|\bgit\s+reset\s+--hard|\bdrop\s+(table|database)\b|"
    r"invoke-webrequest.*\|\s*iex|curl[^|]*\|\s*(ba)?sh)",
    re.IGNORECASE,
)

# Secrets the agent must never type for you.
_SECRET_PATTERNS = [
    (re.compile(r"nvapi-[A-Za-z0-9_\-]{20,}"), "an NVIDIA API key"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"), "a Google API key"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"), "an API key"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"), "a GitHub token"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "an AWS access key"),
    (re.compile(r"\bxox[abpr]-[A-Za-z0-9\-]{10,}"), "a Slack token"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "a private key"),
]
_CARD_CANDIDATE = re.compile(r"(?:\d[ -]?){13,19}")


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def looks_like_card_number(text: str) -> bool:
    for m in _CARD_CANDIDATE.finditer(text):
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn_ok(digits) and len(set(digits)) > 1:
            return True
    return False


def find_secret(text: str) -> str | None:
    for pattern, label in _SECRET_PATTERNS:
        if pattern.search(text):
            return label
    if looks_like_card_number(text):
        return "a payment card number"
    return None


@dataclass(frozen=True)
class Verdict:
    level: str  # ok | confirm | block
    reason: str = ""


def assess(action: Action, intent: str = "") -> Verdict:
    """Judge one action. `intent` is the model's stated thought for this step."""
    if action.type == "type" and action.text:
        secret = find_secret(action.text)
        if secret:
            return Verdict(BLOCK, f"SidGlide never types {secret}. Please type it yourself.")
        if _DANGEROUS_COMMAND.search(action.text):
            return Verdict(CONFIRM, "this text looks like a destructive command")

    if action.sensitive:
        return Verdict(CONFIRM, "the model marked this step as sensitive")

    if action.type == "key":
        combo = tuple(sorted(action.keys, key=lambda k: (k not in ("ctrl", "shift", "alt", "win"), k)))
        for risky, why in _RISKY_COMBOS.items():
            if tuple(sorted(risky, key=lambda k: (k not in ("ctrl", "shift", "alt", "win"), k))) == combo:
                return Verdict(CONFIRM, why)

    acts_on_screen = action.type in ("click", "double_click", "key") or (
        action.type == "type" and (action.text or "").endswith("\n")
    )
    if acts_on_screen and intent:
        m = _RISKY_INTENT.search(intent)
        if m:
            return Verdict(CONFIRM, f"the step mentions '{m.group(0).lower()}'")
    return Verdict(OK)
