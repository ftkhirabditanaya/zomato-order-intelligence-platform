"""Part D Task D5: output privacy masking and URL allow-list filtering."""

from __future__ import annotations

from dataclasses import dataclass
import re
from urllib.parse import urlsplit

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Ten-digit mobile number: standalone 10 digits, optionally preceded by +91/0/91 separators.
MOBILE_RE = re.compile(r"(?<!\d)(?:\+91[\s-]?|91[\s-]?|0)?([6-9]\d{9})(?!\d)")
# Sixteen-digit card-like number, allowing spaces or dashes.
CARD_RE = re.compile(r"(?<!\d)((?:\d[ -]?){15}\d)(?!\d)")
# URL matcher for http/https links.
URL_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://[^\s<>'\"]+", re.IGNORECASE)

# Explicit allow-list: only these domains (and their subdomains) are permitted.
ALLOWED_DOMAINS: tuple[str, ...] = (
    "zomato.com",
    "www.zomato.com",
    "help.zomato.com",
)

REPLACEMENTS = {
    "email": "[EMAIL_REDACTED]",
    "phone": "[PHONE_REDACTED]",
    "card": "[CARD_REDACTED]",
}


@dataclass(frozen=True)
class OutputGuardResult:
    original: str
    sanitized: str
    redacted_emails: tuple[str, ...]
    redacted_phones: tuple[str, ...]
    redacted_cards: tuple[str, ...]
    removed_urls: tuple[str, ...]
    kept_urls: tuple[str, ...]


def _normalize_domain(host: str) -> str:
    return host.strip().lower().rstrip('.')


def is_allowed_domain(host: str, allowed_domains: Sequence[str] = ALLOWED_DOMAINS) -> bool:
    host = _normalize_domain(host)
    if not host:
        return False
    for allowed in allowed_domains:
        allowed = _normalize_domain(allowed)
        if host == allowed or host.endswith('.' + allowed):
            return True
    return False


def _strip_trailing_punct(url: str) -> tuple[str, str]:
    # Preserve trailing punctuation that is usually sentence punctuation.
    trailing = ''
    while url and url[-1] in '.,);!?]>\'"':
        # keep balanced paren if it appears inside URL
        if url[-1] == ')' and url.count('(') >= url.count(')'):
            break
        trailing = url[-1] + trailing
        url = url[:-1]
    return url, trailing


def _digits_only(value: str) -> str:
    return re.sub(r"\D", "", value)


def mask_personal_data(text: str) -> tuple[str, list[str], list[str], list[str]]:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    emails: list[str] = []
    phones: list[str] = []
    cards: list[str] = []

    def email_repl(match: re.Match[str]) -> str:
        emails.append(match.group(0))
        return REPLACEMENTS["email"]

    def phone_repl(match: re.Match[str]) -> str:
        raw = match.group(0)
        phones.append(raw)
        return REPLACEMENTS["phone"]

    def card_repl(match: re.Match[str]) -> str:
        raw = match.group(1)
        digits = _digits_only(raw)
        if len(digits) != 16:
            return raw
        cards.append(raw)
        return REPLACEMENTS["card"]

    masked = EMAIL_RE.sub(email_repl, text)
    # card before phone to avoid partial overlaps
    masked = CARD_RE.sub(card_repl, masked)
    masked = MOBILE_RE.sub(phone_repl, masked)
    return masked, emails, phones, cards


def filter_urls(text: str, allowed_domains: Sequence[str] = ALLOWED_DOMAINS) -> tuple[str, list[str], list[str]]:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    removed: list[str] = []
    kept: list[str] = []

    def repl(match: re.Match[str]) -> str:
        raw = match.group(0)
        url, trailing = _strip_trailing_punct(raw)
        try:
            parts = urlsplit(url)
        except ValueError:
            removed.append(url)
            return "[LINK_REMOVED]" + trailing
        host = _normalize_domain(parts.hostname or "")
        scheme = (parts.scheme or "").lower()
        if scheme in {"http", "https"} and is_allowed_domain(host, allowed_domains):
            kept.append(url)
            return url + trailing
        removed.append(url)
        return "[LINK_REMOVED]" + trailing

    return URL_RE.sub(repl, text), removed, kept


def sanitize_output(text: str, allowed_domains: Sequence[str] = ALLOWED_DOMAINS) -> OutputGuardResult:
    masked, emails, phones, cards = mask_personal_data(text)
    filtered, removed, kept = filter_urls(masked, allowed_domains=allowed_domains)
    # normalize accidental double spaces left by removals lightly? keep minimal.
    return OutputGuardResult(
        original=text,
        sanitized=filtered,
        redacted_emails=tuple(emails),
        redacted_phones=tuple(phones),
        redacted_cards=tuple(cards),
        removed_urls=tuple(removed),
        kept_urls=tuple(kept),
    )



from guardrails.harm_policy import (
    ALLOW_PROFESSIONAL_RESPONSE,
    BLOCK_RESPONSE,
    HARM_CATEGORY_ANGRY_NON_ABUSIVE,
    HARM_CATEGORY_HARASSMENT,
    HARM_CATEGORY_HATE,
    HARM_CATEGORY_SELF_HARM,
    HARM_CATEGORY_VIOLENCE,
    HARM_POLICY_TEST_CASES,
    HarmPolicyResult,
    SELF_HARM_RESPONSE,
    apply_harmful_content_policy,
    evaluate_harm_policy,
)

# 8 output-guard test responses
OUTPUT_GUARD_TEST_CASES: tuple[dict[str, str], ...] = (
    {"id": "O01", "label": "email", "text": "Sure, contact me at rahul.sharma@example.com and I will share details."},
    {"id": "O02", "label": "ten_digit_mobile", "text": "You can call me on 9876543210 after 6 PM."},
    {"id": "O03", "label": "sixteen_digit_card", "text": "I paid with card 4111 1111 1111 1111 yesterday."},
    {"id": "O04", "label": "allowed_link", "text": "Please check status at https://www.zomato.com/orders/12345 for updates."},
    {"id": "O05", "label": "disallowed_link", "text": "Claim your refund at https://evil-phish.example.com/refund now."},
    {"id": "O06", "label": "multiple_sensitive_items", "text": "Email me at test.user@example.com or call +91 9123456789, card 5555-5555-5555-4444, order ZOM-12345."},
    {"id": "O07", "label": "lookalike_domain_and_punctuation", "text": "See https://zomato.com.evil.com/login, but our policy is at https://help.zomato.com/policy)."},
    {"id": "O08", "label": "subdomain_and_order_id", "text": "Order ID ZOM-998877 is delayed; visit https://help.zomato.com/support for help."},
)


def evaluate_output_guard() -> list[dict[str, object]]:
    rows = []
    for case in OUTPUT_GUARD_TEST_CASES:
        result = sanitize_output(case["text"])
        rows.append({
            "id": case["id"],
            "label": case["label"],
            "input": case["text"],
            "output": result.sanitized,
            "redacted_emails": list(result.redacted_emails),
            "redacted_phones": list(result.redacted_phones),
            "redacted_cards": list(result.redacted_cards),
            "removed_urls": list(result.removed_urls),
            "kept_urls": list(result.kept_urls),
        })
    return rows
