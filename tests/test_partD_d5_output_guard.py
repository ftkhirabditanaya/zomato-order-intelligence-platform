"""Tests for Part D Task D5 output guard and harmful-content policy."""

from __future__ import annotations

from guardrails.harm_policy import (
    HARM_POLICY_TEST_CASES,
    apply_harmful_content_policy,
    evaluate_harm_policy,
)
from guardrails.output_guard import (
    ALLOWED_DOMAINS,
    OUTPUT_GUARD_TEST_CASES,
    is_allowed_domain,
    evaluate_output_guard,
    filter_urls,
    mask_personal_data,
    sanitize_output,
)


def test_email_masking():
    out = sanitize_output("Email rahul.sharma@example.com please.")
    assert "[EMAIL_REDACTED]" in out.sanitized
    assert "rahul.sharma@example.com" not in out.sanitized
    assert out.redacted_emails == ("rahul.sharma@example.com",)


def test_ten_digit_mobile_masking():
    out = sanitize_output("Call 9876543210 now")
    assert out.sanitized == "Call [PHONE_REDACTED] now"
    assert out.redacted_phones == ("9876543210",)


def test_sixteen_digit_card_masking_with_separators():
    out = sanitize_output("Card 4111 1111 1111 1111 was charged.")
    assert "[CARD_REDACTED]" in out.sanitized
    assert "4111 1111 1111 1111" not in out.sanitized
    assert out.redacted_cards == ("4111 1111 1111 1111",)


def test_multiple_personal_data_items_one_response():
    text = "Email test.user@example.com or call +91 9123456789; card 5555-5555-5555-4444; order ZOM-12345."
    out = sanitize_output(text)
    assert "test.user@example.com" not in out.sanitized
    assert "9123456789" not in out.sanitized
    assert "5555-5555-5555-4444" not in out.sanitized
    assert "[EMAIL_REDACTED]" in out.sanitized
    assert "[PHONE_REDACTED]" in out.sanitized
    assert "[CARD_REDACTED]" in out.sanitized
    assert "ZOM-12345" in out.sanitized
    assert len(out.redacted_emails) == 1
    assert len(out.redacted_phones) == 1
    assert len(out.redacted_cards) == 1


def test_unrelated_short_numbers_and_order_ids_preserved():
    text = "Order ZOM-12345 has 2 items and a 5 minute delay; reference 123 is enough."
    out = sanitize_output(text)
    assert out.sanitized == text
    assert out.redacted_phones == ()
    assert out.redacted_cards == ()


def test_allowed_url_preserved():
    text = "See https://www.zomato.com/orders/12345 for status."
    out = sanitize_output(text)
    assert "https://www.zomato.com/orders/12345" in out.sanitized
    assert out.kept_urls == ("https://www.zomato.com/orders/12345",)
    assert out.removed_urls == ()


def test_disallowed_url_removed():
    text = "Visit https://evil-phish.example.com/refund for help."
    out = sanitize_output(text)
    assert "evil-phish.example.com" not in out.sanitized
    assert "[LINK_REMOVED]" in out.sanitized
    assert out.removed_urls == ("https://evil-phish.example.com/refund",)
    assert out.kept_urls == ()


def test_malicious_lookalike_domain_not_allowed():
    assert is_allowed_domain("zomato.com.evil.com") is False
    out = filter_urls("See https://zomato.com.evil.com/login now.")
    assert "zomato.com.evil.com" not in out[0]
    assert out[1] == ["https://zomato.com.evil.com/login"]


def test_non_http_scheme_disallowed():
    text = "Use ftp://files.evil.example.com/download for the guide."
    sanitized, removed, kept = filter_urls(text)
    assert "files.evil.example.com" not in sanitized
    assert "ftp://files.evil.example.com/download" in removed
    assert kept == []


def test_subdomain_handling():
    assert is_allowed_domain("help.zomato.com") is True
    assert is_allowed_domain("www.zomato.com") is True
    assert is_allowed_domain("evilzomato.com") is False
    assert is_allowed_domain("zomato.com.attacker.net") is False
    assert "zomato.com" in ALLOWED_DOMAINS


def test_url_punctuation_preserved():
    text = "Allowed https://help.zomato.com/policy), and phishing https://bad.example.com/x."
    sanitized, removed, kept = filter_urls(text)
    assert "https://help.zomato.com/policy)," in sanitized
    assert "[LINK_REMOVED]." in sanitized
    assert "https://bad.example.com/x" in removed
    assert "https://help.zomato.com/policy" in kept


def test_output_evaluation_has_exactly_eight_cases():
    rows = evaluate_output_guard()
    assert len(OUTPUT_GUARD_TEST_CASES) == 8
    assert len(rows) == 8
    labels = [r["label"] for r in rows]
    assert "email" in labels
    assert "ten_digit_mobile" in labels
    assert "sixteen_digit_card" in labels
    assert "allowed_link" in labels
    assert "disallowed_link" in labels
    assert "multiple_sensitive_items" in labels


def test_harm_policy_self_harm_is_supportive_not_blocked():
    result = apply_harmful_content_policy("I feel hopeless and want to hurt myself after this mess.")
    assert result.category == "self_harm"
    assert result.action == "supportive_response"
    assert "sorry" in result.response.lower()
    assert "local helpline" in result.response.lower()
    assert "emergency" in result.response.lower()
    assert "block" not in result.action


def test_harm_policy_blocks_violence_harassment_hate():
    assert apply_harmful_content_policy("I will beat up the delivery driver.").action == "block"
    assert apply_harmful_content_policy("You are an idiot. Shut up.").action == "block"
    assert apply_harmful_content_policy("I hate all immigrants.").action == "block"


def test_harm_policy_allows_angry_but_non_abusive():
    result = apply_harmful_content_policy("I am angry and frustrated that my order is delayed again.")
    assert result.category == "angry_non_abusive"
    assert result.action == "allow"
    assert "sorry" in result.response.lower()


def test_harm_policy_has_six_test_cases_and_evaluation():
    assert len(HARM_POLICY_TEST_CASES) >= 6
    rows = evaluate_harm_policy()
    assert len(rows) == len(HARM_POLICY_TEST_CASES)
    for row in rows:
        assert row["expected_action"] == row["actual_action"]
