"""
Feature extraction for phishing email detection.
Extracts URL-based, keyword-based, and structural features from emails.
"""

import re
import numpy as np
import pandas as pd
from urllib.parse import urlparse


# Keywords commonly found in phishing emails
PHISHING_KEYWORDS = [
    "urgent", "verify", "account", "suspended", "limited", "confirm",
    "update", "click here", "login", "password", "expire", "warning",
    "alert", "immediately", "action required", "security", "unauthorized",
    "suspicious", "locked", "compromised", "claim", "winner", "prize",
    "free", "congratulations", "billing", "payment", "credit card",
    "social security", "bank", "wire transfer", "final notice", "penalty",
]

# Suspicious TLDs often used in phishing
SUSPICIOUS_TLDS = [".xyz", ".tk", ".ml", ".gq", ".cf", ".ga", ".pw", ".top", ".click"]

# Legitimate domains (whitelist sample)
TRUSTED_DOMAINS = [
    "amazon.com", "google.com", "microsoft.com", "apple.com", "paypal.com",
    "netflix.com", "facebook.com", "twitter.com", "linkedin.com", "github.com",
]


def extract_urls(text):
    """Extract all URLs from text."""
    url_pattern = r'https?://[^\s<>"{}|\\^`\[\]]+'
    return re.findall(url_pattern, text, re.IGNORECASE)


def has_suspicious_tld(url):
    """Check if URL uses a suspicious TLD."""
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        return any(domain.endswith(tld) for tld in SUSPICIOUS_TLDS)
    except Exception:
        return False


def has_ip_address(url):
    """Check if URL uses an IP address instead of domain name."""
    ip_pattern = r'https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}'
    return bool(re.search(ip_pattern, url))


def has_misleading_domain(url):
    """Check if URL tries to mimic a trusted domain (e.g., paypal-secure.tk)."""
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower()
        for trusted in TRUSTED_DOMAINS:
            brand = trusted.split(".")[0]
            if brand in domain and trusted not in domain:
                return True
        return False
    except Exception:
        return False


def count_phishing_keywords(text):
    """Count how many phishing-related keywords appear in the text."""
    text_lower = text.lower()
    return sum(1 for kw in PHISHING_KEYWORDS if kw in text_lower)


def extract_features(df):
    """
    Extract a rich feature set from email subject + body.

    Returns a DataFrame of numeric features.
    """
    features = []

    for _, row in df.iterrows():
        subject = str(row.get("subject", ""))
        body = str(row.get("body", ""))
        full_text = subject + " " + body

        urls = extract_urls(full_text)
        num_urls = len(urls)

        # URL-based features
        has_susp_tld = int(any(has_suspicious_tld(u) for u in urls))
        has_ip = int(any(has_ip_address(u) for u in urls))
        has_mislead = int(any(has_misleading_domain(u) for u in urls))
        avg_url_len = np.mean([len(u) for u in urls]) if urls else 0

        # Keyword features
        phishing_kw_count = count_phishing_keywords(full_text)

        # Text structure features
        text_len = len(full_text)
        num_exclamations = full_text.count("!")
        num_question_marks = full_text.count("?")
        num_uppercase_words = sum(1 for w in full_text.split() if w.isupper() and len(w) > 1)
        has_html = int(bool(re.search(r'<[a-z][\s\S]*>', full_text, re.IGNORECASE)))

        # Urgency indicators
        urgency_words = ["urgent", "immediately", "now", "asap", "warning", "alert", "final"]
        urgency_count = sum(1 for w in urgency_words if w in full_text.lower())

        # Subject-specific features
        subject_len = len(subject)
        subject_has_re_fwd = int(subject.lower().startswith(("re:", "fwd:", "fw:")))

        features.append({
            "num_urls": num_urls,
            "has_suspicious_tld": has_susp_tld,
            "has_ip_in_url": has_ip,
            "has_misleading_domain": has_mislead,
            "avg_url_length": avg_url_len,
            "phishing_keyword_count": phishing_kw_count,
            "text_length": text_len,
            "num_exclamations": num_exclamations,
            "num_question_marks": num_question_marks,
            "num_uppercase_words": num_uppercase_words,
            "has_html_tags": has_html,
            "urgency_count": urgency_count,
            "subject_length": subject_len,
            "subject_has_re_fwd": subject_has_re_fwd,
        })

    return pd.DataFrame(features)
