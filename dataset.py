"""
Synthetic dataset generator for phishing email detection.
Creates a balanced dataset of phishing and legitimate emails.
"""

import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

# --- Phishing email templates ---
PHISHING_SUBJECTS = [
    "Urgent: Your account has been compromised",
    "Action Required: Verify your account immediately",
    "Your PayPal account is limited",
    "Security Alert: Unusual sign-in activity",
    "Congratulations! You've won a $1000 gift card",
    "Your bank account needs verification",
    "URGENT: Update your billing information",
    "Your Apple ID has been locked",
    "Final Notice: Account suspension warning",
    "Claim your prize now - limited time offer",
    "Your password will expire in 24 hours",
    "Suspicious login detected on your account",
    "Verify your identity to avoid account closure",
    "You have a pending payment - confirm now",
    "Your Netflix subscription has been suspended",
]

PHISHING_BODIES = [
    "Dear Customer, We have detected unusual activity on your account. Click here to verify: http://secure-login-paypal.xyz/verify?id=12345 Failure to verify within 24 hours will result in account suspension.",
    "Your account has been temporarily limited. To restore access, please confirm your information at http://paypal-secure.tk/restore immediately.",
    "URGENT NOTICE: Your bank account has been flagged for suspicious activity. Login at http://bankofamerica-secure.ml/login to confirm your identity.",
    "Congratulations! You have been selected to receive a $1000 Amazon gift card. Claim it now at http://amazon-rewards.gq/claim before it expires!",
    "Dear user, your Apple ID has been locked due to too many failed attempts. Unlock it here: http://apple-id-unlock.cf/unlock?token=abc123",
    "Your Netflix account payment failed. Update your billing info at http://netflix-billing-update.tk/update to avoid service interruption.",
    "We noticed a login from an unrecognized device. If this wasn't you, secure your account immediately: http://google-security-alert.xyz/secure",
    "Your password expires in 24 hours. Reset it now at http://microsoft-password-reset.ml/reset or lose access to your account.",
    "Final warning: Your account will be closed unless you verify your details at http://secure-account-verify.gq/verify?ref=urgent",
    "You have won a free iPhone 15! Click http://free-iphone-winner.tk/claim to claim your prize. Limited time offer!",
    "Dear valued customer, please confirm your credit card details at http://citibank-verify.cf/confirm to prevent unauthorized charges.",
    "Your DHL package is on hold. Pay the customs fee at http://dhl-customs-fee.xyz/pay?id=99887 to release your shipment.",
    "ACCOUNT ALERT: Unauthorized access detected. Immediately change your password at http://secure-login-update.ml/change",
    "You have a pending wire transfer of $5000. Confirm at http://wire-transfer-confirm.gq/confirm?amount=5000 within 2 hours.",
    "Your social security number has been suspended. Call 1-800-555-0199 or visit http://ssa-gov-alert.tk/verify to reactivate.",
]

# --- Legitimate email templates ---
SAFE_SUBJECTS = [
    "Team meeting scheduled for Monday",
    "Your order has been shipped",
    "Monthly newsletter - May 2026",
    "Project update: Q2 milestones",
    "Welcome to our community!",
    "Your receipt from Amazon",
    "Invitation: Annual company picnic",
    "Re: Follow up on yesterday's discussion",
    "New blog post: Top 10 Python tips",
    "Your subscription renewal confirmation",
    "Meeting notes from Thursday's call",
    "Job application received - Thank you",
    "Your flight booking confirmation",
    "Weekly digest: Tech news roundup",
    "Happy Birthday from the team!",
]

SAFE_BODIES = [
    "Hi team, just a reminder that our weekly sync is scheduled for Monday at 10 AM in Conference Room B. Please review the agenda attached. See you there!",
    "Your Amazon order #112-3456789 has been shipped via UPS. Tracking number: 1Z999AA10123456784. Expected delivery: May 20, 2026. Visit amazon.com to track your package.",
    "Hello! Welcome to our monthly newsletter. This month we cover the latest updates in technology, upcoming events, and community highlights. Read more at our website.",
    "Hi everyone, here's a quick update on our Q2 milestones. We've completed 80% of the planned features and are on track for the June release. Details in the attached document.",
    "Welcome to the community! We're thrilled to have you. Your account is now active. Visit our help center at support.example.com if you have any questions.",
    "Thank you for your purchase! Your receipt for Order #ORD-2026-05-001 totaling $49.99 is attached. Contact us at support@shop.com for any issues.",
    "You're invited to our Annual Company Picnic on June 15th at Riverside Park. RSVP by June 1st by replying to this email. Food and activities provided!",
    "Hi Sarah, following up on our conversation yesterday about the marketing strategy. I've drafted the proposal and would love your feedback before Friday.",
    "Check out our latest blog post: '10 Python Tips to Boost Your Productivity'. Read it at blog.pythondev.com/tips. Let us know what you think!",
    "Your subscription to Premium Plan has been renewed for another year. Next billing date: May 17, 2027. Manage your subscription at account.service.com.",
    "Here are the notes from Thursday's project call. Action items: 1) John to finalize design by EOW, 2) Lisa to review test cases, 3) Next meeting: May 24th.",
    "Thank you for applying to the Software Engineer position at TechCorp. We've received your application and will review it within 5-7 business days.",
    "Your flight booking is confirmed! Flight AA1234, May 25 from JFK to LAX, departs 8:00 AM. Booking reference: XYZABC. Check in at aa.com starting 24 hours before.",
    "This week in tech: OpenAI releases new model, Python 3.13 features overview, and top GitHub repositories of the month. Read more at technews.com/weekly.",
    "Wishing you a wonderful birthday from everyone on the team! Hope you have a fantastic day filled with joy. See you at the office celebration on Friday!",
]


def generate_dataset(n_samples=1000):
    """Generate a synthetic phishing/safe email dataset."""
    data = []

    half = n_samples // 2

    # Generate phishing emails
    for _ in range(half):
        subject = random.choice(PHISHING_SUBJECTS)
        body = random.choice(PHISHING_BODIES)
        # Add some variation
        if random.random() > 0.5:
            body += " " + random.choice([
                "Do not ignore this message.",
                "This is your final warning.",
                "Act now to avoid penalties.",
                "Your account will be deleted.",
                "Respond within 24 hours.",
            ])
        data.append({
            "subject": subject,
            "body": body,
            "label": 1  # 1 = Phishing
        })

    # Generate safe emails
    for _ in range(half):
        subject = random.choice(SAFE_SUBJECTS)
        body = random.choice(SAFE_BODIES)
        if random.random() > 0.5:
            body += " " + random.choice([
                "Best regards,",
                "Thanks and have a great day!",
                "Let me know if you have questions.",
                "Looking forward to hearing from you.",
                "Feel free to reach out anytime.",
            ])
        data.append({
            "subject": subject,
            "body": body,
            "label": 0  # 0 = Safe
        })

    df = pd.DataFrame(data)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_dataset(1000)
    print(df["label"].value_counts())
    print(df.head())
