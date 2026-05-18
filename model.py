"""
Phishing Email Detection Model
Combines TF-IDF text features with hand-crafted email features.
Trains and evaluates multiple classifiers.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)
from scipy.sparse import hstack, csr_matrix

from dataset import generate_dataset
from features import extract_features


# ─────────────────────────────────────────────
# 1. Load & prepare data
# ─────────────────────────────────────────────

print("=" * 60)
print("   PHISHING EMAIL DETECTION MODEL")
print("=" * 60)

print("\n[1] Generating dataset...")
df = generate_dataset(n_samples=2000)
print(f"    Total samples : {len(df)}")
print(f"    Phishing (1)  : {(df['label'] == 1).sum()}")
print(f"    Safe     (0)  : {(df['label'] == 0).sum()}")

# Combine subject + body as the text input
df["text"] = df["subject"] + " " + df["body"]

# ─────────────────────────────────────────────
# 2. Feature extraction
# ─────────────────────────────────────────────

print("\n[2] Extracting features...")

# Hand-crafted features
hand_features = extract_features(df)
print(f"    Hand-crafted features : {hand_features.shape[1]}")

# TF-IDF on combined text
tfidf = TfidfVectorizer(
    max_features=3000,
    ngram_range=(1, 2),
    sublinear_tf=True,
    stop_words="english"
)
tfidf_matrix = tfidf.fit_transform(df["text"])
print(f"    TF-IDF features       : {tfidf_matrix.shape[1]}")

# Scale hand-crafted features and convert to sparse
scaler = StandardScaler()
hand_scaled = scaler.fit_transform(hand_features)
hand_sparse = csr_matrix(hand_scaled)

# Combine both feature sets
X = hstack([tfidf_matrix, hand_sparse])
y = df["label"].values
print(f"    Combined feature dim  : {X.shape[1]}")

# ─────────────────────────────────────────────
# 3. Train / test split
# ─────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n[3] Train/Test split: {X_train.shape[0]} train / {X_test.shape[0]} test")

# ─────────────────────────────────────────────
# 4. Train multiple classifiers
# ─────────────────────────────────────────────

classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
    "Linear SVM":          LinearSVC(max_iter=2000, C=1.0, random_state=42),
}

print("\n[4] Training classifiers...\n")
print(f"    {'Model':<25} {'Accuracy':>10} {'AUC-ROC':>10} {'CV Mean':>10}")
print("    " + "-" * 58)

results = {}
for name, clf in classifiers.items():
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    # AUC-ROC (use decision_function or predict_proba)
    if hasattr(clf, "predict_proba"):
        y_score = clf.predict_proba(X_test)[:, 1]
    else:
        y_score = clf.decision_function(X_test)
    auc = roc_auc_score(y_test, y_score)

    # 5-fold cross-validation on training set
    cv_scores = cross_val_score(clf, X_train, y_train, cv=5, scoring="accuracy")

    results[name] = {
        "clf": clf,
        "y_pred": y_pred,
        "y_score": y_score,
        "accuracy": acc,
        "auc": auc,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
    }
    print(f"    {name:<25} {acc:>10.4f} {auc:>10.4f} {cv_scores.mean():>10.4f}")

# ─────────────────────────────────────────────
# 5. Best model detailed report
# ─────────────────────────────────────────────

best_name = max(results, key=lambda k: results[k]["accuracy"])
best = results[best_name]

print(f"\n[5] Best Model: {best_name}")
print(f"    Accuracy : {best['accuracy']:.4f} ({best['accuracy']*100:.2f}%)")
print(f"    AUC-ROC  : {best['auc']:.4f}")
print(f"    CV Score : {best['cv_mean']:.4f} ± {best['cv_std']:.4f}")

print(f"\n    Classification Report ({best_name}):")
print("    " + "-" * 50)
report = classification_report(
    y_test, best["y_pred"],
    target_names=["Safe", "Phishing"],
    digits=4
)
for line in report.splitlines():
    print("    " + line)

# ─────────────────────────────────────────────
# 6. Visualizations
# ─────────────────────────────────────────────

print("\n[6] Generating visualizations...")

fig = plt.figure(figsize=(18, 14))
fig.suptitle("Phishing Email Detection — Model Analysis", fontsize=16, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# ── 6a. Confusion Matrix (best model) ──────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
cm = confusion_matrix(y_test, best["y_pred"])
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Safe", "Phishing"],
    yticklabels=["Safe", "Phishing"],
    ax=ax1, linewidths=0.5, cbar=False
)
ax1.set_title(f"Confusion Matrix\n({best_name})", fontsize=11)
ax1.set_xlabel("Predicted Label")
ax1.set_ylabel("True Label")

# Annotate TN/FP/FN/TP
labels = [["TN", "FP"], ["FN", "TP"]]
for i in range(2):
    for j in range(2):
        ax1.text(j + 0.5, i + 0.75, labels[i][j],
                 ha="center", va="center", fontsize=8, color="gray")

# ── 6b. Model Accuracy Comparison ──────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
model_names = list(results.keys())
accuracies = [results[m]["accuracy"] * 100 for m in model_names]
colors = ["#2196F3" if m != best_name else "#4CAF50" for m in model_names]
bars = ax2.barh(model_names, accuracies, color=colors, edgecolor="white", height=0.5)
ax2.set_xlim(80, 101)
ax2.set_xlabel("Accuracy (%)")
ax2.set_title("Model Accuracy Comparison", fontsize=11)
for bar, acc in zip(bars, accuracies):
    ax2.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
             f"{acc:.2f}%", va="center", fontsize=9)
ax2.axvline(x=100, color="gray", linestyle="--", alpha=0.4)

# ── 6c. ROC Curves ─────────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
roc_colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]
for (name, res), color in zip(results.items(), roc_colors):
    if hasattr(res["clf"], "predict_proba"):
        fpr, tpr, _ = roc_curve(y_test, res["y_score"])
    else:
        fpr, tpr, _ = roc_curve(y_test, res["y_score"])
    ax3.plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.3f})", color=color, lw=1.8)
ax3.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random")
ax3.set_xlabel("False Positive Rate")
ax3.set_ylabel("True Positive Rate")
ax3.set_title("ROC Curves — All Models", fontsize=11)
ax3.legend(fontsize=7.5, loc="lower right")
ax3.grid(alpha=0.3)

# ── 6d. Feature Importance (Random Forest) ─────────────────────
ax4 = fig.add_subplot(gs[1, 0:2])
rf_model = results["Random Forest"]["clf"]

# Get feature names: tfidf vocab + hand-crafted names
tfidf_names = tfidf.get_feature_names_out().tolist()
hand_names = list(extract_features(df.head(1)).columns)
all_feature_names = tfidf_names + hand_names

importances = rf_model.feature_importances_
top_n = 20
top_idx = np.argsort(importances)[-top_n:][::-1]
top_features = [all_feature_names[i] for i in top_idx]
top_importances = importances[top_idx]

colors_feat = ["#E53935" if i >= len(tfidf_names) else "#1E88E5" for i in top_idx]
ax4.barh(range(top_n), top_importances[::-1], color=colors_feat[::-1], edgecolor="white")
ax4.set_yticks(range(top_n))
ax4.set_yticklabels(top_features[::-1], fontsize=8)
ax4.set_xlabel("Feature Importance")
ax4.set_title(f"Top {top_n} Feature Importances (Random Forest)\n"
              "Blue = TF-IDF token | Red = Hand-crafted feature", fontsize=10)
ax4.grid(axis="x", alpha=0.3)

# ── 6e. Cross-Validation Scores ────────────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
cv_means = [results[m]["cv_mean"] * 100 for m in model_names]
cv_stds = [results[m]["cv_std"] * 100 for m in model_names]
x_pos = np.arange(len(model_names))
bars5 = ax5.bar(x_pos, cv_means, yerr=cv_stds, capsize=5,
                color=["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"],
                edgecolor="white", width=0.5)
ax5.set_xticks(x_pos)
ax5.set_xticklabels([m.replace(" ", "\n") for m in model_names], fontsize=8)
ax5.set_ylabel("CV Accuracy (%)")
ax5.set_title("5-Fold Cross-Validation\nAccuracy ± Std Dev", fontsize=11)
ax5.set_ylim(80, 105)
for bar, mean in zip(bars5, cv_means):
    ax5.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
             f"{mean:.1f}%", ha="center", va="bottom", fontsize=8)
ax5.grid(axis="y", alpha=0.3)

plt.savefig("results.png", dpi=150, bbox_inches="tight")
print("    Saved → phishing_detector/results.png")
plt.show()

# ─────────────────────────────────────────────
# 7. Live prediction demo
# ─────────────────────────────────────────────

print("\n[7] Live Prediction Demo")
print("=" * 60)

sample_emails = [
    {
        "subject": "URGENT: Your account has been compromised!",
        "body": "Dear user, we detected suspicious activity. Verify your account at http://secure-login-paypal.xyz/verify?id=99 immediately or it will be suspended!"
    },
    {
        "subject": "Team lunch this Friday",
        "body": "Hey everyone! Just a reminder that we have a team lunch this Friday at noon. Please RSVP by Thursday. Looking forward to seeing you all!"
    },
    {
        "subject": "Congratulations! You've won a FREE iPhone!",
        "body": "You are our lucky winner! Claim your free iPhone 15 at http://free-iphone-winner.tk/claim?ref=abc123 before the offer expires tonight!"
    },
    {
        "subject": "Your order #ORD-2026-789 has shipped",
        "body": "Hi there, your order has been shipped and is on its way. Track your package at ups.com using tracking number 1Z999AA10123456784. Expected delivery: May 22."
    },
    {
        "subject": "Password expiry notice",
        "body": "Your corporate password will expire in 3 days. Please log in to the IT portal at intranet.company.com/password to update it before the deadline."
    },
]

for i, email in enumerate(sample_emails, 1):
    text = email["subject"] + " " + email["body"]
    tfidf_feat = tfidf.transform([text])
    hand_feat_df = extract_features(pd.DataFrame([email]))
    hand_feat_scaled = scaler.transform(hand_feat_df)
    hand_feat_sparse = csr_matrix(hand_feat_scaled)
    combined = hstack([tfidf_feat, hand_feat_sparse])

    pred = best["clf"].predict(combined)[0]
    label = "🚨 PHISHING" if pred == 1 else "✅ SAFE"

    if hasattr(best["clf"], "predict_proba"):
        prob = best["clf"].predict_proba(combined)[0]
        confidence = prob[pred] * 100
        conf_str = f"  (confidence: {confidence:.1f}%)"
    else:
        conf_str = ""

    print(f"\n  Email {i}: {email['subject'][:50]}")
    print(f"  Result : {label}{conf_str}")

print("\n" + "=" * 60)
print("  Model training and evaluation complete!")
print("=" * 60)
