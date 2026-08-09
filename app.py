import os
import mailbox
import pandas as pd
import streamlit as st

from src.pipeline.predict_pipeline import SpamPredictor
from src.config import config

st.set_page_config(page_title="Spam Email Detector", page_icon="📧", layout="wide")


@st.cache_resource
def load_predictor():
    return SpamPredictor()


import re as _re

# Internal normalized tokens created during text cleaning (see text_cleaning.py)
# that never literally appear in the raw message — map them to the regex
# pattern that actually matches what they represent, so highlighting still
# works for the words that mattered most to the model.
_PLACEHOLDER_PATTERNS = {
    "numbr": r"\d+",
    "moneysymb": r"[£$€]",
    "httpaddr": r"https?://\S+|www\.\S+",
}


def highlight_words(text: str, top_words: list) -> str:
    """Wraps contributing words/patterns in colored <mark> tags for display.
    Case-insensitive, resolves normalized placeholder tokens (numbr,
    moneysymb, httpaddr) back to the real substrings they represent, and
    dedupes tokens (bigrams like "call numbr" and the unigram "numbr" would
    otherwise double-wrap the same substring)."""
    # token -> strongest (max abs) weight seen for it, so bigram overlaps
    # collapse into a single highlight per underlying token.
    token_weight = {}
    for word, weight in top_words:
        for token in word.split():
            key = token.lower()
            if key not in token_weight or abs(weight) > abs(token_weight[key]):
                token_weight[key] = weight

    html = text
    for token, weight in token_weight.items():
        color = "#ffb3b3" if weight > 0 else "#b3e6b3"  # red-ish = spammy, green-ish = ham-y
        pattern = _PLACEHOLDER_PATTERNS.get(token, _re.escape(token))
        html = _re.sub(
            f"({pattern})",
            lambda m, c=color: f"<mark style='background-color:{c}; border-radius:3px; padding:1px 3px'>{m.group(1)}</mark>",
            html,
            count=1,
            flags=_re.IGNORECASE,
        )
    return html


st.title("📧 Spam Email Detector")
st.caption(
    "A modernized rebuild of my original [Spam-Email-Detection](https://github.com/KalyanM45/Spam-Email-Detection) "
    "project — same multi-model pipeline, plus word-level explanations for every prediction."
)

if not os.path.exists(config.MODEL_PATH):
    st.error(
        "No trained model found. Run `python -m src.pipeline.training_pipeline` first "
        "to train and save the model artifacts."
    )
    st.stop()

predictor = load_predictor()

tab1, tab2, tab3 = st.tabs(["✉️ Single Message", "📦 Batch (.mbox / .csv)", "📊 Model Performance"])

# ---------------------------------------------------------------------------
# Tab 1: single message
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Classify a single message")

    example = st.selectbox(
        "Try an example, or write your own below",
        [
            "",
            "WINNER!! You have been selected to receive a £900 prize reward! Call 09061701461 now to claim.",
            "Hey are we still on for dinner tonight at 7?",
            "URGENT: Your account has been suspended. Verify now at http://bit.ly/verify-now or lose access.",
            "Can you send me the report before end of day? Thanks!",
        ],
    )

    text_input = st.text_area("Message text", value=example, height=150, placeholder="Paste an email or SMS here...")

    if st.button("Classify", type="primary"):
        if not text_input.strip():
            st.warning("Please enter some text.")
        else:
            result = predictor.predict(text_input)

            col1, col2, col3 = st.columns(3)
            col1.metric("Prediction", result["label"].upper())
            col2.metric("Confidence", f"{result['confidence'] * 100:.1f}%")
            col3.metric("Spam probability", f"{result['spam_probability'] * 100:.1f}%")

            if result["label"] == "spam":
                st.error("🚫 Flagged as SPAM")
            else:
                st.success("✅ Looks like HAM (legitimate)")

            st.markdown("**Why?** (red = pushes toward spam, green = pushes toward ham)")
            st.markdown(highlight_words(text_input, result["top_words"]), unsafe_allow_html=True)

            with st.expander("Raw word contributions"):
                df_words = pd.DataFrame(result["top_words"], columns=["token", "contribution"])
                st.dataframe(df_words, use_container_width=True)
            st.caption(f"Explanation method: `{result['explanation_method']}`")

# ---------------------------------------------------------------------------
# Tab 2: batch processing
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Batch classify an .mbox archive or .csv file")
    st.caption("CSV should have a column named `text`.")

    uploaded = st.file_uploader("Upload file", type=["mbox", "csv"])

    if uploaded is not None:
        texts = []

        if uploaded.name.endswith(".csv"):
            df_in = pd.read_csv(uploaded)
            if "text" not in df_in.columns:
                st.error("CSV must contain a `text` column.")
                st.stop()
            texts = df_in["text"].astype(str).tolist()
        else:
            tmp_path = f"/tmp/{uploaded.name}"
            with open(tmp_path, "wb") as f:
                f.write(uploaded.getbuffer())
            mbox = mailbox.mbox(tmp_path)
            for msg in mbox:
                payload = msg.get_payload(decode=True)
                if payload:
                    texts.append(payload.decode(errors="ignore"))
                else:
                    texts.append(str(msg.get_payload()))

        if texts:
            with st.spinner(f"Classifying {len(texts)} messages..."):
                results = predictor.predict_batch(texts)

            out_df = pd.DataFrame(
                {
                    "text": [t[:200] for t in texts],
                    "label": [r["label"] for r in results],
                    "spam_probability": [r["spam_probability"] for r in results],
                }
            )
            st.dataframe(out_df, use_container_width=True)
            st.download_button(
                "Download results as CSV",
                out_df.to_csv(index=False),
                file_name="spam_classification_results.csv",
                mime="text/csv",
            )

# ---------------------------------------------------------------------------
# Tab 3: model performance
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Model comparison")
    import json

    if os.path.exists(config.METRICS_PATH):
        with open(config.METRICS_PATH) as f:
            report = json.load(f)

        st.info(f"Best model selected: **{report['best_model']}**")
        metrics_df = pd.DataFrame(report["results"]).T
        st.dataframe(metrics_df, use_container_width=True)
        st.bar_chart(metrics_df[["test_f1", "test_precision", "test_recall"]])
    else:
        st.warning("No metrics found. Run the training pipeline first.")
