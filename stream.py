import streamlit as st
from main import detect_vulgarity  # change to your .py filename

st.set_page_config(page_title="Multilingual Vulgarity Detector", layout="centered")

st.title("🛡️ Multilingual Vulgarity Detector")
st.caption("Profanity (Primary) • Transformer (Secondary) • LLM (Language only)")

# Input box
text = st.text_area("Enter text", height=120, placeholder="Type a sentence...")

# Detect button
if st.button("Detect"):

    if not text.strip():
        st.warning("Please enter some text.")
    else:
        with st.spinner("Analyzing..."):
            result = detect_vulgarity(text)

        st.success("Analysis Complete")

        # --- Metrics ---
        col1, col2, col3 = st.columns(3)
        col1.metric("Language", result["language"].title())
        col2.metric("Prediction", result["prediction"])
        col3.metric("Toxicity Level", result["toxicity_level"])

        st.divider()

        # --- Details ---
        st.subheader("Detected Vulgar Words")
        if result["vulgar_words"]:
            st.error(", ".join(result["vulgar_words"]))
        else:
            st.info("No vulgar words detected")

        st.subheader("Cleaned Sentence")
        st.code(result["cleaned_sentence"], language="text")

        st.subheader("Native Script (Transliteration)")
        st.code(result["native_text"], language="text")

        st.subheader("Confidence Score")
        st.progress(float(result["confidence"]))
        st.write(f"{result['confidence']:.2f}")

