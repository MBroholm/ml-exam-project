"""A small interface for the plant disease classifier."""

from PIL import Image, UnidentifiedImageError
import streamlit as st

from inference import load_classifier, predict_image

st.set_page_config(page_title="Plant disease classifier", page_icon="🌿")
st.title("🌿 Plant disease classifier")
st.write("Upload a photo of a plant leaf to see the model's predictions.")


@st.cache_resource
def get_classifier():
    return load_classifier()


uploaded = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"])
if uploaded is not None:
    try:
        image = Image.open(uploaded)
        image.load()
        st.image(image, caption="Uploaded image", width="stretch")
    except (UnidentifiedImageError, OSError, ValueError):
        st.error("Could not read this image. Please try another JPEG or PNG file.")
        st.stop()

    if st.button("Classify", type="primary"):
        try:
            with st.spinner("Classifying the leaf..."):
                model, labels = get_classifier()
                predictions = predict_image(model, labels, image)
        except (OSError, ValueError) as error:
            st.error(f"Could not run the classifier: {error}")
        else:
            st.subheader("Top predictions")
            for label, score in predictions:
                st.write(f"**{label.replace('_', ' ').strip()}** — {score:.1%}")
                st.progress(float(score))
            st.caption("These are model predictions, not a confirmed diagnosis.")
