
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Smart Waste Classifier",
    page_icon="♻️",
    layout="centered"
)

st.title("♻️ Smart Waste Classifier")
st.write("Upload an image to identify its waste category using AI.")

class_names = ["Metal", "Organic", "Paper", "Plastics"]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("smart_waste_classifier.keras")

model = load_model()

uploaded_file = st.file_uploader(
    "Upload a waste image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Classify Waste"):
        resized = image.resize((160, 160))
        image_array = np.array(resized)
        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_array, verbose=0)
        predicted_index = np.argmax(predictions[0])
        category = class_names[predicted_index]
        confidence = float(predictions[0][predicted_index]) * 100

        st.success("Classification Complete!")
        st.subheader(f"Predicted Category: {category}")
        st.metric("Confidence", f"{confidence:.2f}%")

        suggestions = {
            "Metal": "Place in a metal recycling bin.",
            "Organic": "Place in an organic waste or compost bin.",
            "Paper": "Keep dry and place in a paper recycling bin.",
            "Plastics": "Clean and place in an appropriate plastic recycling bin."
        }

        st.info(suggestions[category])

st.divider()
st.caption("Smart Waste Classifier | AI & Machine Learning Project")
