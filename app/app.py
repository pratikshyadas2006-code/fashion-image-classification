import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Fashion Image Classifier",
    page_icon="👕",
    layout="centered"
)

# Clothing categories
class_names = [
    'T-shirt/top',
    'Trouser',
    'Pullover',
    'Dress',
    'Coat',
    'Sandal',
    'Shirt',
    'Sneaker',
    'Bag',
    'Ankle boot'
]

# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "fashion_cnn.keras"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# Application heading
st.title("👗 Fashion Image Classification")
st.write(
    "Upload a clothing image and let our CNN model "
    "predict its category."
)

st.divider()

# Upload image
uploaded_file = st.file_uploader(
    "Choose a clothing image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded Image")
        st.image(image, width=200)

    # Preprocess image
    image = image.resize((28, 28))
    image_array = np.array(image).astype("float32") / 255.0
    image_array = image_array.reshape(1, 28, 28, 1)

    # Prediction button
    if st.button("Predict Clothing Category", type="primary"):

        prediction = model.predict(image_array, verbose=0)

        predicted_class = np.argmax(prediction)
        confidence = float(np.max(prediction)) * 100

        with col2:
            st.subheader("Prediction Result")
            st.success(class_names[predicted_class])
            st.metric("Prediction Confidence", f"{confidence:.2f}%")

        st.divider()

        st.subheader("Class-wise Prediction Scores")

        for i, score in enumerate(prediction[0]):
            st.write(f"**{class_names[i]}**")
            st.progress(float(score))

else:
    st.info("Please upload a clothing image to begin.")

st.divider()

st.caption("Deep Learning Project | Fashion-MNIST | CNN")
