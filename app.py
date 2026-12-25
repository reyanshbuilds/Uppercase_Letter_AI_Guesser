import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from PIL import ImageOps
from streamlit_drawable_canvas import st_canvas

# ----------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------

st.set_page_config(
    page_title="AI Uppercase Letter Guesser",
    page_icon="🔤",
    layout="centered"
)

st.title("🔤 AI Uppercase Letter Guesser")

st.write(
    "Draw an uppercase letter from A-Z and let AI guess it!"
)

# ----------------------------------------------------
# SESSION STATE
# ----------------------------------------------------

if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "confidence" not in st.session_state:
    st.session_state.confidence = None

if "probabilities" not in st.session_state:
    st.session_state.probabilities = None

# ----------------------------------------------------
# LOAD MODEL
# ----------------------------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "uppercase_letters_model.keras"
    )

model = load_model()

# ----------------------------------------------------
# LETTERS
# ----------------------------------------------------

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# ----------------------------------------------------
# DRAWING CANVAS
# ----------------------------------------------------

st.subheader("✏️ Draw Here")

canvas = st_canvas(
    fill_color="rgba(0,0,0,0)",
    stroke_width=18,
    stroke_color="#FFFFFF",
    background_color="#000000",
    width=280,
    height=280,
    drawing_mode="freedraw",
    key=f"canvas_{st.session_state.canvas_key}"
)

# ----------------------------------------------------
# PREPROCESS IMAGE
# ----------------------------------------------------

def preprocess_image(image_data):

    image = Image.fromarray(
        image_data.astype("uint8")
    )

    image = ImageOps.grayscale(
        image
    )

    bbox = image.getbbox()

    if bbox is None:
        return None

    image = image.crop(
        bbox
    )

    image = image.resize(
        (64, 64)
    )

    array = (
        np.array(image)
        .astype("float32")
        / 255.0
    )

    return array.reshape(
        1,
        64,
        64
    )

# ----------------------------------------------------
# GUESS BUTTON
# ----------------------------------------------------

if st.button(
    "🤖 Guess My Letter",
    type="primary"
):

    if canvas.image_data is not None:

        processed = preprocess_image(
            canvas.image_data
        )

        if processed is not None:

            probabilities = model.predict(
                processed,
                verbose=0
            )[0]

            prediction = np.argmax(
                probabilities
            )

            predicted_letter = LETTERS[
                prediction
            ]

            confidence = (
                probabilities[prediction]
                * 100
            )

            st.session_state.prediction = (
                predicted_letter
            )

            st.session_state.confidence = (
                confidence
            )

            st.session_state.probabilities = (
                probabilities
            )

            st.rerun()

# ----------------------------------------------------
# RESULTS
# ----------------------------------------------------

if st.session_state.prediction is not None:

    st.divider()

    st.subheader(
        "🧠 AI Prediction"
    )

    st.markdown(
        f"""
        <h1 style="
        text-align:center;
        font-size:100px;
        ">
        {st.session_state.prediction}
        </h1>
        """,
        unsafe_allow_html=True
    )

    st.metric(
        "Confidence",
        f"{st.session_state.confidence:.2f}%"
    )

    st.subheader(
        "🏆 Top 3 Guesses"
    )

    top3 = np.argsort(
        st.session_state.probabilities
    )[::-1][:3]

    for i in top3:

        st.write(
            f"{LETTERS[i]}: "
            f"{st.session_state.probabilities[i] * 100:.2f}%"
        )

# ----------------------------------------------------
# CLEAR BUTTON
# ----------------------------------------------------

if st.button(
    "🗑️ Clear Drawing"
):

    st.session_state.prediction = None
    st.session_state.confidence = None
    st.session_state.probabilities = None
    st.session_state.canvas_key += 1

    st.rerun()

# ----------------------------------------------------
# FOOTER
# ----------------------------------------------------

st.divider()

st.caption(
    "Built with Streamlit, TensorFlow & EMNIST"
)
