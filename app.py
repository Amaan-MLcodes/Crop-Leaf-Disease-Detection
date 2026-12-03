# import json
# from pathlib import Path
# import numpy as np
# import streamlit as st
# import tensorflow as tf
# from PIL import Image

# MODEL_PATH = Path("models/crop_disease_mobilenetv2.keras")
# CLASSES_PATH = Path("models/class_names.json")
# IMG_SIZE = (224, 224)

# st.set_page_config(page_title="Crop Leaf Disease Detector", page_icon="🌿", layout="centered")


# @st.cache_resource
# def load_artifacts():
#     model = tf.keras.models.load_model(MODEL_PATH)
#     with open(CLASSES_PATH, "r") as f:
#         class_names = json.load(f)
#     return model, class_names


# def format_label(raw_label: str) -> tuple[str, str]:
#     parts = raw_label.split("___")
#     crop = parts[0].replace("_", " ")
#     condition = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown"
#     return crop, condition


# def predict(image: Image.Image, model, class_names: list[str]):
#     img = image.convert("RGB").resize(IMG_SIZE)
#     img_array = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
#     preds = model.predict(img_array, verbose=0)[0]
#     top_indices = np.argsort(preds)[::-1][:3]
#     return [(class_names[i], float(preds[i])) for i in top_indices]


# def main():
#     st.title("🌿 Crop Leaf Disease Detector")
#     st.write("Upload a clear image of a plant leaf to identify potential diseases.")

#     if not MODEL_PATH.exists() or not CLASSES_PATH.exists():
#         st.error("Model files not found. Run `python train.py` first.")
#         st.stop()

#     model, class_names = load_artifacts()
#     uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])

#     if uploaded_file is not None:
#         image = Image.open(uploaded_file)
#         st.image(image, caption="Uploaded Leaf Sample", use_container_width=True)

#         if st.button("Analyze Leaf", type="primary"):
#             with st.spinner("Analyzing..."):
#                 top_preds = predict(image, model, class_names)

#             best_label, best_conf = top_preds[0]
#             crop, condition = format_label(best_label)

#             st.subheader("Diagnosis")
#             if "healthy" in condition.lower():
#                 st.success(f"**Crop:** {crop} | **Status:** {condition} ({best_conf:.1%})")
#             else:
#                 st.warning(f"**Crop:** {crop} | **Disease:** {condition} ({best_conf:.1%})")

#             st.markdown("#### Top 3 Predictions")
#             for raw_lbl, conf in top_preds:
#                 c_name, cond_name = format_label(raw_lbl)
#                 st.progress(conf, text=f"{c_name} — {cond_name}: {conf:.1%}")


# if __name__ == "__main__":
#     main()

import json
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

MODEL_PATH = Path("models/crop_disease_mobilenetv2.keras")
CLASSES_PATH = Path("models/class_names.json")
IMG_SIZE = (160, 160)

st.set_page_config(page_title="Crop Leaf Disease Detector", page_icon="🌿", layout="centered")


@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASSES_PATH, "r") as f:
        class_names = json.load(f)
    return model, class_names


def format_label(raw_label: str) -> tuple[str, str]:
    parts = raw_label.split("___")
    crop = parts[0].replace("_", " ")
    condition = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown"
    return crop, condition


def predict(image: Image.Image, model, class_names: list[str]):
    img = image.convert("RGB").resize(IMG_SIZE)
    img_array = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
    preds = model.predict(img_array, verbose=0)[0]
    top_indices = np.argsort(preds)[::-1][:3]
    return [(class_names[i], float(preds[i])) for i in top_indices]


def main():
    st.title("🌿 Crop Leaf Disease Detector")
    st.write("Upload a clear image of a plant leaf to identify potential diseases.")

    if not MODEL_PATH.exists() or not CLASSES_PATH.exists():
        st.error("Model files not found. Run `python train.py` first.")
        st.stop()

    model, class_names = load_artifacts()
    uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Leaf Sample", use_container_width=True)

        if st.button("Analyze Leaf", type="primary"):
            with st.spinner("Analyzing..."):
                top_preds = predict(image, model, class_names)

            best_label, best_conf = top_preds[0]
            crop, condition = format_label(best_label)

            st.subheader("Diagnosis")
            if "healthy" in condition.lower():
                st.success(f"**Crop:** {crop} | **Status:** {condition} ({best_conf:.1%})")
            else:
                st.warning(f"**Crop:** {crop} | **Disease:** {condition} ({best_conf:.1%})")

            st.markdown("#### Top 3 Predictions")
            for raw_lbl, conf in top_preds:
                c_name, cond_name = format_label(raw_lbl)
                st.progress(conf, text=f"{c_name} — {cond_name}: {conf:.1%}")


if __name__ == "__main__":
    main()