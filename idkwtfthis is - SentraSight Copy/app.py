import streamlit as st
import requests
import base64
import json
import time
from PIL import Image
import io

st.set_page_config(page_title="Vision & Face Recognition Control Panel", layout="wide")

FACEREC_URL = "http://localhost:8080"
VISION_URL = "http://localhost:8081"


def check_services():
    facerec_status = {"running": False}
    vision_status = {"running": False}

    try:
        r = requests.get(f"{FACEREC_URL}/status", timeout=2)
        facerec_status = r.json()
    except:
        pass

    try:
        r = requests.get(f"{VISION_URL}/status", timeout=2)
        vision_status = r.json()
    except:
        pass

    return facerec_status, vision_status


def analyze_image(image_b64):
    try:
        r = requests.post(
            f"{VISION_URL}/analyze", json={"image": image_b64}, timeout=10
        )
        return r.json()
    except Exception as e:
        return {"status": "error", "message": str(e)}


def recognize_face(image_b64):
    try:
        r = requests.post(
            f"{FACEREC_URL}/recognize", json={"image": image_b64}, timeout=10
        )
        return r.json()
    except Exception as e:
        return {"status": "error", "message": str(e)}


def upload_images(name, images):
    try:
        r = requests.post(
            f"{FACEREC_URL}/upload", json={"name": name, "images": images}, timeout=30
        )
        return r.json()
    except Exception as e:
        return {"status": "error", "message": str(e)}


def train_model(session_id):
    try:
        r = requests.post(
            f"{FACEREC_URL}/train", json={"session_id": session_id}, timeout=60
        )
        return r.json()
    except Exception as e:
        return {"status": "error", "message": str(e)}


st.title("Vision & Face Recognition Control Panel")

col1, col2 = st.columns(2)

with col1:
    st.header("Face Recognition Server")
    if st.button("Refresh Status"):
        st.rerun()

    facerec_status, vision_status = check_services()

    if facerec_status.get("running"):
        st.success("Face Recognition Server: Online")
        st.write(f"**GPU**: {facerec_status.get('gpu_name', 'N/A')}")
        st.write(f"**Models**: {len(facerec_status.get('models', []))}")
        if facerec_status.get("models"):
            st.write("**Known Faces**:", ", ".join(facerec_status["models"]))
    else:
        st.error("Face Recognition Server: Offline (run facerec.py)")

with col2:
    st.header("Vision Analysis Server")

    if vision_status.get("running"):
        st.success("Vision Server: Online")
        st.write(f"**GPU**: {vision_status.get('gpu_name', 'N/A')}")
        st.write(f"**Confidence Threshold**: {vision_status.get('threshold', 'N/A')}")
    else:
        st.error("Vision Server: Offline (run vision.py)")

st.divider()

tab1, tab2, tab3 = st.tabs(
    ["Single Image Analysis", "Train New Face", "Batch Processing"]
)

with tab1:
    st.subheader("Analyze Image")
    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        col1, col2 = st.columns(2)

        with col1:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)

        with col2:
            img_bytes = uploaded_file.getvalue()
            img_b64 = base64.b64encode(img_bytes).decode()

            if st.button("Analyze Scene", type="primary"):
                with st.spinner("Analyzing scene..."):
                    vision_result = analyze_image(img_b64)

                with st.spinner("Recognizing faces..."):
                    face_result = recognize_face(img_b64)

                st.subheader("Vision Analysis")
                if vision_result.get("status") == "success":
                    st.write(
                        f"**Description**: {vision_result.get('description', 'N/A')}"
                    )
                    st.write(
                        f"**Person Count**: {vision_result.get('person_count', 0)}"
                    )
                    st.write(
                        f"**Weapons Detected**: {vision_result.get('has_weapons', False)}"
                    )
                    st.write(
                        f"**Threat Level**: {vision_result.get('threat_level', 'N/A')}"
                    )

                    if vision_result.get("persons"):
                        st.write("**People Detected**:")
                        for p in vision_result["persons"]:
                            st.write(
                                f"  - Position: {p['position']}, Distance: {p['distance']}, Confidence: {p['confidence']:.2f}"
                            )

                    if vision_result.get("weapons"):
                        st.write("**Weapons Detected**:")
                        for w in vision_result["weapons"]:
                            st.write(
                                f"  - {w['item']} at {w['position']}, Confidence: {w['confidence']:.2f}"
                            )
                else:
                    st.error(f"Error: {vision_result.get('message', 'Unknown error')}")

                st.subheader("Face Recognition")
                if face_result.get("status") == "success":
                    result = face_result.get("result", {})
                    st.write(f"**Name**: {result.get('name', 'Unknown')}")
                    st.write(f"**Confidence**: {result.get('confidence', 0):.3f}")
                    st.write(f"**Is Known**: {result.get('is_known', False)}")
                else:
                    st.warning(
                        f"No face detected or error: {face_result.get('message', '')}"
                    )

with tab2:
    st.subheader("Train New Face Model")

    person_name = st.text_input("Person Name", placeholder="Enter name...")
    training_images = st.file_uploader(
        "Upload Training Images (5-10 recommended)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )

    if training_images:
        st.write(f"Selected {len(training_images)} images")
        for img in training_images[:5]:
            st.image(img, width=100)
        if len(training_images) > 5:
            st.write(f"... and {len(training_images) - 5} more")

    if st.button(
        "Train Model", type="primary", disabled=not (person_name and training_images)
    ):
        if not person_name.strip():
            st.error("Please enter a name")
        elif len(training_images) < 1:
            st.error("Please upload at least 1 image")
        else:
            with st.spinner("Uploading images..."):
                images_b64 = []
                for img_file in training_images:
                    img_bytes = img_file.getvalue()
                    images_b64.append(base64.b64encode(img_bytes).decode())

                upload_result = upload_images(person_name.strip(), images_b64)

                if upload_result.get("status") == "success":
                    session_id = upload_result.get("session_id")
                    st.success(f"Uploaded {len(training_images)} images. Training...")

                    with st.spinner("Training model... This may take a moment."):
                        train_result = train_model(session_id)

                    if train_result.get("status") == "success":
                        st.success(f"Model trained successfully for {person_name}!")
                        st.rerun()
                    else:
                        st.error(
                            f"Training failed: {train_result.get('message', 'Unknown error')}"
                        )
                else:
                    st.error(
                        f"Upload failed: {upload_result.get('message', 'Unknown error')}"
                    )

with tab3:
    st.subheader("Batch Processing")

    batch_images = st.file_uploader(
        "Upload Multiple Images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )

    if batch_images and st.button("Process All Images"):
        progress_bar = st.progress(0)
        status_text = st.empty()

        results = []
        for i, img_file in enumerate(batch_images):
            status_text.text(f"Processing {i + 1}/{len(batch_images)}: {img_file.name}")

            img_bytes = img_file.getvalue()
            img_b64 = base64.b64encode(img_bytes).decode()

            vision_result = analyze_image(img_b64)
            face_result = recognize_face(img_b64)

            results.append(
                {
                    "filename": img_file.name,
                    "vision": vision_result,
                    "face": face_result,
                }
            )

            progress_bar.progress((i + 1) / len(batch_images))

        status_text.text("Complete!")

        st.subheader("Results")
        for r in results:
            with st.expander(f"📄 {r['filename']}"):
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Vision Analysis**")
                    if r["vision"].get("status") == "success":
                        st.write(f"Persons: {r['vision'].get('person_count', 0)}")
                        st.write(f"Weapons: {r['vision'].get('has_weapons', False)}")
                        st.write(
                            f"Description: {r['vision'].get('description', 'N/A')}"
                        )
                    else:
                        st.write("Error")

                with col2:
                    st.write("**Face Recognition**")
                    if r["face"].get("status") == "success":
                        st.write(
                            f"Name: {r['face'].get('result', {}).get('name', 'Unknown')}"
                        )
                        st.write(
                            f"Confidence: {r['face'].get('result', {}).get('confidence', 0):.3f}"
                        )
                    else:
                        st.write("No face detected")

st.divider()
st.caption(
    "Ensure both facerec.py (port 8080) and vision.py (port 8081) are running before using this interface."
)
