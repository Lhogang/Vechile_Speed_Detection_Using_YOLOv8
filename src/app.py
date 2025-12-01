import streamlit as st
import cv2
import numpy as np
import tempfile
from ultralytics import YOLO
from sort import Sort

# --- Page config ---
st.set_page_config(
    page_title="Vehicle Speed Detection",
    page_icon="🚗",
    layout="wide",
)

# --- Sidebar for Inputs ---
st.sidebar.header("Settings")
uploaded_video = st.sidebar.file_uploader("Upload a video", type=["mp4", "avi"])
DISTANCE_METERS = st.sidebar.number_input(
    "Distance between two points (meters):",
    min_value=1.0,
    value=20.0,
    step=0.1
)

run_button = st.sidebar.button("🚀 Run Detection")

# --- Main title ---
st.title("🚦 Mithun Vehicle Speed Detection — Real-Time & Accurate")

# Placeholders
video_display = st.empty()
speed_summary = st.empty()

# --- Only run if button clicked and video uploaded ---
if run_button and uploaded_video is not None:

    # Save uploaded video temporarily
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded_video.read())
    video_path = tfile.name

    st.info("Processing video... Please wait.")

    # Vehicle and YOLO setup
    VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorbike, bus, truck
    PIXELS_TO_METERS = None
    vehicle_speeds = {}
    vehicle_history = {}

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    # Load YOLOv8 model and tracker
    model = YOLO("yolov8m.pt")
    tracker = Sort(max_age=10, min_hits=3, iou_threshold=0.3)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)[0]
        detections = []

        if results.boxes is not None:
            for box, cls_id, conf in zip(
                results.boxes.xyxy.cpu().numpy(),
                results.boxes.cls.cpu().numpy(),
                results.boxes.conf.cpu().numpy()
            ):
                if int(cls_id) in VEHICLE_CLASSES and float(conf) > 0.3:
                    x1, y1, x2, y2 = box
                    detections.append([x1, y1, x2, y2, float(conf)])

        dets = np.array(detections)
        tracked_objects = tracker.update(dets) if len(dets) > 0 else []

        for obj in tracked_objects:
            x1, y1, x2, y2, obj_id = obj
            obj_id = int(obj_id)
            center = ((x1 + x2) / 2, (y1 + y2) / 2)

            if PIXELS_TO_METERS is None:
                PIXELS_TO_METERS = DISTANCE_METERS / 300  # adjust scale

            # Calculate speed
            if obj_id in vehicle_speeds:
                prev_center = vehicle_speeds[obj_id]["center"]
                dx = center[0] - prev_center[0]
                dy = center[1] - prev_center[1]
                distance_pixels = np.sqrt(dx ** 2 + dy ** 2)
                speed_mps = (distance_pixels * PIXELS_TO_METERS) * fps
                speed_kph = speed_mps * 3.6
                vehicle_speeds[obj_id]["speed"] = (vehicle_speeds[obj_id]["speed"] * 0.7) + (speed_kph * 0.3)
                vehicle_speeds[obj_id]["center"] = center
            else:
                vehicle_speeds[obj_id] = {"center": center, "speed": 0.0}

            # Record history
            if obj_id not in vehicle_history:
                vehicle_history[obj_id] = []
            vehicle_history[obj_id].append(vehicle_speeds[obj_id]["speed"])

            # Draw on frame
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(frame, f"ID:{obj_id} {vehicle_speeds[obj_id]['speed']:.1f} km/h",
                        (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

        # Display video frame
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        video_display.image(frame_rgb, channels="RGB")

    cap.release()
    st.success(" Video processing completed!")

    # --- Professional summary display ---
    speed_summary.subheader("📊 Vehicle Speed Summary")
    for vid, speeds in vehicle_history.items():
        avg_speed = sum(speeds) / len(speeds)
        max_speed = max(speeds)

        col1, col2 = st.columns(2)
        with col1:
            st.metric(label=f"Vehicle {vid} Average Speed (km/h)", value=f"{avg_speed:.1f}")
        with col2:
            st.metric(label=f"Vehicle {vid} Max Speed (km/h)", value=f"{max_speed:.1f}")

elif uploaded_video is None:
    st.info("Please upload a video file to begin.")
 