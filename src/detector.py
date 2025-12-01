import os
import cv2
import numpy as np
import csv
from ultralytics import YOLO
from sort import Sort

# ------------------ Configuration ------------------
os.environ["CUDA_VISIBLE_DEVICES"] = ""

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_FOLDER = os.path.join(PROJECT_ROOT, "sample_videos")
OUTPUT_FOLDER = os.path.join(PROJECT_ROOT, "output_videos")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

model = YOLO("yolov8m.pt")  # Pre-trained medium model for accuracy
tracker = Sort(max_age=10, min_hits=3, iou_threshold=0.3)

PIXELS_TO_METERS = 0.05
DEFAULT_FPS = 30
VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorbike, bus, truck

video_files = [f for f in os.listdir(VIDEO_FOLDER) if f.lower().endswith(".mp4")]

if not video_files:
    print(f"No .mp4 videos found in {VIDEO_FOLDER}")
else:
    for video_file in video_files:
        video_path = os.path.join(VIDEO_FOLDER, video_file)
        print(f"\nProcessing: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Failed to open {video_file}")
            continue

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS

        output_video_path = os.path.join(OUTPUT_FOLDER, f"speed_{video_file}")
        output_csv_path = os.path.join(OUTPUT_FOLDER, f"speed_{os.path.splitext(video_file)[0]}.csv")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

        vehicle_speeds = {}
        csv_data = []

        frame_number = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_number += 1

            results = model(frame, verbose=False)[0]
            detections = []

            if results.boxes is not None:
                for box, cls_id, conf in zip(results.boxes.xyxy.cpu().numpy(),
                                             results.boxes.cls.cpu().numpy(),
                                             results.boxes.conf.cpu().numpy()):
                    class_id = int(cls_id)
                    confidence = float(conf)
                    if class_id in VEHICLE_CLASSES and confidence > 0.3:
                        x1, y1, x2, y2 = box
                        detections.append([x1, y1, x2, y2, confidence])

            dets = np.array(detections)
            tracked_objects = tracker.update(dets) if len(dets) > 0 else []

            for obj in tracked_objects:
                x1, y1, x2, y2, obj_id = obj
                obj_id = int(obj_id)
                center = ((x1 + x2) / 2, (y1 + y2) / 2)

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

                # Draw box and speed
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(frame, f"ID:{obj_id} {vehicle_speeds[obj_id]['speed']:.1f} km/h",
                            (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                # Add to CSV data
                csv_data.append([frame_number, obj_id, vehicle_speeds[obj_id]["speed"]])

            out.write(frame)

        # Save CSV
        with open(output_csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Frame", "Vehicle_ID", "Speed_kph"])
            writer.writerows(csv_data)

        cap.release()
        out.release()
        print(f"Saved annotated video to: {output_video_path}")
        print(f"Saved speed CSV to: {output_csv_path}")

    print("\nAll videos processed successfully!")
