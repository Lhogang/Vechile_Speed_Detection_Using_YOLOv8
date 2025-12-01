import cv2, yaml, os
from detector import Detector
from sort_tracker import SortTracker
from speed_estimator import SpeedEstimator
from utils import draw_annotations, save_csv

def process_video(cfg):
    cap = cv2.VideoCapture(cfg['video_path'])
    fps = cfg.get('fps', cap.get(cv2.CAP_PROP_FPS))
    detector = Detector(cfg['model'], cfg['detection_confidence'], cfg['classes_to_track'])
    tracker = SortTracker(**cfg['tracker'])
    estimator = SpeedEstimator(cfg['meters_per_pixel'], fps)

    os.makedirs(cfg['output_dir'], exist_ok=True)
    output_video = os.path.join(cfg['output_dir'],'annotated.mp4')
    output_csv = os.path.join(cfg['output_dir'],'speeds.csv')
    width,height = int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter(output_video, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width,height))
    rows = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret: break
        dets = detector.detect(frame)
        tracks = tracker.update(dets, frame_idx)
        for tr in tracks:
            speed = estimator.compute_speed_kmh(tr['history'])
            rows.append([tr['id'], frame_idx, round(speed,2)])
        annotated = draw_annotations(frame, tracks, estimator)
        out.write(annotated)
        frame_idx += 1

    cap.release()
    out.release()
    save_csv(rows, output_csv)
    print(f"Done! Video: {output_video}, CSV: {output_csv}")

if __name__=='__main__':
    cfg = yaml.safe_load(open('config.yaml'))
    process_video(cfg)
