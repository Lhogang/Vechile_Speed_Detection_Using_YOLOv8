import cv2
import pandas as pd

def draw_annotations(frame, tracks, estimator):
    for tr in tracks:
        x1,y1,x2,y2 = tr['bbox']
        speed = estimator.compute_speed_kmh(tr['history'])
        label = f"ID {tr['id']} {speed:.1f} km/h"
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(frame,label,(x1,y1-5),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),1)
    return frame

def save_csv(rows, path):
    df = pd.DataFrame(rows, columns=['object_id','frame_idx','speed_kmh'])
    df.to_csv(path,index=False)
