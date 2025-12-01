import math

class SpeedEstimator:
    def __init__(self, meters_per_pixel, fps):
        self.mpp = meters_per_pixel
        self.fps = fps

    def compute_speed_kmh(self, history):
        if len(history)<2: return 0.0
        (f0,p0),(f1,p1) = history[0], history[-1]
        dx, dy = p1[0]-p0[0], p1[1]-p0[1]
        dist_m = math.hypot(dx,dy)*self.mpp
        dt = (f1-f0)/self.fps
        return (dist_m/dt)*3.6 if dt>0 else 0.0
