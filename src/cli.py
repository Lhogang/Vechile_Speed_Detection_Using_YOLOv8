# cli.py
import argparse
import yaml
from src.main import process_video

def main():
    parser = argparse.ArgumentParser(description="Vehicle Speed Detection System CLI")
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config YAML file')
    parser.add_argument('--video', type=str, help='Override video path from config')
    parser.add_argument('--output', type=str, help='Override output directory from config')
    parser.add_argument('--model', type=str, help='Override YOLO model path')
    parser.add_argument('--meters_per_pixel', type=float, help='Override meters per pixel')
    parser.add_argument('--fps', type=int, help='Override FPS')
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))

    # Override parameters if provided
    if args.video: cfg['video_path'] = args.video
    if args.output: cfg['output_dir'] = args.output
    if args.model: cfg['model'] = args.model
    if args.meters_per_pixel: cfg['meters_per_pixel'] = args.meters_per_pixel
    if args.fps: cfg['fps'] = args.fps

    process_video(cfg)

if __name__ == "__main__":
    main()
