from ultralytics import YOLO
import argparse
import os
import cv2

def main():
    model = YOLO("/cluster/home/bragehk/Mamba-YOLO/output_dir/Combined/mambayolo3/weights/best.pt")

    results = model("/cluster/home/bragehk/Mamba-YOLO/Poles2025/RoadPoles-MSJ/20250319_083810/2205796144.jpg", imgsz=1920)

    result = results[0]
    annotated_image = result.plot()
    cv2.imwrite('output-mamba-yolo4.jpg', annotated_image)


if __name__ == "__main__":
    main()
