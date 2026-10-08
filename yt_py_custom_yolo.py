import cv2
import numpy as np
import subprocess

from dataclasses import dataclass
from ultralytics import YOLO

#Tokyo Shinjuku Crosswalk
YOUTUBE_URL = "https://www.youtube.com/watch?v=6dp-bvQ7RWo"

WIDTH = 1280
HEIGHT = 720

# Force directory generation and verify creation
OUTPUT_DIR = "detected_frames"


# -----------------------------------
# Detection representation
# -----------------------------------

@dataclass
class Detection:

    bbox: tuple[int, int, int, int]
    class_id: int
    confidence: float
    track_id: int | None
    label: str


# -----------------------------------
# Video frame source
# -----------------------------------

class FrameSource:

    def __init__(self, stream_url, width, height):

        self.width = width
        self.height = height
        self.frame_size = width * height * 3

        ffmpeg_command = [
            "ffmpeg",
            "-i", stream_url,
            "-vf", f"scale={width}:{height}",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-an",
            "-"
        ]

        self.process = subprocess.Popen(
            ffmpeg_command,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=10**8,
        )

    def read_frame(self):

        raw_frame = self.process.stdout.read(
            self.frame_size
        )

        if len(raw_frame) != self.frame_size:
            return None

        frame = np.frombuffer(
            raw_frame,
            dtype=np.uint8
        ).reshape(
            (self.height, self.width, 3)
        )

        return frame

    def __iter__(self):

        while True:

            frame = self.read_frame()

            if frame is None:
                break

            yield frame

    def close(self):

        self.process.terminate()
        self.process.wait()


# -----------------------------------
# YOLO taxi detector
# -----------------------------------

class Detector:

    def __init__(self, model_path):

        self.model = YOLO(model_path)

        self.classes = ["taxi"]

    def detect(self, frame):

        results = self.model.track(
            frame,
            persist=True,
            conf=0.5,
            verbose=False
        )

        if not results or len(results) == 0:
            return []

        result = results[0]
        detections = []

        if getattr(result, "boxes", None) is None:
            return detections

        boxes = result.boxes

        for i in range(len(boxes)):

            x1, y1, x2, y2 = (
                boxes.xyxy[i].tolist()
            )

            class_id = int(
                boxes.cls[i].item()
            )

            confidence = float(
                boxes.conf[i].item()
            )

            track_id = None

            if boxes.id is not None:

                track_id = int(
                    boxes.id[i].item()
                )

            label = self.classes[class_id]

            detections.append(
                Detection(
                    bbox=(
                        int(x1),
                        int(y1),
                        int(x2),
                        int(y2)
                    ),
                    class_id=class_id,
                    confidence=confidence,
                    track_id=track_id,
                    label=label
                )
            )

        return detections


# -----------------------------------
# Get YouTube stream URL
# -----------------------------------

command = [
    "yt-dlp",
    "-f", "232",
    "-g",
    YOUTUBE_URL,
]

print("Getting YouTube stream URL...")

stream_url = subprocess.check_output(
    command,
    text=True
).strip()

print("Stream URL obtained.")


# -----------------------------------
# Load YOLO model
# -----------------------------------

print("Loading YOLO taxi model...")

detector = Detector(
    "/home/ux640/live-visual-search/yolo_env/taxi_yolo_detections/runs/detect/train-8/weights/best.pt"
)

print("YOLO taxi detector ready.")


# -----------------------------------
# Create video source
# -----------------------------------

stream = FrameSource(
    stream_url,
    WIDTH,
    HEIGHT
)


# -----------------------------------
# Process video
# -----------------------------------

frame_count = 0

cv2.namedWindow("Taxi Tracking", cv2.WINDOW_AUTOSIZE)

try:

    for frame in stream:

        frame_count += 1

        annotated_frame = frame.copy()
        detections = detector.detect(annotated_frame)

        objects_found = len(detections) > 0

        for detection in detections:

            print(
                f"[Frame {frame_count}] {detection.label} "
                f"ID={detection.track_id} "
                f"confidence={detection.confidence:.2f} "
                f"bbox={detection.bbox}"
            )

            x1, y1, x2, y2 = detection.bbox

            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            label = (
                f"{detection.label} "
                f"ID:{detection.track_id} "
                f"{detection.confidence:.2f}"
            )

            cv2.putText(
                annotated_frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        cv2.imshow(
            "Taxi Tracking",
            annotated_frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    stream.close()
    cv2.destroyAllWindows()
