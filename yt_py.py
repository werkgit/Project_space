import subprocess
import os
import numpy as np
import cv2

from dataclasses import dataclass
from ultralytics import YOLOE

#Tokyo Shinjuku Crosswalk "232" for 1280x720  "270" for 1920x1080
YOUTUBE_URL = "https://www.youtube.com/watch?v=6dp-bvQ7RWo"

#Seoul Station Live "232" for 1280x720"
#YOUTUBE_URL = "https://www.youtube.com/watch?v=C3hW1VrwmNc"

#output at 31fps
WIDTH = 1280
HEIGHT = 720

#output only at 24fps
#WIDTH = 1920
#HEIGHT = 1080


# Force directory generation and verify creation
OUTPUT_DIR = "detected_frames"
#os.makedirs(OUTPUT_DIR, exist_ok=True)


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
#            stderr=subprocess.DEVNULL,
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
# Open-vocabulary YOLO detector
# -----------------------------------

class Detector:

    def __init__(self, model_path):

        self.model = YOLOE(model_path)

        self.classes = []

    def set_prompt(self, classes):

        self.classes = classes

        self.model.set_classes(classes)

    def detect(self, frame):

        results = self.model.track(
            frame,
            persist=True,
            verbose=False
        )

        # FIXED: Safely access the first index of the results list wrapper
        if not results or len(results) == 0:
            return []

        result = results[0]
        detections = []

        if getattr(result, 'boxes', None) is None:
            return detections

        boxes = result.boxes

        for i in range(len(boxes)):

            x1, y1, x2, y2 = (
                boxes.xyxy[i]
                .tolist()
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
# Get user prompt
# -----------------------------------

user_input = input(
    "What should I look for? "
)

classes = [
    x.strip()
    for x in user_input.split(",")
    if x.strip()
]

print("Looking for:", ", ".join(classes))


# -----------------------------------
# Load YOLOE model
# -----------------------------------

print("Loading YOLOE model...")

detector = Detector(
    "yoloe-26n-seg.pt"
)

detector.set_prompt(classes)

print("YOLOE ready.")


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

# Explicitly initialize the OpenCV display context
cv2.namedWindow("Open-Vocabulary Tracking", cv2.WINDOW_AUTOSIZE)

try:

    for frame in stream:
        
        frame_count += 1
        
        # Deep-copy frame to avoid metadata compression conflicts during writes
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

            # Write bounding box to the display array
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

            # Write text label string above the bounding box
            cv2.putText(
                annotated_frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        # Show every processed frame regardless of a positive object hit
        cv2.imshow(
            "Open-Vocabulary Tracking",
            annotated_frame
        )


        # Write matching frames out to file storage sequentially
#        if objects_found:
#            output_path = os.path.join(OUTPUT_DIR, f"frame_{frame_count:05d}.jpg")
#            success = cv2.imwrite(output_path, annotated_frame)
#            if success:
#                print(f" -> Saved annotated frame to: {output_path}")
#            else:
#                print(f" -> ERROR: Failed to save frame to disk at {output_path}")

        # Keep processing loop active via standard waitKey check
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    stream.close()
    cv2.destroyAllWindows()
