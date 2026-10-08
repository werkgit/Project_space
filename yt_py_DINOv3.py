import subprocess
import os
import math
import sys
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import torchvision.transforms as TVT
import torchvision.transforms.functional as TVTF

from dataclasses import dataclass


#Tokyo Shinjuku Crosswalk "232" for 1280x720
YOUTUBE_URL = "https://www.youtube.com/watch?v=6dp-bvQ7RWo"

#Seoul Station Live "232" for 1280x720"
#YOUTUBE_URL = "https://www.youtube.com/watch?v=C3hW1VrwmNc"

WIDTH = 1280
HEIGHT = 720

DINOv3_REPO_DIR = "/home/ux640/live-visual-search/dinov3"

DINOv3_WEIGHTS = "/path/to/dinov3_vitl16_dinotxt_checkpoint.pth"
DINOv3_BACKBONE_WEIGHTS = "/path/to/dinov3_vitl16_checkpoint.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SEGMENTATION_SIZE = 512

OUTPUT_DIR = "detected_frames"
#os.makedirs(OUTPUT_DIR, exist_ok=True)


# -----------------------------------
# Detection representation
# -----------------------------------

@dataclass
class Detection:

    mask: np.ndarray
    class_id: int
    confidence: float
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
# DINOv3 open-vocabulary segmenter
# -----------------------------------

class Detector:

    def __init__(
        self,
        repo_dir,
        weights,
        backbone_weights,
        device
    ):

        #sys.path.append(repo_dir)

        from dinov3.hub.dinotxt import (
            dinov3_vitl16_dinotxt_tet1280d20h24l
        )

        self.device = device

        self.model, self.tokenizer = (
            dinov3_vitl16_dinotxt_tet1280d20h24l(
                weights=weights,
                backbone_weights=backbone_weights
            )
        )

        self.model = self.model.to(
            self.device,
            non_blocking=True
        )

        self.model.eval()

        self.tokenizer = self.tokenizer.tokenize

        self.classes = []

        self.text_features = None

    def set_prompt(self, classes):

        self.classes = classes

        text_features = []

        for class_name in classes:

            prompts = [
                f"a photo of a {class_name}.",
                f"a photo of the {class_name}.",
                f"a person or object that is a {class_name}.",
                f"a clear photo of a {class_name}.",
                f"a video frame containing a {class_name}."
            ]

            tokens = self.tokenizer(
                prompts
            ).to(
                self.device,
                non_blocking=True
            )

            with torch.no_grad():

                features = self.model.encode_text(
                    tokens
                )

            features = features[
                :,
                features.shape[1] // 2:
            ]

            features = F.normalize(
                features,
                p=2,
                dim=-1
            )

            features = features.mean(
                dim=0
            )

            features = F.normalize(
                features,
                p=2,
                dim=-1
            )

            text_features.append(
                features
            )

        self.text_features = torch.stack(
            text_features
        )

    def _prepare_frame(self, frame):

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = torch.from_numpy(
            rgb
        ).permute(
            2,
            0,
            1
        ).float()

        image = image / 255.0

        image = TVTF.resize(
            image,
            SEGMENTATION_SIZE,
            TVT.InterpolationMode.BICUBIC
        )

        image = TVTF.normalize(
            image,
            mean=[
                0.485,
                0.456,
                0.406
            ],
            std=[
                0.229,
                0.224,
                0.225
            ]
        )

        return image.to(
            self.device,
            non_blocking=True
        )

    def _encode_image(self, image):

        _, _, H, W = image.shape

        patch_size = (
            self.model
            .visual_model
            .backbone
            .patch_size
        )

        new_H = (
            math.ceil(H / patch_size)
            * patch_size
        )

        new_W = (
            math.ceil(W / patch_size)
            * patch_size
        )

        if (H, W) != (new_H, new_W):

            image = F.interpolate(
                image,
                size=(new_H, new_W),
                mode="bicubic",
                align_corners=False
            )

        _, _, h_i, w_i = image.shape

        _, _, patch_tokens = (
            self.model
            .visual_model
            .get_class_and_patch_tokens(
                image
            )
        )

        patch_features = patch_tokens.reshape(
            1,
            h_i // patch_size,
            w_i // patch_size,
            -1
        )

        return patch_features

    def detect(self, frame):

        if self.text_features is None:
            return []

        image = self._prepare_frame(
            frame
        )

        with torch.no_grad():

            patch_features = self._encode_image(
                image.unsqueeze(0)
            )

            patch_features = F.normalize(
                patch_features,
                p=2,
                dim=-1
            )

            similarity = torch.einsum(
                "cd,bhwd->bchw",
                self.text_features,
                patch_features
            )

            similarity = F.interpolate(
                similarity,
                size=(
                    frame.shape[0],
                    frame.shape[1]
                ),
                mode="bilinear",
                align_corners=False
            )

            probabilities = similarity.softmax(
                dim=1
            )

            confidence, class_ids = (
                probabilities.max(dim=1)
            )

        confidence = confidence[0].detach().cpu().numpy()
        class_ids = class_ids[0].detach().cpu().numpy()

        detections = []

        for class_id, label in enumerate(
            self.classes
        ):

            mask = (
                class_ids == class_id
            )

            class_confidence = (
                confidence[mask].mean()
                if np.any(mask)
                else 0.0
            )

            detections.append(
                Detection(
                    mask=mask,
                    class_id=class_id,
                    confidence=float(
                        class_confidence
                    ),
                    label=label
                )
            )

        return detections


# -----------------------------------
# Get YouTube stream URL
# -----------------------------------

command = [
    sys.executable,
    "-m",
    "yt_dlp",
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

print(
    "Looking for:",
    ", ".join(classes)
)


# -----------------------------------
# Load DINOv3 model
# -----------------------------------

print(
    "Loading DINOv3 model..."
)

detector = Detector(
    DINOv3_REPO_DIR,
    DINOv3_WEIGHTS,
    DINOv3_BACKBONE_WEIGHTS,
    DEVICE
)

detector.set_prompt(
    classes
)

print(
    "DINOv3 ready."
)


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

cv2.namedWindow(
    "DINOv3 Open-Vocabulary Segmentation",
    cv2.WINDOW_AUTOSIZE
)

try:

    for frame in stream:

        frame_count += 1

        annotated_frame = frame.copy()

        detections = detector.detect(
            annotated_frame
        )

        objects_found = False

        for detection in detections:

            if detection.confidence < 0.20:
                continue

            mask = detection.mask

            if not np.any(mask):
                continue

            objects_found = True

            print(
                f"[Frame {frame_count}] "
                f"{detection.label} "
                f"confidence="
                f"{detection.confidence:.2f}"
            )

            color = np.array(
                [0, 255, 0],
                dtype=np.uint8
            )

            overlay = np.zeros_like(
                annotated_frame
            )

            overlay[:] = color

            annotated_frame[mask] = (
                annotated_frame[mask] * 0.45
                +
                overlay[mask] * 0.55
            ).astype(
                np.uint8
            )

            contours, _ = cv2.findContours(
                mask.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            cv2.drawContours(
                annotated_frame,
                contours,
                -1,
                (0, 255, 0),
                2
            )

            ys, xs = np.where(mask)

            if len(xs) > 0:

                x1 = int(xs.min())
                y1 = int(ys.min())
                x2 = int(xs.max())
                y2 = int(ys.max())

                label = (
                    f"{detection.label} "
                    f"{detection.confidence:.2f}"
                )

                cv2.putText(
                    annotated_frame,
                    label,
                    (
                        x1,
                        max(y1 - 10, 20)
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        cv2.imshow(
            "DINOv3 Open-Vocabulary Segmentation",
            annotated_frame
        )

        # Write matching frames out to file storage sequentially
#        if objects_found:
#            output_path = os.path.join(
#                OUTPUT_DIR,
#                f"frame_{frame_count:05d}.jpg"
#            )
#
#            success = cv2.imwrite(
#                output_path,
#                annotated_frame
#            )
#
#            if success:
#                print(
#                    f" -> Saved annotated frame to: "
#                    f"{output_path}"
#                )
#            else:
#                print(
#                    f" -> ERROR: Failed to save frame "
#                    f"to disk at {output_path}"
#                )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    stream.close()
    cv2.destroyAllWindows()
