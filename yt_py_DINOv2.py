import subprocess
import os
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
# YOUTUBE_URL = "https://www.youtube.com/watch?v=C3hW1VrwmNc"

WIDTH = 1280
HEIGHT = 720

DINOv2_MODEL = "dinov2_vitb14"

REFERENCE_DIR = "reference_images"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SEGMENTATION_SIZE = 512

OUTPUT_DIR = "detected_frames"
# os.makedirs(OUTPUT_DIR, exist_ok=True)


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
# DINOv2 segmenter
# -----------------------------------

class Detector:

    def __init__(
        self,
        model_name,
        reference_dir,
        device
    ):

        self.device = device

        print(
            f"Loading DINOv2 model: {model_name}"
        )

        self.model = torch.hub.load(
            "facebookresearch/dinov2",
            model_name
        )

        self.model = self.model.to(
            self.device,
            non_blocking=True
        )

        self.model.eval()

        self.reference_dir = reference_dir

        self.classes = []

        self.class_features = None

        self._load_reference_images()

    def _prepare_image(self, frame):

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

        with torch.no_grad():

            features = self.model.forward_features(
                image
            )

        patch_features = features[
            "x_norm_patchtokens"
        ]

        return patch_features

    def _encode_reference(self, image):

        image = self._prepare_image(
            image
        )

        patch_features = self._encode_image(
            image.unsqueeze(0)
        )

        feature = patch_features.mean(
            dim=1
        )

        feature = F.normalize(
            feature,
            p=2,
            dim=-1
        )

        return feature[0]

    def _load_reference_images(self):

        if not os.path.isdir(
            self.reference_dir
        ):

            raise RuntimeError(
                f"Reference directory does not exist: "
                f"{self.reference_dir}"
            )

        class_names = sorted(
            [
                name
                for name in os.listdir(
                    self.reference_dir
                )
                if os.path.isdir(
                    os.path.join(
                        self.reference_dir,
                        name
                    )
                )
            ]
        )

        if not class_names:

            raise RuntimeError(
                f"No class directories found inside "
                f"{self.reference_dir}"
            )

        self.classes = class_names

        class_features = []

        print(
            "Loading reference images..."
        )

        for class_name in self.classes:

            class_dir = os.path.join(
                self.reference_dir,
                class_name
            )

            image_files = sorted(
                [
                    os.path.join(
                        class_dir,
                        filename
                    )
                    for filename in os.listdir(
                        class_dir
                    )
                    if filename.lower().endswith(
                        (
                            ".jpg",
                            ".jpeg",
                            ".png",
                            ".webp"
                        )
                    )
                ]
            )

            if not image_files:

                raise RuntimeError(
                    f"No reference images found for "
                    f"class: {class_name}"
                )

            features = []

            print(
                f"  {class_name}: "
                f"{len(image_files)} reference images"
            )

            for image_path in image_files:

                image = cv2.imread(
                    image_path
                )

                if image is None:

                    print(
                        f"  Warning: could not read "
                        f"{image_path}"
                    )

                    continue

                feature = self._encode_reference(
                    image
                )

                features.append(
                    feature
                )

            if not features:

                raise RuntimeError(
                    f"Could not encode any reference "
                    f"images for {class_name}"
                )

            prototype = torch.stack(
                features
            ).mean(
                dim=0
            )

            prototype = F.normalize(
                prototype,
                p=2,
                dim=0
            )

            class_features.append(
                prototype
            )

        self.class_features = torch.stack(
            class_features
        )

        print(
            "DINOv2 reference database ready."
        )

        print(
            "Classes:",
            ", ".join(self.classes)
        )

    def detect(self, frame):

        if self.class_features is None:

            return []

        image = self._prepare_image(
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
                "cd,bnd->bcn",
                self.class_features,
                patch_features
            )

            num_patches = similarity.shape[-1]

            grid_size = int(
                num_patches ** 0.5
            )

            if (
                grid_size * grid_size
                != num_patches
            ):

                return []

            similarity = similarity.reshape(
                1,
                len(self.classes),
                grid_size,
                grid_size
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

            confidence, class_ids = (
                similarity.max(dim=1)
            )

        confidence = confidence[0]
        class_ids = class_ids[0]

        confidence = confidence.detach().cpu().numpy()
        class_ids = class_ids.detach().cpu().numpy()

        detections = []

        for class_id, label in enumerate(
            self.classes
        ):

            mask = (
                class_ids == class_id
            )

            if np.any(mask):

                class_confidence = (
                    confidence[mask].mean()
                )

            else:

                class_confidence = 0.0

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

print(
    "Getting YouTube stream URL..."
)

stream_url = subprocess.check_output(
    command,
    text=True
).strip()

print(
    "Stream URL obtained."
)

# -----------------------------------
# Load DINOv2 model
# -----------------------------------

print(
    "Loading DINOv2 model and reference images..."
)

detector = Detector(
    DINOv2_MODEL,
    REFERENCE_DIR,
    DEVICE
)

print(
    "DINOv2 ready."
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
    "DINOv2 Reference Segmentation",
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

            ys, xs = np.where(
                mask
            )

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
            "DINOv2 Reference Segmentation",
            annotated_frame
        )

        # if objects_found:
        #     output_path = os.path.join(
        #         OUTPUT_DIR,
        #         f"frame_{frame_count:05d}.jpg"
        #     )
        #
        #     success = cv2.imwrite(
        #         output_path,
        #         annotated_frame
        #     )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    stream.close()
    cv2.destroyAllWindows()
