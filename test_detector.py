import cv2

from app.detector import Detector


detector = Detector()

image_path = "data/references/taxi/taxi 001.jpg"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(
        f"Could not read image: {image_path}"
    )

print("Image loaded:", image.shape)

result = detector.detect(image)

print("Result type:", type(result))

if result.boxes is None:
    print("No boxes object returned.")
else:
    print("Number of boxes:", len(result.boxes))

    if len(result.boxes) == 0:
        print("YOLOE found no objects.")

    else:
        print("Detected boxes:")

        for i, box in enumerate(result.boxes):

            coordinates = (
                box.xyxy[0]
                .cpu()
                .numpy()
            )

            confidence = (
                box.conf[0]
                .cpu()
                .item()
            )

            class_id = (
                box.cls[0]
                .cpu()
                .item()
            )

            print(
                f"Detection {i}: "
                f"box={coordinates}, "
                f"confidence={confidence:.3f}, "
                f"class_id={class_id}"
            )
