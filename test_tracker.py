import cv2

from app.detector import Detector


detector = Detector()

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open camera.")


while True:

    success, frame = camera.read()

    if not success:
        break

    result = detector.track(frame)

    if result.boxes is not None:

        boxes = result.boxes

        print(
            "Number of detections:",
            len(boxes)
        )

        if boxes.id is not None:

            track_ids = (
                boxes.id
                .cpu()
                .numpy()
                .astype(int)
            )

            print(
                "Track IDs:",
                track_ids
            )

    cv2.imshow(
        "Tracking Test",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


camera.release()
cv2.destroyAllWindows()
