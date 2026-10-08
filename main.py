import cv2
from PIL import Image

from app.detector import Detector
from app.embedder import ImageEmbedder
from app.retrieval import VisualRetriever


def main():

    detector = Detector()

    embedder = ImageEmbedder()

    retriever = VisualRetriever(
        "data/index/embeddings.npy",
        "data/index/metadata.pkl"
    )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Could not open camera.")
        return

    THRESHOLD = 0.80

    while True:

        success, frame = camera.read()

        if not success:
            print("Could not read frame.")
            break

        result = detector.detect(frame)

        if result.boxes is not None:

            for box in result.boxes.xyxy:

                x1, y1, x2, y2 = (
                    box.cpu()
                    .numpy()
                    .astype(int)
                )

                # Keep coordinates inside the image.
                height, width = frame.shape[:2]

                x1 = max(0, min(x1, width - 1))
                x2 = max(0, min(x2, width - 1))
                y1 = max(0, min(y1, height - 1))
                y2 = max(0, min(y2, height - 1))

                if x2 <= x1 or y2 <= y1:
                    continue

                crop = frame[
                    y1:y2,
                    x1:x2
                ]

                if crop.size == 0:
                    continue

                crop_rgb = cv2.cvtColor(
                    crop,
                    cv2.COLOR_BGR2RGB
                )

                image = Image.fromarray(
                    crop_rgb
                )

                embedding = embedder.encode_image(
                    image
                )

                matches = retriever.search(
                    embedding,
                    k=3
                )

                if not matches:
                    continue

                best = matches[0]

                score = best["score"]

                if score >= THRESHOLD:

                    filename = best["metadata"]["filename"]

                    label = (
                        f"MATCH {score:.2f} "
                        f"{filename}"
                    )

                    color = (
                        0,
                        255,
                        0
                    )

                else:

                    label = (
                        f"unknown {score:.2f}"
                    )

                    color = (
                        0,
                        0,
                        255
                    )

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

        cv2.imshow(
            "Live Visual Search",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
