
#YOLOE Engine for searching  objects

from ultralytics import YOLOE

class Detector:

    def __init__(self):

        self.model = YOLOE(
            "yoloe-26s-seg.pt"
        )

        self.model.set_classes([
            "taxi",
            "car",
            "vehicle"
        ])

    def detect(self, frame):

        results = self.model.predict(
            frame,
            verbose=False
        )

        return results[0]

    def track(self, frame):

        results = self.model.track(
            frame,
            persist=True,
            verbose=False
        )

        return results[0]

