#SIgLIP2 Image-Embedder tool

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModel


class ImageEmbedder:

    def __init__(
        self,
        model_name="google/siglip2-base-patch16-512"
    ):
        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        self.processor = AutoProcessor.from_pretrained(
            model_name
        )

        self.model = AutoModel.from_pretrained(
            model_name
        ).to(self.device).eval()

    @torch.no_grad()
    def encode_image(self, image: Image.Image):

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        ).to(self.device)

        outputs = self.model.get_image_features(
            **inputs
        )

        # Some Transformers versions return a model-output
        # object instead of the actual feature tensor.
        if hasattr(outputs, "pooler_output"):
            embedding = outputs.pooler_output
        elif hasattr(outputs, "last_hidden_state"):
            embedding = outputs.last_hidden_state[:, 0]
        else:
            embedding = outputs

        embedding = torch.nn.functional.normalize(
            embedding,
            dim=-1
        )

        return embedding.cpu().numpy()[0]

