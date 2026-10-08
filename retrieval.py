#Vector embedding similar search FAISS (Normalized)

import faiss
import numpy as np
import pickle


class VisualRetriever:

    def __init__(
        self,
        embeddings_path,
        metadata_path
    ):

        self.embeddings = np.load(
            embeddings_path
        ).astype("float32")

        with open(
            metadata_path,
            "rb"
        ) as f:
            self.metadata = pickle.load(f)

        dimension = self.embeddings.shape[1]

        self.index = faiss.IndexFlatIP(
            dimension
        )

        self.index.add(
            self.embeddings
        )

    def search(
        self,
        query_embedding,
        k=5
    ):

        query_embedding = np.asarray(
            [query_embedding]
        ).astype("float32")

        scores, indices = self.index.search(
            query_embedding,
            k
        )

        results = []

        for score, index in zip(
            scores[0],
            indices[0]
        ):

            results.append({
                "score": float(score),
                "metadata": self.metadata[index]
            })

        return results
