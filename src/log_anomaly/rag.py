import json
import pickle
from pathlib import Path

from src.log_anomaly.config import Settings


class KnowledgeBase:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedder = None

    def _get_embedder(self):
        if self.embedder is not None:
            return self.embedder
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            return None
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        return self.embedder

    def _load_documents(self) -> list[dict]:
        documents: list[dict] = []
        for path in sorted(self.settings.rag_dir.rglob("*")):
            if path.is_dir():
                continue
            text = self._read_file(path)
            for idx, chunk in enumerate(self._chunk_text(text)):
                documents.append(
                    {
                        "id": f"{path.name}:{idx}",
                        "source": str(path),
                        "text": chunk,
                    }
                )
        return documents

    def _read_file(self, path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        return path.read_text(encoding="utf-8", errors="ignore")

    def _chunk_text(self, text: str, chunk_size: int = 500) -> list[str]:
        text = " ".join(text.split())
        if not text:
            return []
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    def rebuild_index(self) -> int:
        embedder = self._get_embedder()
        documents = self._load_documents()
        if not documents:
            self.settings.knowledge_manifest_path.write_text("[]", encoding="utf-8")
            return 0

        self.settings.knowledge_manifest_path.write_text(json.dumps(documents, indent=2), encoding="utf-8")

        if embedder is None:
            from sklearn.feature_extraction.text import TfidfVectorizer

            vectorizer = TfidfVectorizer()
            vectorizer.fit([doc["text"] for doc in documents])
            with self.settings.tfidf_vectorizer_path.open("wb") as handle:
                pickle.dump(vectorizer, handle)
            return len(documents)

        import faiss
        import numpy as np

        vectors = embedder.encode([doc["text"] for doc in documents], convert_to_numpy=True)
        vectors = np.array(vectors).astype("float32")
        index = faiss.IndexFlatL2(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index, str(self.settings.faiss_index_path))
        return len(documents)

    def search(self, query: str, top_k: int | None = None) -> list[str]:
        if not self.settings.knowledge_manifest_path.exists():
            return []
        embedder = self._get_embedder()

        top_k = top_k or self.settings.top_k_rag
        manifest = json.loads(self.settings.knowledge_manifest_path.read_text(encoding="utf-8"))
        if not manifest:
            return []

        if embedder is None:
            if not self.settings.tfidf_vectorizer_path.exists():
                return []
            from sklearn.metrics.pairwise import cosine_similarity

            with self.settings.tfidf_vectorizer_path.open("rb") as handle:
                vectorizer = pickle.load(handle)
            doc_vectors = vectorizer.transform([entry["text"] for entry in manifest])
            query_vector = vectorizer.transform([query])
            similarities = cosine_similarity(query_vector, doc_vectors)[0]
            ranked_indices = similarities.argsort()[::-1][:top_k]
            return [
                f"{manifest[idx]['source']}: {manifest[idx]['text']}"
                for idx in ranked_indices
                if similarities[idx] > 0
            ]

        if not self.settings.faiss_index_path.exists():
            return []

        import faiss

        index = faiss.read_index(str(self.settings.faiss_index_path))
        query_vector = embedder.encode([query], convert_to_numpy=True).astype("float32")
        _, indices = index.search(query_vector, top_k)

        results = []
        for idx in indices[0]:
            if idx < len(manifest):
                entry = manifest[idx]
                results.append(f"{entry['source']}: {entry['text']}")
        return results
