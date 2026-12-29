import logging
import re
from threading import Lock

from langchain_text_splitters import MarkdownHeaderTextSplitter

from .config import DATA, ROOT

logger = logging.getLogger(__name__)
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"


class Policies:
    def __init__(self):
        splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("##", "section")])
        self.chunks = []
        for topic in ("return", "shipping", "warranty"):
            path = DATA / f"{topic}_policy.md"
            for doc in splitter.split_text(path.read_text(encoding="utf8")):
                self.chunks.append((topic, doc.metadata.get("section", ""), doc.page_content))
        self.index = None
        self.started = False
        self.lock = Lock()

    def initialize(self):
        with self.lock:
            if self.started:
                return
            self.started = True
            try:
                import faiss
                from sentence_transformers import SentenceTransformer

                local = ROOT / ".cache" / "MiniLM"
                model = str(local) if (local / "model.safetensors").exists() else MODEL_ID
                self.encoder = SentenceTransformer(model, local_files_only=True)
                vectors = self.encoder.encode(
                    [f"{t} {s} {body}" for t, s, body in self.chunks],
                    normalize_embeddings=True,
                )
                index = faiss.IndexFlatIP(vectors.shape[1])
                index.add(vectors)
                directory = ROOT / "vectorstore"
                directory.mkdir(exist_ok=True)
                faiss.write_index(index, str(directory / "policies.faiss"))
                self.index = index
            except Exception:
                logger.warning("Embeddings unavailable. Using policy text search.")

    def search(self, topic, question):
        self.initialize()
        words = set(re.findall(r"\w+", question.lower()))
        ids = sorted(range(len(self.chunks)), key=lambda i: len(
            words.intersection(self.chunks[i][2].lower().split())), reverse=True)
        if self.index is not None:
            try:
                vector = self.encoder.encode([question], normalize_embeddings=True)
                ids = self.index.search(vector, len(self.chunks))[1][0]
            except Exception:
                logger.warning("Vector search failed. Using policy text search.")
        matches = [self.chunks[i] for i in ids if self.chunks[i][0] == topic]
        specific = [body for _, section, body in matches if any(
            word.rstrip("s") == term.rstrip("s")
            for word in section.lower().split() if word != "and" for term in words)]
        return specific or [body for _, _, body in matches]


policies = Policies()
