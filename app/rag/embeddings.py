from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download
from huggingface_hub.utils import disable_progress_bars
from tokenizers import Tokenizer

from app.config import get_settings

disable_progress_bars()


class Embedder:
    model_name: str
    revision: str
    dimensions: int

    def count_tokens(self, text: str) -> int:
        raise NotImplementedError

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


class E5Embedder(Embedder):
    def __init__(self, cache_dir: str | None = None):
        settings = get_settings()
        self.model_name = settings.embedding_model
        self.revision = settings.embedding_revision
        self.dimensions = settings.embedding_dimensions
        cache = Path(cache_dir or settings.embedding_cache_dir).expanduser()
        cache.mkdir(parents=True, exist_ok=True)
        self.model_dir = Path(
            snapshot_download(
                repo_id=self.model_name,
                revision=self.revision,
                cache_dir=str(cache),
                local_files_only=True,
                allow_patterns=[
                    "config.json",
                    "onnx/model.onnx",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "sentencepiece.bpe.model",
                ],
            )
        )
        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        pad_token_id = self.tokenizer.token_to_id("<pad>")
        if pad_token_id is None:
            raise ValueError("E5 tokenizer does not define a padding token")
        self.tokenizer.enable_padding(pad_id=pad_token_id, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.model_dir / "onnx" / "model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        if self.session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("Embedding model must use the CPU ONNX provider")

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=True).ids)

    def _embed(self, texts: list[str], prefix: str) -> list[list[float]]:
        if not texts:
            return []
        encoded_texts = [prefix + text for text in texts]
        lengths = [self.count_tokens(text) for text in encoded_texts]
        if max(lengths) > 512:
            raise ValueError("Text exceeds E5's 512-token limit; split it before embedding")
        encoded = self.tokenizer.encode_batch(encoded_texts, add_special_tokens=True)
        encoded_inputs = {
            "input_ids": np.asarray([item.ids for item in encoded], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in encoded], dtype=np.int64),
            "token_type_ids": np.asarray([item.type_ids for item in encoded], dtype=np.int64),
        }
        input_names = {item.name for item in self.session.get_inputs()}
        feeds = {
            name: np.asarray(value, dtype=np.int64)
            for name, value in encoded_inputs.items()
            if name in input_names
        }
        for name in input_names - feeds.keys():
            if name == "token_type_ids":
                feeds[name] = np.zeros_like(feeds["input_ids"])
            else:
                raise ValueError(f"ONNX model requires unsupported input: {name}")
        last_hidden_state = self.session.run(None, feeds)[0].astype(np.float32)
        mask = encoded_inputs["attention_mask"].astype(np.float32)[..., None]
        pooled = (last_hidden_state * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        norms = np.linalg.norm(pooled, ord=2, axis=1, keepdims=True)
        normalized = pooled / np.clip(norms, 1e-12, None)
        if normalized.ndim != 2 or normalized.shape[1] != self.dimensions:
            raise ValueError("Embedding model returned an unexpected vector dimension")
        if not np.isfinite(normalized).all():
            raise ValueError("Embedding model returned non-finite values")
        return normalized.tolist()

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        # Search is bounded separately; the original user message is never truncated.
        bounded = []
        for text in texts:
            while self.count_tokens("query: " + text) > 512:
                text = text[: max(1, len(text) * 3 // 4)]
            bounded.append(text)
        return self._embed(bounded, "query: ")

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "passage: ")


@lru_cache(maxsize=1)
def get_embedder() -> E5Embedder:
    return E5Embedder()
