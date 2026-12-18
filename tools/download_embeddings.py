from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from app.config import get_settings

MODEL_FILES = [
    "config.json",
    "onnx/model.onnx",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
]


def main() -> None:
    settings = get_settings()
    options = {
        "repo_id": settings.embedding_model,
        "revision": settings.embedding_revision,
        "cache_dir": settings.embedding_cache_dir,
        "allow_patterns": MODEL_FILES,
    }
    try:
        snapshot_download(**options, local_files_only=True)
        print("Pinned embedding model is cached locally.")
    except LocalEntryNotFoundError:
        snapshot_download(**options)
        print("Downloaded pinned CPU embedding model.")


if __name__ == "__main__":
    main()
