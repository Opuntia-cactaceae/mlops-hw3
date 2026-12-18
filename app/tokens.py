"""Local token estimates. Never download a tokenizer during a request or test."""

import hashlib
import os
import tempfile
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _encoding():
    url = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
    cache = Path(
        os.environ.get("TIKTOKEN_CACHE_DIR", Path(tempfile.gettempdir()) / "data-gym-cache")
    )
    if not (cache / hashlib.sha1(url.encode()).hexdigest()).is_file():
        return None
    import tiktoken

    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    encoding = _encoding()
    return len(encoding.encode(text)) if encoding else (len(text.encode("utf-8")) + 3) // 4
