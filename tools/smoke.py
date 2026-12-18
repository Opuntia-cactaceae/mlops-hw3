"""Check the public health endpoints without mutating application state."""

import json
import os
import urllib.error
import urllib.request


def main() -> None:
    api_port = os.getenv("HW3_API_PORT", "8000")
    for path in ("/health",):
        request = urllib.request.Request(f"http://127.0.0.1:{api_port}{path}")
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                body = json.loads(response.read())
                if response.status != 200 or body.get("status") != "ok":
                    raise SystemExit(f"{path} unhealthy: HTTP {response.status} {body}")
                print(f"{path}: PASS")
        except urllib.error.URLError as error:
            raise SystemExit(f"{path} unavailable: {error.reason}") from error


if __name__ == "__main__":
    main()
