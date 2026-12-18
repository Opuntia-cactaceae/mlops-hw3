import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

api_port = os.getenv("HW3_API_PORT", "8000")
for name, url in (("API", f"http://127.0.0.1:{api_port}/health"),):
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            payload = json.loads(response.read())
        status = payload.get("status")
        if status != "ok":
            print(f"{name}: FAIL {payload}")
            sys.exit(1)
        print(f"{name}: PASS {payload}")
    except (urllib.error.URLError, TimeoutError) as error:
        print(f"{name}: FAIL ({type(error).__name__})")
        sys.exit(1)

probe = None
for _ in range(15):
    probe = subprocess.run(
        [
            "docker",
            "compose",
            "exec",
            "-T",
            "api",
            "python",
            "-c",
            "import urllib.request; print(urllib.request.urlopen('http://nimbusdesk:8081/health', timeout=3).read().decode())",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode == 0:
        break
    time.sleep(2)
if probe is None or probe.returncode:
    print("NimbusDesk: FAIL (internal health probe failed)")
    sys.exit(1)
payload = json.loads(probe.stdout)
if payload.get("status") != "ok":
    print(f"NimbusDesk: FAIL {payload}")
    sys.exit(1)
print(f"NimbusDesk: PASS {payload}")
