"""Private local IPC client for the explicitly simulated G7 runner."""

import json
import os
from pathlib import Path
import socket
import stat
import time


class SimDaggerClient:
    def __init__(self, path):
        self.path = Path(path)

    def request(self, op, payload=None):
        token_path = Path(str(self.path) + ".token")
        for path in (self.path.parent, self.path, token_path):
            info = path.stat()
            if info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise ValueError("G7 simulation IPC permissions invalid")
        if not stat.S_ISSOCK(self.path.stat().st_mode):
            raise ValueError("G7 simulation endpoint must be a Unix socket")
        message = dict(payload or {}, op=op, token=token_path.read_text(), issued=time.monotonic_ns())
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(1)
            client.connect(str(self.path))
            client.sendall(json.dumps(message).encode() + b"\n")
            with client.makefile("rb") as stream:
                result = json.loads(stream.readline(65537))
        if result.get("error") and "protocol" not in result:
            raise ValueError(result["error"])
        if result.get("protocol") != "g7-dagger-sim-v1" or result.get("simulation") is not True:
            raise ValueError("Only the offline G7 simulation protocol is supported")
        if op != "start":
            result.pop("owner", None)
        return result
