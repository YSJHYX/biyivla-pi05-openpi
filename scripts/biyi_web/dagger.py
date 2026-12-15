"""Private local IPC client for a G7 takeover runner: the explicitly simulated one or the live one.

A client accepts exactly the protocol it was made for, so a live console never talks to a
simulated runner by mistake, and a simulated console never reaches a real one.
"""

import json
import os
from pathlib import Path
import socket
import stat
import time


PROTOCOLS = {
    False: ("g7-dagger-sim-v1", True, "G7 simulation"),
    True: ("g7-dagger-live-v1", False, "live G7"),
}


class DaggerClient:
    def __init__(self, path, *, live=False):
        self.path = Path(path)
        self.live = bool(live)

    def request(self, op, payload=None):
        token_path = Path(str(self.path) + ".token")
        kind = "live" if self.live else "simulation"
        for path in (self.path.parent, self.path, token_path):
            info = path.stat()
            if info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise ValueError(f"G7 {kind} IPC permissions invalid")
        if not stat.S_ISSOCK(self.path.stat().st_mode):
            raise ValueError(f"G7 {kind} endpoint must be a Unix socket")
        message = dict(payload or {}, op=op, token=token_path.read_text(), issued=time.monotonic_ns())
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(1)
            client.connect(str(self.path))
            client.sendall(json.dumps(message).encode() + b"\n")
            with client.makefile("rb") as stream:
                result = json.loads(stream.readline(65537))
        if result.get("error") and "protocol" not in result:
            raise ValueError(result["error"])
        protocol, simulation, name = PROTOCOLS[self.live]
        if result.get("protocol") != protocol or result.get("simulation") is not simulation:
            raise ValueError(f"Only the {name} runner protocol is accepted on this socket")
        if op != "start":
            result.pop("owner", None)
        return result
