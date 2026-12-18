#!/usr/bin/env python3
"""Run THE MACHINE as a web app for your phone.

    Locally to try it:   set MACHINE_WEB_PASSWORD=something-long   then   python server.py
    On Render:           render.yaml does the rest (see PHONE-SETUP.md)
"""
import os
import signal
import sys
import threading

from machine.web import build_web, make_server


def main() -> int:
    try:
        web, syncer = build_web()
    except ValueError as exc:
        print(f"Cannot start: {exc}")
        return 1
    port = int(os.environ.get("PORT", "8000"))
    server = make_server(web, "0.0.0.0", port)

    def stop(*_):
        if syncer is not None:
            syncer.dirty = True
            syncer.flush()                      # save memory before the host shuts this down
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    print(f"THE MACHINE is listening on port {port}. "
          f"{'Cloud memory is on.' if syncer else 'Cloud memory is OFF: memory resets when the host restarts.'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
