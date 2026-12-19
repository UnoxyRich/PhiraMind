"""Forward the guest's original stereo mix at a fixed sample rate."""

import contextlib
import secrets
import socket
import struct
import subprocess
import threading
import time

from phiramind.android import VERSION, adb, read_exact

RATE = 48000
FRAME = 4  # stereo signed 16-bit PCM


def connect(port, proc):
    deadline = time.monotonic() + 8
    while proc.poll() is None and time.monotonic() < deadline:
        sock = None
        try:
            sock = socket.create_connection(("127.0.0.1", port), timeout=1)
            if sock.recv(1) == b"\0":
                return sock
        except OSError:
            pass
        if sock:
            sock.close()
        time.sleep(0.04)
    raise RuntimeError("Could not connect to Phira audio")


def packet(sock):
    _, size = struct.unpack(">QI", read_exact(sock, 12))
    if not 0 < size <= 65536 or size % FRAME:
        raise ValueError("Invalid stereo PCM packet")
    return read_exact(sock, size)


class Buffer:
    def __init__(self):
        self.data = bytearray()
        self.running = False
        self.underruns = self.overruns = self.peak = 0

    def push(self, data):
        self.data.extend(data)
        self.peak = max(self.peak, len(self.data))
        if len(self.data) > RATE * FRAME // 2:
            del self.data[: -RATE * FRAME // 10]
            self.overruns += 1

    def render(self, out, frames, timing, status):
        if status.output_underflow:
            self.underruns += 1
        if self.running and len(self.data) < len(out):
            self.running = False
            self.underruns += 1
        if not self.running and len(self.data) < max(len(out), RATE * FRAME // 10):
            out[:] = bytes(len(out))
            return
        self.running = True
        out[:] = self.data[: len(out)]
        del self.data[: len(out)]


@contextlib.contextmanager
def live_audio(serial, server):
    import sounddevice as sd

    token = f"{secrets.randbits(31):08x}"
    remote = f"/data/local/tmp/phira-audio-{token}.jar"
    with contextlib.ExitStack() as stack:
        adb(serial, "push", str(server), remote)
        stack.callback(adb, serial, "shell", "rm", "-f", remote)
        port = int(adb(serial, "forward", "tcp:0", f"localabstract:scrcpy_{token}"))
        stack.callback(adb, serial, "forward", "--remove", f"tcp:{port}")
        proc = stack.enter_context(
            subprocess.Popen(
                [
                    "adb",
                    "-s",
                    serial,
                    "shell",
                    f"CLASSPATH={remote}",
                    "app_process",
                    "/",
                    "com.genymobile.scrcpy.Server",
                    VERSION,
                    f"scid={token}",
                    "tunnel_forward=true",
                    "video=false",
                    "control=false",
                    "audio_codec=raw",
                    "audio_source=output",
                    "send_device_meta=false",
                    "cleanup=false",
                    "log_level=warn",
                ],
                stdin=subprocess.DEVNULL,
            )
        )
        stack.callback(proc.terminate)
        sock = stack.enter_context(connect(port, proc))
        sock.settimeout(5)
        if read_exact(sock, 4) != b"\0raw":
            raise RuntimeError("Guest audio capture unavailable")
        buffer = Buffer()
        buffer.push(packet(sock))
        stack.enter_context(
            sd.RawOutputStream(
                samplerate=RATE, channels=2, dtype="int16", latency="low", callback=buffer.render
            )
        )
        stop = threading.Event()

        def receive():
            audible = total = 0
            try:
                while not stop.is_set():
                    data = packet(sock)
                    buffer.push(data)
                    total += len(data)
                    audible += bool(data.count(0) != len(data))
            except (EOFError, OSError, ValueError) as exc:
                if not stop.is_set():
                    print("Audio disconnected", exc, flush=True)
            finally:
                print(
                    f"Audio {total / (RATE * FRAME):.2f}s, {audible} nonzero packets, "
                    f"peak {buffer.peak / (RATE * FRAME) * 1000:.1f}ms, "
                    f"{buffer.underruns} underruns, {buffer.overruns} overruns",
                    flush=True,
                )

        thread = threading.Thread(target=receive, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            thread.join(2)
