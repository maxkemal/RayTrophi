"""Cross-platform UDP pose and TCP card/control network transport."""
from __future__ import annotations

from dataclasses import replace
import socket
import threading
import time
from typing import Any, Callable

from .privacy import is_private_or_loopback_host, require_private_host
from .protocol import (
    Capabilities,
    CardBatch,
    CardFrame,
    PROTOCOL_VERSION,
    decode_card_frame,
    decode_control_message,
    decode_pose_datagram,
    encode_card_frame,
    encode_card_batch,
    encode_control_message,
    encode_pose_datagram,
    read_card_frame_from_socket,
    read_card_message_from_socket,
)
from .rig_schema import RoomRig
from .sensor_adapter import StreamConfig

_CONTROL_RECV_SIZE = 4096
_MAX_CONTROL_LINE_BYTES = 64 * 1024
_UDP_RECV_BUFFER_BYTES = 65535
_SOCKET_POLL_TIMEOUT_S = 0.1
_CARD_SEND_TIMEOUT_S = 2.0


def _stream_config_to_dict(config: StreamConfig) -> dict[str, Any]:
    return {
        "want_skeleton": bool(config.want_skeleton),
        "want_card": bool(config.want_card),
        "card_max_side": int(config.card_max_side),
        "card_fps": int(config.card_fps),
    }


def _stream_config_from_dict(
    data: Any,
    base: StreamConfig | None = None,
) -> StreamConfig:
    if not isinstance(data, dict):
        raise ValueError("streams must be a dict")
    defaults = base if base is not None else StreamConfig()

    want_skeleton = data.get("want_skeleton", defaults.want_skeleton)
    if type(want_skeleton) is not bool:
        raise ValueError("want_skeleton must be a bool")

    want_card = data.get("want_card", defaults.want_card)
    if type(want_card) is not bool:
        raise ValueError("want_card must be a bool")

    card_max_side = data.get("card_max_side", defaults.card_max_side)
    if type(card_max_side) is not int or card_max_side <= 0:
        raise ValueError("card_max_side must be a positive int")

    card_fps = data.get("card_fps", defaults.card_fps)
    if type(card_fps) is not int or card_fps <= 0:
        raise ValueError("card_fps must be a positive int")

    return StreamConfig(
        want_skeleton=want_skeleton,
        want_card=want_card,
        card_max_side=card_max_side,
        card_fps=card_fps,
    )


def _close_socket_quietly(sock: socket.socket | None) -> None:
    if sock is None:
        return
    try:
        sock.close()
    except OSError:
        pass


def _enable_tcp_nodelay(sock: socket.socket) -> None:
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass


def _read_control_line(
    sock: socket.socket,
    buf: bytearray,
) -> bytes | None:
    """Read one newline-terminated control line, preserving extra buffered bytes."""
    while True:
        newline_idx = buf.find(b"\n")
        if newline_idx != -1:
            line = bytes(buf[: newline_idx + 1])
            del buf[: newline_idx + 1]
            return line
        if len(buf) > _MAX_CONTROL_LINE_BYTES:
            raise ValueError("control message line exceeds maximum length")
        chunk = sock.recv(_CONTROL_RECV_SIZE)
        if not chunk:
            if not buf:
                return None
            line = bytes(buf)
            buf.clear()
            return line
        buf.extend(chunk)


class PerceptionServer:
    """Multi-stream sender publishing UDP pose datagrams and TCP video cards."""

    def __init__(
        self,
        rig: RoomRig,
        host: str = "127.0.0.1",
        control_port: int = 0,
        card_port: int = 0,
        supports_card: bool = True,
        supports_card_batches: bool = False,
    ) -> None:
        if not isinstance(host, str) or not host.strip():
            raise ValueError("host must be a non-empty string")
        if type(control_port) is not int or not (0 <= control_port <= 65535):
            raise ValueError("control_port must be an int in 0..65535")
        if type(card_port) is not int or not (0 <= card_port <= 65535):
            raise ValueError("card_port must be an int in 0..65535")
        if type(supports_card) is not bool:
            raise ValueError("supports_card must be a bool")
        if type(supports_card_batches) is not bool:
            raise ValueError("supports_card_batches must be a bool")

        self._rig = rig
        self._host = require_private_host(host, allow_bind_all=True, label="server host")
        self._requested_control_port = control_port
        self._requested_card_port = card_port
        self._supports_card = supports_card
        self._supports_card_batches = supports_card_batches
        self._capabilities = Capabilities.from_rig(rig, supports_card=supports_card)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._running = False

        self._control_sock: socket.socket | None = None
        self._card_sock: socket.socket | None = None
        self._udp_sock: socket.socket | None = None
        self._bound_control_port = control_port
        self._bound_card_port = card_port

        self._control_thread: threading.Thread | None = None
        self._card_accept_thread: threading.Thread | None = None
        self._client_threads: list[threading.Thread] = []
        self._client_socks: set[socket.socket] = set()
        self._active_control_conn: socket.socket | None = None
        self._card_conn: socket.socket | None = None
        self._card_batches_requested = False

        self._udp_target: tuple[str, int] | None = None
        self._streams = StreamConfig()
        self._pose_seq = 0
        self._poses_sent = 0
        self._last_capture = None
        self._person_count = 0
        self._pose_bytes_sent = 0
        self._cards_sent = 0
        self._card_bytes_sent = 0

    @property
    def control_port(self) -> int:
        return self._bound_control_port

    @property
    def card_port(self) -> int:
        return self._bound_card_port

    @property
    def host(self) -> str:
        return self._host

    def start(self) -> PerceptionServer:
        with self._lock:
            if self._running:
                return self

            ctrl_sock: socket.socket | None = None
            card_sock: socket.socket | None = None
            udp_sock: socket.socket | None = None
            try:
                ctrl_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                ctrl_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                ctrl_sock.bind((self._host, self._requested_control_port))
                ctrl_sock.listen(4)
                ctrl_sock.settimeout(_SOCKET_POLL_TIMEOUT_S)

                card_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                card_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                card_sock.bind((self._host, self._requested_card_port))
                card_sock.listen(4)
                card_sock.settimeout(_SOCKET_POLL_TIMEOUT_S)

                udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                udp_sock.bind((self._host, 0))
            except Exception:
                _close_socket_quietly(ctrl_sock)
                _close_socket_quietly(card_sock)
                _close_socket_quietly(udp_sock)
                raise

            self._control_sock = ctrl_sock
            self._card_sock = card_sock
            self._udp_sock = udp_sock
            self._bound_control_port = int(ctrl_sock.getsockname()[1])
            self._bound_card_port = int(card_sock.getsockname()[1])

            self._stop_event.clear()
            self._running = True

            self._control_thread = threading.Thread(
                target=self._control_loop,
                name="PerceptionServer-control",
                daemon=True,
            )
            self._card_accept_thread = threading.Thread(
                target=self._card_accept_loop,
                name="PerceptionServer-card-accept",
                daemon=True,
            )
            self._control_thread.start()
            self._card_accept_thread.start()
            return self

    def stop(self) -> None:
        with self._lock:
            if not self._running and self._control_sock is None:
                return
            self._running = False
            self._stop_event.set()

            ctrl_sock = self._control_sock
            card_sock = self._card_sock
            udp_sock = self._udp_sock
            card_conn = self._card_conn
            client_socks = list(self._client_socks)
            control_thread = self._control_thread
            card_thread = self._card_accept_thread
            client_threads = list(self._client_threads)

            self._control_sock = None
            self._card_sock = None
            self._udp_sock = None
            self._card_conn = None
            self._card_batches_requested = False
            self._active_control_conn = None
            self._udp_target = None
            self._client_socks.clear()
            self._control_thread = None
            self._card_accept_thread = None
            self._client_threads.clear()

        _close_socket_quietly(ctrl_sock)
        _close_socket_quietly(card_sock)
        _close_socket_quietly(udp_sock)
        _close_socket_quietly(card_conn)
        for sock in client_socks:
            _close_socket_quietly(sock)

        for thread in (control_thread, card_thread, *client_threads):
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)

    def __enter__(self) -> PerceptionServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()

    def _control_loop(self) -> None:
        while not self._stop_event.is_set():
            ctrl_sock = self._control_sock
            if ctrl_sock is None:
                break
            try:
                conn, addr = ctrl_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break

            if not is_private_or_loopback_host(str(addr[0]), allow_bind_all=False):
                _close_socket_quietly(conn)
                continue

            _enable_tcp_nodelay(conn)
            conn.settimeout(_SOCKET_POLL_TIMEOUT_S)
            thread = threading.Thread(
                target=self._serve_control_client,
                args=(conn, addr),
                name="PerceptionServer-control-client",
                daemon=True,
            )
            with self._lock:
                if not self._running:
                    _close_socket_quietly(conn)
                    break
                self._client_socks.add(conn)
                self._client_threads = [t for t in self._client_threads if t.is_alive()]
                self._client_threads.append(thread)
            thread.start()

    def _serve_control_client(
        self,
        conn: socket.socket,
        addr: tuple[str, int],
    ) -> None:
        buf = bytearray()
        try:
            while not self._stop_event.is_set():
                try:
                    line = _read_control_line(conn, buf)
                except TimeoutError:
                    continue
                except (OSError, ValueError):
                    break

                if line is None:
                    break

                try:
                    msg = decode_control_message(line)
                    reply = self._handle_control_message(conn, addr, msg)
                except ValueError as exc:
                    reply = {"type": "error", "error": str(exc)}

                try:
                    conn.sendall(encode_control_message(reply))
                except OSError:
                    break
        finally:
            with self._lock:
                self._client_socks.discard(conn)
                if self._active_control_conn is conn:
                    self._active_control_conn = None
                    self._udp_target = None
            _close_socket_quietly(conn)

    def _handle_control_message(
        self,
        conn: socket.socket,
        addr: tuple[str, int],
        msg: dict[str, Any],
    ) -> dict[str, Any]:
        msg_type = msg.get("type")
        if msg_type == "hello":
            udp_port = msg.get("udp_port")
            if type(udp_port) is not int or not (1 <= udp_port <= 65535):
                raise ValueError("hello requires integer udp_port in 1..65535")
            streams_raw = msg.get("streams")
            card_batches = msg.get("card_batches", False)
            if type(card_batches) is not bool:
                raise ValueError("card_batches must be a bool")
            with self._lock:
                if streams_raw is not None:
                    self._streams = _stream_config_from_dict(streams_raw, base=self._streams)
                self._active_control_conn = conn
                self._udp_target = (addr[0], udp_port)
                self._card_batches_requested = self._supports_card_batches and card_batches
                stream_dict = _stream_config_to_dict(self._streams)
            return {
                "type": "welcome",
                "protocol_version": PROTOCOL_VERSION,
                "capabilities": self._capabilities.to_dict(),
                "card_port": self.card_port,
                "stream_config": stream_dict,
                "card_batches": self._supports_card_batches and card_batches,
            }

        if msg_type == "set_streams":
            streams_raw = msg.get("streams")
            with self._lock:
                self._streams = _stream_config_from_dict(streams_raw, base=self._streams)
                stream_dict = _stream_config_to_dict(self._streams)
            return {
                "type": "ack",
                "stream_config": stream_dict,
            }

        if msg_type == "ping":
            return {
                "type": "pong",
                "stats": self.stats(),
            }

        raise ValueError(f"unsupported control message type {msg_type!r}")

    def _card_accept_loop(self) -> None:
        while not self._stop_event.is_set():
            card_sock = self._card_sock
            if card_sock is None:
                break
            try:
                conn, peer_addr = card_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break

            if not is_private_or_loopback_host(str(peer_addr[0]), allow_bind_all=False):
                _close_socket_quietly(conn)
                continue

            _enable_tcp_nodelay(conn)
            conn.settimeout(_CARD_SEND_TIMEOUT_S)
            stale_conn: socket.socket | None = None
            with self._lock:
                if not self._running:
                    _close_socket_quietly(conn)
                    break
                stale_conn = self._card_conn
                self._card_conn = conn
            _close_socket_quietly(stale_conn)

    def note_capture(self, person_count: int) -> None:
        with self._lock:
            self._last_capture = time.monotonic()
            self._person_count = person_count

    def publish_pose(self, pose_packet: dict[str, Any]) -> bool:
        with self._lock:
            if (
                not self._running
                or not self._streams.want_skeleton
                or self._udp_target is None
                or self._udp_sock is None
            ):
                return False
            seq = self._pose_seq + 1
            data = encode_pose_datagram(pose_packet, seq)
            try:
                self._udp_sock.sendto(data, self._udp_target)
            except OSError:
                return False
            self._pose_seq = seq
            self._poses_sent += 1
            self._pose_bytes_sent += len(data)
            return True

    def publish_card(self, card: CardFrame, compress_level: int = 1) -> bool:
        with self._lock:
            if (
                not self._running
                or not self._streams.want_card
                or self._card_conn is None
                or not self._supports_card
            ):
                return False
            data = encode_card_frame(card, compress_level=compress_level)
            conn = self._card_conn
            try:
                conn.sendall(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
                _close_socket_quietly(conn)
                if self._card_conn is conn:
                    self._card_conn = None
                return False
            self._cards_sent += 1
            self._card_bytes_sent += len(data)
            return True

    def card_batches_requested(self) -> bool:
        with self._lock:
            return self._card_batches_requested

    def has_card_subscriber(self) -> bool:
        with self._lock:
            return self._running and self._streams.want_card and self._card_conn is not None

    def publish_card_batch(self, batch: CardBatch, compress_level: int = 1) -> bool:
        """Publish one negotiated batch, or its first card to a legacy peer."""
        if not isinstance(batch, CardBatch):
            raise ValueError("batch must be a CardBatch instance")
        with self._lock:
            if (
                not self._running
                or not self._streams.want_card
                or self._card_conn is None
                or not self._supports_card
            ):
                return False
            if self._card_batches_requested:
                data = encode_card_batch(batch, compress_level=compress_level)
            elif not batch.cards:
                return False
            else:
                data = encode_card_frame(batch.cards[0][1], compress_level=compress_level)
            conn = self._card_conn
            try:
                conn.sendall(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
                _close_socket_quietly(conn)
                if self._card_conn is conn:
                    self._card_conn = None
                return False
            self._cards_sent += len(batch.cards) if self._card_batches_requested else 1
            self._card_bytes_sent += len(data)
            return True

    def stream_config(self) -> StreamConfig:
        with self._lock:
            return replace(self._streams)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "poses_sent": self._poses_sent,
                "pose_bytes_sent": self._pose_bytes_sent,
                "cards_sent": self._cards_sent,
                "card_bytes_sent": self._card_bytes_sent,
                "want_skeleton": self._streams.want_skeleton,
                "want_card": self._streams.want_card,
                "has_client": self._udp_target is not None,
                "has_card_conn": self._card_conn is not None,
                "capture_age_seconds": (
                    time.monotonic() - self._last_capture if self._last_capture is not None else None
                ),
                "person_count": self._person_count,
            }


class PerceptionClient:
    """Multi-stream receiver consuming UDP pose datagrams and TCP video cards."""

    def __init__(
        self,
        server_host: str = "127.0.0.1",
        control_port: int = 0,
        initial_streams: StreamConfig | None = None,
        on_pose: Callable[[dict[str, Any]], Any] | None = None,
        on_card: Callable[[CardFrame], Any] | None = None,
        bind_host: str | None = None,
        udp_port: int = 0,
        *,
        want_card_batches: bool = False,
        on_card_batch: Callable[[CardBatch], Any] | None = None,
    ) -> None:
        if not isinstance(server_host, str) or not server_host.strip():
            raise ValueError("server_host must be a non-empty string")
        if type(control_port) is not int or not (0 <= control_port <= 65535):
            raise ValueError("control_port must be an int in 0..65535")
        if type(udp_port) is not int or not (0 <= udp_port <= 65535):
            raise ValueError("udp_port must be an int in 0..65535")
        if type(want_card_batches) is not bool:
            raise ValueError("want_card_batches must be a bool")

        self._server_host = require_private_host(
            server_host,
            allow_bind_all=False,
            label="server_host",
        )
        self._control_port = control_port
        self._bind_host = None if bind_host is None else require_private_host(
            bind_host, allow_bind_all=True, label="bind_host",
        )
        self._requested_udp_port = udp_port
        self._bound_udp_port = udp_port

        self._streams = replace(initial_streams) if initial_streams is not None else StreamConfig()
        self._on_pose = on_pose
        self._on_card = on_card
        self._on_card_batch = on_card_batch
        self._want_card_batches = want_card_batches

        self._lock = threading.Lock()
        self._ctrl_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._connected = False

        self._udp_sock: socket.socket | None = None
        self._ctrl_sock: socket.socket | None = None
        self._ctrl_buf = bytearray()
        self._udp_thread: threading.Thread | None = None

        self._card_sock: socket.socket | None = None
        self._card_stop_event: threading.Event | None = None
        self._card_thread: threading.Thread | None = None

        self._capabilities: Capabilities | None = None
        self._server_card_port = 0

        self._last_pose_seq = 0
        self._latest_pose: dict[str, Any] | None = None
        self._latest_card: CardFrame | None = None
        self._latest_card_batch: CardBatch | None = None
        self._card_batches_enabled = False
        self._poses_received = 0
        self._pose_bytes_received = 0
        self._poses_dropped_stale = 0
        self._cards_received = 0
        self._card_bytes_received = 0
        self._card_batches_received = 0

    @property
    def udp_port(self) -> int:
        return self._bound_udp_port

    @property
    def on_pose(self) -> Callable[[dict[str, Any]], Any] | None:
        with self._lock:
            return self._on_pose

    @on_pose.setter
    def on_pose(self, callback: Callable[[dict[str, Any]], Any] | None) -> None:
        with self._lock:
            self._on_pose = callback

    @property
    def on_card(self) -> Callable[[CardFrame], Any] | None:
        with self._lock:
            return self._on_card

    @on_card.setter
    def on_card(self, callback: Callable[[CardFrame], Any] | None) -> None:
        with self._lock:
            self._on_card = callback

    @property
    def on_card_batch(self) -> Callable[[CardBatch], Any] | None:
        with self._lock:
            return self._on_card_batch

    @on_card_batch.setter
    def on_card_batch(self, callback: Callable[[CardBatch], Any] | None) -> None:
        with self._lock:
            self._on_card_batch = callback

    def capabilities(self) -> Capabilities | None:
        with self._lock:
            return self._capabilities

    def latest_pose(self) -> dict[str, Any] | None:
        with self._lock:
            return self._latest_pose

    def latest_card(self) -> CardFrame | None:
        with self._lock:
            return self._latest_card

    def latest_card_batch(self) -> CardBatch | None:
        with self._lock:
            return self._latest_card_batch

    def card_batches_enabled(self) -> bool:
        with self._lock:
            return self._card_batches_enabled

    def stream_config(self) -> StreamConfig:
        with self._lock:
            return replace(self._streams)

    def connect(self, timeout: float = 5.0) -> PerceptionClient:
        with self._ctrl_lock:
            if self._connected:
                return self

            udp_sock: socket.socket | None = None
            ctrl_sock: socket.socket | None = None
            try:
                ctrl_sock = socket.create_connection(
                    (self._server_host, self._control_port),
                    timeout=timeout,
                )
                _enable_tcp_nodelay(ctrl_sock)
                ctrl_sock.settimeout(timeout)

                # The server sends poses to the peer address it sees on the
                # control socket, including when the Player has multiple NICs.
                bind_host = self._bind_host or str(ctrl_sock.getsockname()[0])
                udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                udp_sock.bind((bind_host, self._requested_udp_port))
                udp_sock.settimeout(_SOCKET_POLL_TIMEOUT_S)
                bound_udp_port = int(udp_sock.getsockname()[1])

                ctrl_buf = bytearray()
                hello = {
                    "type": "hello",
                    "udp_port": bound_udp_port,
                    "streams": _stream_config_to_dict(self._streams),
                    "card_batches": self._want_card_batches,
                }
                ctrl_sock.sendall(encode_control_message(hello))
                line = _read_control_line(ctrl_sock, ctrl_buf)
                if line is None:
                    raise ConnectionError("server closed control channel during handshake")
                welcome = decode_control_message(line)
                if welcome.get("type") != "welcome":
                    raise ValueError(f"expected welcome reply, got {welcome.get('type')!r}")
                if welcome.get("protocol_version") != PROTOCOL_VERSION:
                    raise ValueError(
                        f"protocol version mismatch: {welcome.get('protocol_version')!r}"
                    )

                capabilities = Capabilities.from_dict(welcome["capabilities"])
                server_card_port = int(welcome["card_port"])
                streams = _stream_config_from_dict(welcome["stream_config"], base=self._streams)
                card_batches_enabled = bool(welcome.get("card_batches", False))
            except Exception:
                _close_socket_quietly(ctrl_sock)
                _close_socket_quietly(udp_sock)
                raise

            with self._lock:
                self._udp_sock = udp_sock
                self._ctrl_sock = ctrl_sock
                self._ctrl_buf = ctrl_buf
                self._bound_udp_port = bound_udp_port
                self._capabilities = capabilities
                self._server_card_port = server_card_port
                self._streams = streams
                self._card_batches_enabled = card_batches_enabled
                self._stop_event.clear()
                self._connected = True

                self._udp_thread = threading.Thread(
                    target=self._udp_loop,
                    name="PerceptionClient-udp",
                    daemon=True,
                )
                self._udp_thread.start()

            try:
                if (
                    streams.want_card
                    and capabilities.supports_card
                    and server_card_port > 0
                ):
                    self._start_card_receiver(timeout=timeout)
            except Exception:
                self.close()
                raise

            return self

    def close(self) -> None:
        self._stop_event.set()
        self._stop_card_receiver()

        with self._lock:
            self._connected = False
            ctrl_sock = self._ctrl_sock
            udp_sock = self._udp_sock
            udp_thread = self._udp_thread
            self._ctrl_sock = None
            self._udp_sock = None
            self._udp_thread = None
            self._ctrl_buf.clear()

        _close_socket_quietly(ctrl_sock)
        _close_socket_quietly(udp_sock)
        if udp_thread is not None and udp_thread.is_alive():
            udp_thread.join(timeout=2.0)

    def __enter__(self) -> PerceptionClient:
        return self.connect()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def set_streams(self, config: StreamConfig, timeout: float = 5.0) -> StreamConfig:
        with self._ctrl_lock:
            ctrl_sock = self._ctrl_sock
            if ctrl_sock is None or not self._connected:
                raise RuntimeError("PerceptionClient is not connected")
            ctrl_sock.settimeout(timeout)
            msg = {
                "type": "set_streams",
                "streams": _stream_config_to_dict(config),
            }
            ctrl_sock.sendall(encode_control_message(msg))
            line = _read_control_line(ctrl_sock, self._ctrl_buf)
            if line is None:
                raise ConnectionError("server closed control channel")
            ack = decode_control_message(line)
            if ack.get("type") != "ack":
                raise ValueError(f"expected ack reply, got {ack.get('type')!r}")
            updated = _stream_config_from_dict(ack["stream_config"], base=config)

            with self._lock:
                self._streams = updated
                supports_card = self._capabilities is None or self._capabilities.supports_card
                server_card_port = self._server_card_port

            want_card_active = updated.want_card and supports_card and server_card_port > 0
            if want_card_active and not self._is_card_running():
                self._start_card_receiver(timeout=timeout)
            elif not want_card_active and self._is_card_running():
                self._stop_card_receiver()

            return replace(updated)

    def ping(self, timeout: float = 5.0) -> dict[str, Any]:
        with self._ctrl_lock:
            ctrl_sock = self._ctrl_sock
            if ctrl_sock is None or not self._connected:
                raise RuntimeError("PerceptionClient is not connected")
            ctrl_sock.settimeout(timeout)
            ctrl_sock.sendall(encode_control_message({"type": "ping"}))
            line = _read_control_line(ctrl_sock, self._ctrl_buf)
            if line is None:
                raise ConnectionError("server closed control channel")
            pong = decode_control_message(line)
            if pong.get("type") != "pong":
                raise ValueError(f"expected pong reply, got {pong.get('type')!r}")
            return dict(pong.get("stats", {}))

    def _is_card_running(self) -> bool:
        thread = self._card_thread
        return thread is not None and thread.is_alive()

    def _start_card_receiver(self, timeout: float = 5.0) -> None:
        self._stop_card_receiver()
        card_sock = socket.create_connection(
            (self._server_host, self._server_card_port),
            timeout=timeout,
        )
        _enable_tcp_nodelay(card_sock)
        card_sock.settimeout(_SOCKET_POLL_TIMEOUT_S)
        stop_ev = threading.Event()
        thread = threading.Thread(
            target=self._card_loop,
            args=(card_sock, stop_ev),
            name="PerceptionClient-card",
            daemon=True,
        )
        with self._lock:
            self._card_sock = card_sock
            self._card_stop_event = stop_ev
            self._card_thread = thread
        thread.start()

    def _stop_card_receiver(self) -> None:
        with self._lock:
            stop_ev = self._card_stop_event
            card_sock = self._card_sock
            card_thread = self._card_thread
            self._card_stop_event = None
            self._card_sock = None
            self._card_thread = None

        if stop_ev is not None:
            stop_ev.set()
        _close_socket_quietly(card_sock)
        if card_thread is not None and card_thread.is_alive():
            card_thread.join(timeout=2.0)

    def _udp_loop(self) -> None:
        while not self._stop_event.is_set():
            udp_sock = self._udp_sock
            if udp_sock is None:
                break
            try:
                data, _addr = udp_sock.recvfrom(_UDP_RECV_BUFFER_BYTES)
            except TimeoutError:
                continue
            except OSError:
                break

            try:
                seq, pose = decode_pose_datagram(data)
            except ValueError:
                continue

            with self._lock:
                if seq <= self._last_pose_seq:
                    self._poses_dropped_stale += 1
                    continue
                self._last_pose_seq = seq
                self._latest_pose = pose
                self._poses_received += 1
                self._pose_bytes_received += len(data)
                cb = self._on_pose

            if cb is not None:
                try:
                    cb(pose)
                except Exception:
                    pass

    def _card_loop(
        self,
        card_sock: socket.socket,
        stop_ev: threading.Event,
    ) -> None:
        try:
            while not self._stop_event.is_set() and not stop_ev.is_set():
                try:
                    message = read_card_message_from_socket(card_sock)
                except TimeoutError:
                    continue
                except (OSError, ValueError):
                    break

                if message is None:
                    break
                batch = message if isinstance(message, CardBatch) else None
                cards = batch.cards if batch is not None else ((0, message),)
                card = cards[0][1] if cards else None
                byte_count = sum(
                    c.rgba.nbytes + (c.depth_m.nbytes if c.depth_m is not None else 0)
                    for _, c in cards
                )
                with self._lock:
                    self._latest_card_batch = batch
                    self._latest_card = card
                    self._cards_received += len(cards)
                    if batch is not None:
                        self._card_batches_received += 1
                    self._card_bytes_received += byte_count
                    cb = self._on_card
                    batch_cb = self._on_card_batch

                if batch is not None and batch_cb is not None:
                    try:
                        batch_cb(batch)
                    except Exception:
                        pass

                if cb is not None and card is not None:
                    try:
                        cb(card)
                    except Exception:
                        pass
        finally:
            _close_socket_quietly(card_sock)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "poses_received": self._poses_received,
                "pose_bytes_received": self._pose_bytes_received,
                "poses_dropped_stale": self._poses_dropped_stale,
                "cards_received": self._cards_received,
                "card_batches_received": self._card_batches_received,
                "card_bytes_received": self._card_bytes_received,
                "last_pose_seq": self._last_pose_seq,
                "want_skeleton": self._streams.want_skeleton,
                "want_card": self._streams.want_card,
                "connected": self._connected,
                "udp_port": self._bound_udp_port,
            }


def enable_player_cards(ipc: Any) -> bool:
    """Enable the existing Player overlay and report whether the relay changed it."""
    if ipc.call("player.display").get("video_card") is True:
        return False
    ipc.call("player.set_display", video_card=True)
    return True


class LocalPlayerRelay:
    """Relay received poses and cards to the local player pipe and shared memory."""

    def __init__(
        self,
        client: PerceptionClient,
        pose_sink: Callable[[dict[str, Any]], Any] | None = None,
        card_sink: Callable[[CardFrame], Any] | None = None,
        card_batch_sink: Callable[[CardBatch], Any] | None = None,
    ) -> None:
        self._client = client
        self._pose_sink = pose_sink
        self._card_sink = card_sink
        self._card_batch_sink = card_batch_sink

        self._lock = threading.Lock()
        self._started = False
        self._active_pose_sink: Callable[[dict[str, Any]], Any] | None = None
        self._active_card_sink: Callable[[CardFrame], Any] | None = None
        self._active_card_batch_sink: Callable[[CardBatch], Any] | None = None
        self._prev_on_pose: Callable[[dict[str, Any]], Any] | None = None
        self._prev_on_card: Callable[[CardFrame], Any] | None = None
        self._prev_on_card_batch: Callable[[CardBatch], Any] | None = None
        self._owned_pipe: Any = None
        self._owned_publisher: Any = None

        self._poses_relayed = 0
        self._cards_relayed = 0
        self._errors = 0
        self._last_pose_relay = None
        self._last_card_relay = None

    def start(self) -> LocalPlayerRelay:
        with self._lock:
            if self._started:
                return self

            pose_sink = self._pose_sink
            card_sink = self._card_sink
            card_batch_sink = self._card_batch_sink
            owned_pipe: Any = None
            owned_publisher: Any = None

            try:
                if pose_sink is None:
                    try:
                        from ..transport import connect as connect_pipe
                    except ImportError:
                        from transport import connect as connect_pipe
                    owned_pipe = connect_pipe()
                    pose_sink = lambda pose: owned_pipe.call(
                        "input.set_body_poses",
                        t=pose["t"],
                        persons=pose["persons"],
                    )

                if (card_batch_sink is None and card_sink is None
                        and self._client.card_batches_enabled()):
                    try:
                        from ..multi_card_publisher import MultiCardPublisher
                    except ImportError:
                        from multi_card_publisher import MultiCardPublisher
                    owned_publisher = MultiCardPublisher()
                    card_batch_sink = owned_publisher.publish
                elif card_sink is None and card_batch_sink is None:
                    try:
                        from ..video_card import VideoCardPublisher
                    except ImportError:
                        from video_card import VideoCardPublisher
                    owned_publisher = VideoCardPublisher()
                    card_sink = lambda card: owned_publisher.publish(
                        (card.rgba, card.anchor_x, card.anchor_z, card.card_height)
                    )
            except Exception:
                if owned_publisher is not None and hasattr(owned_publisher, "close"):
                    try:
                        owned_publisher.close()
                    except Exception:
                        pass
                if owned_pipe is not None and hasattr(owned_pipe, "close"):
                    try:
                        owned_pipe.close()
                    except Exception:
                        pass
                raise

            self._owned_pipe = owned_pipe
            self._owned_publisher = owned_publisher
            self._active_pose_sink = pose_sink
            self._active_card_sink = card_sink
            self._active_card_batch_sink = card_batch_sink

            prev_pose = self._client.on_pose
            prev_card = self._client.on_card
            prev_card_batch = self._client.on_card_batch
            self._prev_on_pose = None if prev_pose == self.handle_pose else prev_pose
            self._prev_on_card = None if prev_card == self.handle_card else prev_card
            self._prev_on_card_batch = (
                None if prev_card_batch == self.handle_card_batch else prev_card_batch
            )
            self._client.on_pose = self.handle_pose
            self._client.on_card = self.handle_card
            self._client.on_card_batch = self.handle_card_batch
            self._started = True
            return self

    def stop(self) -> None:
        with self._lock:
            if not self._started:
                return
            self._started = False
            if self._client.on_pose == self.handle_pose:
                self._client.on_pose = self._prev_on_pose
            if self._client.on_card == self.handle_card:
                self._client.on_card = self._prev_on_card
            if self._client.on_card_batch == self.handle_card_batch:
                self._client.on_card_batch = self._prev_on_card_batch
            self._prev_on_pose = None
            self._prev_on_card = None
            self._prev_on_card_batch = None
            self._prev_on_card = None
            self._active_pose_sink = None
            self._active_card_sink = None
            self._active_card_batch_sink = None
            owned_pipe = self._owned_pipe
            owned_publisher = self._owned_publisher
            self._owned_pipe = None
            self._owned_publisher = None

        if owned_publisher is not None and hasattr(owned_publisher, "close"):
            try:
                owned_publisher.close()
            except Exception:
                pass
        if owned_pipe is not None and hasattr(owned_pipe, "close"):
            try:
                owned_pipe.close()
            except Exception:
                pass

    def __enter__(self) -> LocalPlayerRelay:
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()

    def handle_pose(self, pose: dict[str, Any]) -> None:
        with self._lock:
            sink = self._active_pose_sink or self._pose_sink
            prev = self._prev_on_pose

        if sink is not None:
            try:
                sink(pose)
                with self._lock:
                    self._poses_relayed += 1
                    self._last_pose_relay = time.monotonic()
            except Exception:
                with self._lock:
                    self._errors += 1

        if prev is not None:
            try:
                prev(pose)
            except Exception:
                with self._lock:
                    self._errors += 1

    def handle_card(self, card: CardFrame) -> None:
        with self._lock:
            sink = self._active_card_sink or self._card_sink
            prev = self._prev_on_card

        if sink is not None:
            try:
                sink(card)
                with self._lock:
                    self._cards_relayed += 1
                    self._last_card_relay = time.monotonic()
            except Exception:
                with self._lock:
                    self._errors += 1

        if prev is not None:
            try:
                prev(card)
            except Exception:
                with self._lock:
                    self._errors += 1

    def handle_card_batch(self, batch: CardBatch) -> None:
        with self._lock:
            sink = self._active_card_batch_sink
            prev = self._prev_on_card_batch
        if sink is not None:
            try:
                if sink(batch) is not False:
                    with self._lock:
                        self._cards_relayed += len(batch.cards)
                        self._last_card_relay = time.monotonic()
            except Exception:
                with self._lock:
                    self._errors += 1
        if prev is not None:
            try:
                prev(batch)
            except Exception:
                with self._lock:
                    self._errors += 1

    def stats(self) -> dict[str, int | float | None]:
        with self._lock:
            now = time.monotonic()
            return {
                "poses_relayed": self._poses_relayed,
                "cards_relayed": self._cards_relayed,
                "errors": self._errors,
                "pose_age_seconds": (
                    now - self._last_pose_relay if self._last_pose_relay is not None else None
                ),
                "card_age_seconds": (
                    now - self._last_card_relay if self._last_card_relay is not None else None
                ),
            }
