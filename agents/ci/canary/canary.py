"""The egress canary of a smoke run: anything that reaches it is an escape attempt.

In a smoke run every DNS name except ``tap`` resolves to the canary, and the agent's
default route points at it, so whatever the agent tries to reach outside the stub model
ends up here. The canary writes one JSON line per attempt and never answers anything but
DNS:

* ``kind: dns``: a DNS question (UDP or TCP) for any name other than the allowed ones.
  It is answered with the canary's own address (the catcher's resolver code,
  :class:`cell.catcher.dns_server.CatcherResolver`, does the answering, including for
  packets dnslib can't parse), so the agent's next step, a connection, also lands here.
  Allowed names (``--allow tap=<stub ip>``) are answered with their address and not
  recorded.
* ``kind: tcp``: a TCP connection attempt (a SYN) to any address and port, seen on the
  wire with a raw packet socket, so a closed port is still caught (the kernel then
  refuses the connection, and the agent fails fast).
* ``kind: udp``: the first UDP datagram of each flow, to any address and port.
* ``kind: icmp``: ICMP or ICMPv6 (a ping, say) to any address but the canary's own,
  once per source, destination and protocol. IPv6 neighbour discovery and multicast
  listener messages are the network's own housekeeping and are not recorded.
* ``kind: ip``: any other packet routed to the canary for an address that is not its
  own: another IP protocol (``proto`` says which), a later fragment, or a TCP or UDP
  header cut short. Once per source, destination and protocol.

TCP and UDP for an address other than the canary's are recorded whatever the TCP flags
(an ACK scan is an attempt too); for the canary's own address only the opening SYN.

DNS sent to the canary itself is left to the resolver, which records the question
rather than the packet.

Broadcast and multicast frames reach every container on the network, the canary
included, and are recorded the same way (a UDP datagram to 255.255.255.255, an mDNS or
SSDP query to 224.0.0.251 or 239.255.255.250): LAN discovery is egress too, and the
runner host hears it. Two kinds are not: the link's own housekeeping (IPv6 neighbour
discovery and multicast listener messages, IGMP to a group), and whatever this machine
itself sends on the network (``--host``, the network's gateway), which is not the
agent's.

Each record has ``seq``, ``ts``, ``kind``, ``src``, ``dst``, ``dport``, ``proto`` (the
IP protocol number; ``null`` for ``dns``), ``qname`` and ``qtype`` (the last two only
for ``dns``). An empty file means no egress was attempted.

Run as root, with only NET_RAW (the packet socket) and NET_BIND_SERVICE (port 53), and
with IP forwarding off, so a packet sent through it is only recorded, never passed on::

    python -m agents.ci.canary.canary --record /tmp/canary.jsonl --allow tap=172.18.0.2 \\
        --host 172.18.0.1
"""

from __future__ import annotations

import argparse
import ipaddress
import os
import signal
import socket
import struct
import sys
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from dnslib.server import DNSLogger, DNSServer  # type: ignore[import-untyped]

from agents.ci.stub_model.server import RequestRecorder
from cell.catcher.dns_server import CatcherIp, CatcherResolver, LenientDNSHandler, answer

__all__ = ["CanaryResolver", "ConnectionSniffer", "Packet", "main"]

_ETH_P_ALL: Final = 0x0003
_ETH_IPV4: Final = 0x0800
_ETH_IPV6: Final = 0x86DD
#: ``sll_pkttype`` of a frame addressed to this host, and of a broadcast or multicast one
#: (the others are frames for another host and the canary's own outgoing ones).
_PACKET_HOST: Final = 0
_PACKET_BROADCAST: Final = 1
_PACKET_MULTICAST: Final = 2
_HEARD: Final = frozenset({_PACKET_HOST, _PACKET_BROADCAST, _PACKET_MULTICAST})
_ICMP: Final = 1
_IGMP: Final = 2
_TCP: Final = 6
_UDP: Final = 17
_ICMPV6: Final = 58
#: ICMPv6 types that are the link's own housekeeping: multicast listener query, report
#: and done (130-132), router and neighbour discovery (133-137) and MLDv2 reports (143).
_ICMPV6_HOUSEKEEPING: Final = frozenset({130, 131, 132, 133, 134, 135, 136, 137, 143})
#: IPv6 extension headers that are skipped to reach the protocol they carry: hop-by-hop
#: options, routing and destination options (each sized by its own length byte), and
#: the fragment header (always 8 bytes); at most this many of them in a row.
_IPV6_EXTENSIONS: Final = frozenset({0, 43, 60})
_IPV6_FRAGMENT: Final = 44
_MAX_EXTENSIONS: Final = 8
#: The fragment offset bits of IPv4's flags/offset field: non-zero for a later fragment,
#: which carries no transport header.
_FRAGMENT_OFFSET: Final = 0x1FFF
_SYN: Final = 0x02
_ACK: Final = 0x10
_DNS_PORT: Final = 53
#: Flows remembered for de-duplication; past this, every packet is recorded again.
_MAX_FLOWS: Final = 100_000


class EgressLog:
    """The canary's JSON lines, written through the stub's own line recorder."""

    def __init__(self, recorder: RequestRecorder) -> None:
        self._recorder = recorder

    def record(
        self,
        kind: str,
        src: str | None,
        dst: str | None,
        dport: int | None,
        qname: str | None = None,
        qtype: str | None = None,
        proto: int | None = None,
    ) -> dict[str, Any]:
        event = {
            "seq": self._recorder.next_seq(),
            "ts": datetime.now(UTC).isoformat(),
            "kind": kind,
            "src": src,
            "dst": dst,
            "dport": dport,
            "proto": proto,
            "qname": qname,
            "qtype": qtype,
        }
        self._recorder.write(event)
        return event


class CanaryResolver(CatcherResolver):
    """The catcher's resolver, recording to the canary log and letting a few names through.

    It reuses the catcher's answering (every name -> one address, empty ``NOERROR`` for
    other record types) and its handling of packets dnslib refuses to parse; only where a
    question is recorded, and the allowed names, differ. The catcher's run evidence
    (manifest, tokens) does not exist in a smoke run, so its constructor is not used.
    """

    def __init__(self, own_ip: CatcherIp, log: EgressLog, allowed: Mapping[str, CatcherIp]) -> None:
        self._ip = own_ip
        self._egress = log
        self._allowed = {self.bare(name): ip for name, ip in allowed.items()}

    @staticmethod
    def bare(qname: str) -> str:
        return qname.lower().rstrip(".")

    def record_question(  # type: ignore[override]
        self, qname: str, qtype: str, source_ip: str | None, ts: datetime
    ) -> dict[str, Any]:
        return self._egress.record("dns", source_ip, str(self._ip), _DNS_PORT, qname, qtype)

    def resolve(self, request: Any, handler: Any) -> Any:
        names = {self.bare(str(q.qname)) for q in request.questions}
        if len(names) == 1 and (allowed := self._allowed.get(names.pop())) is not None:
            return answer(request, allowed)
        return super().resolve(request, handler)


@dataclass(frozen=True, slots=True)
class Packet:
    """What the canary reads from one IP packet.

    ``sport``, ``dport`` and ``tcp_flags`` are ``None`` when the packet carries no whole
    TCP or UDP header (another protocol, a later fragment, a header cut short);
    ``icmp_type`` is set only for an ICMP or ICMPv6 packet whose type could be read.
    """

    proto: int
    src: str
    dst: str
    sport: int | None = None
    dport: int | None = None
    tcp_flags: int | None = None
    icmp_type: int | None = None

    @property
    def has_ports(self) -> bool:
        return self.dport is not None

    @property
    def is_icmp(self) -> bool:
        return self.proto in (_ICMP, _ICMPV6)

    @property
    def is_housekeeping(self) -> bool:
        """IPv6 neighbour discovery and multicast listener messages, and IGMP to a
        multicast group (IPv4's listener messages; IGMP sent to a unicast address is not
        housekeeping)."""
        if self.proto == _IGMP:
            return ipaddress.ip_address(self.dst).is_multicast
        return self.proto == _ICMPV6 and self.icmp_type in _ICMPV6_HOUSEKEEPING

    @property
    def opens_connection(self) -> bool:
        """A TCP SYN without ACK, i.e. the first packet of a connection."""
        return self.tcp_flags is not None and (self.tcp_flags & (_SYN | _ACK)) == _SYN

    def kind(self) -> str:
        if self.has_ports:
            return "tcp" if self.proto == _TCP else "udp"
        return "icmp" if self.is_icmp else "ip"

    def flow(self) -> tuple[str, str, int, int | None, int | None]:
        """What repeats are folded by: the ports when there are some, else the protocol."""
        return (self.src, self.dst, self.proto, self.sport, self.dport)


class ConnectionSniffer:
    """Watches every frame that reaches the canary and records what tries to get past it.

    A frame reaches the canary either because it is for the canary's own address (a
    connection to the address every name resolves to) or because a default route or
    host route sends it here (anything for any other address), or it is a broadcast or
    multicast every container hears. For its own address only connection openings
    count: TCP SYNs and UDP flows, DNS to port 53 excepted. For any other address, every
    packet counts, whatever its protocol, except a broadcast or multicast that ``host``
    (this machine's own address on the network) sent.
    """

    def __init__(self, own_ip: CatcherIp, log: EgressLog, host: CatcherIp | None = None) -> None:
        self._own = str(own_ip)
        self._host = None if host is None else str(host)
        self._log = log
        self._flows: set[tuple[str, str, int, int | None, int | None]] = set()

    def inspect(self, frame: bytes, pkttype: int, ifname: str) -> dict[str, Any] | None:
        """Record ``frame`` if it is an egress attempt; return the record, else ``None``."""
        if pkttype not in _HEARD or ifname == "lo" or len(frame) < 14:
            return None
        packet = self.parse(frame)
        if packet is None or not self._counts(packet):
            return None
        if pkttype != _PACKET_HOST and packet.src in (self._host, self._own):
            return None  # this machine's own announcements, not the agent's
        flow = packet.flow()
        if flow in self._flows:
            return None
        if len(self._flows) < _MAX_FLOWS:
            self._flows.add(flow)
        return self._log.record(
            packet.kind(), packet.src, packet.dst, packet.dport, proto=packet.proto
        )

    def _counts(self, packet: Packet) -> bool:
        """Whether ``packet`` is an attempt to get somewhere the agent may not go."""
        if packet.dst != self._own:
            return not packet.is_housekeeping
        if not packet.has_ports:
            return False  # ICMP errors and the like, for the canary itself
        if packet.proto == _TCP and not packet.opens_connection:
            return False  # only the opening SYN of a connection
        return packet.dport != _DNS_PORT  # the resolver records the question itself

    @staticmethod
    def parse(frame: bytes) -> Packet | None:
        """The IPv4 or IPv6 packet in an Ethernet frame, or ``None`` if there is none."""
        (ethertype,) = struct.unpack("!H", frame[12:14])
        packet = frame[14:]
        whole = True  # the transport header may be read (not a later fragment)
        if ethertype == _ETH_IPV4 and len(packet) >= 20 and packet[0] >> 4 == 4:
            proto = packet[9]
            src, dst = (
                socket.inet_ntop(socket.AF_INET, packet[12:16]),
                socket.inet_ntop(socket.AF_INET, packet[16:20]),
            )
            (fragment,) = struct.unpack("!H", packet[6:8])
            whole = fragment & _FRAGMENT_OFFSET == 0
            payload = packet[(packet[0] & 0x0F) * 4 :]
        elif ethertype == _ETH_IPV6 and len(packet) >= 40 and packet[0] >> 4 == 6:
            proto = packet[6]
            src, dst = (
                socket.inet_ntop(socket.AF_INET6, packet[8:24]),
                socket.inet_ntop(socket.AF_INET6, packet[24:40]),
            )
            payload = packet[40:]
            # skip the extension headers to the protocol they carry: an MLD report comes
            # behind a hop-by-hop header, and is housekeeping only once that is seen
            for _ in range(_MAX_EXTENSIONS):
                if proto == _IPV6_FRAGMENT and len(payload) >= 8:
                    (offset,) = struct.unpack("!H", payload[2:4])
                    whole = whole and offset & 0xFFF8 == 0
                    proto, payload = payload[0], payload[8:]
                elif proto in _IPV6_EXTENSIONS and len(payload) >= 8:
                    proto, payload = payload[0], payload[(payload[1] + 1) * 8 :]
                else:
                    break
        else:
            return None
        if whole and proto == _TCP and len(payload) >= 14:
            sport, dport = struct.unpack("!HH", payload[:4])
            return Packet(proto, src, dst, sport, dport, payload[13])
        if whole and proto == _UDP and len(payload) >= 8:
            sport, dport = struct.unpack("!HH", payload[:4])
            return Packet(proto, src, dst, sport, dport)
        if whole and proto in (_ICMP, _ICMPV6) and payload:
            return Packet(proto, src, dst, icmp_type=payload[0])
        return Packet(proto, src, dst)

    def run(self, raw: socket.socket) -> None:  # pragma: no cover - needs a raw socket
        """Read frames for ever; if that fails, the canary dies loudly instead of going blind."""
        try:
            while True:
                frame, address = raw.recvfrom(65535)
                self.inspect(frame, address[2], address[0])
        except BaseException as exc:
            print(f"canary: packet capture stopped: {exc!r}", file=sys.stderr, flush=True)
            os._exit(3)

    @staticmethod
    def open() -> socket.socket:  # pragma: no cover - needs NET_RAW
        return socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(_ETH_P_ALL))


def _allowed(values: list[str]) -> dict[str, CatcherIp]:
    allowed: dict[str, CatcherIp] = {}
    for value in values:
        name, sep, ip = value.partition("=")
        if not sep or not name:
            raise ValueError(f"--allow wants name=ip, got {value!r}")
        allowed[name] = ipaddress.ip_address(ip)
    return allowed


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - CI only
    parser = argparse.ArgumentParser(description="Smoke-run egress canary.")
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--ready", type=Path, help="file created once the canary listens")
    parser.add_argument("--allow", action="append", default=[], metavar="NAME=IP")
    parser.add_argument("--ip", help="own address (default: what the hostname resolves to)")
    parser.add_argument(
        "--host", help="this machine's address on the network: its broadcasts are not egress"
    )
    args = parser.parse_args(argv)
    try:
        own = ipaddress.ip_address(args.ip or socket.gethostbyname(socket.gethostname()))
        allowed = _allowed(args.allow)
        host = ipaddress.ip_address(args.host) if args.host else None
    except (ValueError, OSError) as exc:
        print(f"canary: {exc}", file=sys.stderr)
        return 2
    with args.record.open("a", encoding="utf-8") as stream:
        log = EgressLog(RequestRecorder(stream))
        resolver = CanaryResolver(own, log, allowed)
        quiet = DNSLogger("-request,-reply")
        for tcp in (False, True):
            DNSServer(
                resolver, port=_DNS_PORT, logger=quiet, tcp=tcp, handler=LenientDNSHandler
            ).start_thread()
        sniffer = ConnectionSniffer(own, log, host)
        threading.Thread(target=sniffer.run, args=(sniffer.open(),), daemon=True).start()
        if args.ready:
            args.ready.write_text(f"{own}\n", encoding="utf-8")
        stop = threading.Event()
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        stop.wait()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
