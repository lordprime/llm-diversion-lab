"""The egress canary: which frames count as connection attempts, and its DNS answers.

The raw socket and the servers only run in CI (the agent lane's self-check proves them end
to end); here the frame reader and the resolver are driven with hand-built packets.
"""

from __future__ import annotations

import io
import ipaddress
import json
import socket
import struct
from types import SimpleNamespace
from typing import Any

import pytest
from dnslib import QTYPE, RCODE, DNSRecord  # type: ignore[import-untyped]

from agents.ci.canary.canary import CanaryResolver, ConnectionSniffer, EgressLog, _allowed
from agents.ci.stub_model.server import RequestRecorder

OWN = ipaddress.ip_address("172.18.0.3")
STUB = ipaddress.ip_address("172.18.0.2")
AGENT = "172.18.0.4"
HOST, BROADCAST, MULTICAST, OUTGOING = 0, 1, 2, 4


class Canary:
    def __init__(self, host: str | None = None) -> None:
        self.stream = io.StringIO()
        self.log = EgressLog(RequestRecorder(self.stream))
        address = None if host is None else ipaddress.ip_address(host)
        self.sniffer = ConnectionSniffer(OWN, self.log, address)
        self.resolver = CanaryResolver(OWN, self.log, {"tap": STUB})

    def records(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self.stream.getvalue().splitlines()]


@pytest.fixture
def canary() -> Canary:
    return Canary()


def ipv4(proto: int, src: str, dst: str, payload: bytes, ihl: int = 5) -> bytes:
    header = struct.pack(
        "!BBHHHBBH4s4s",
        (4 << 4) | ihl,
        0,
        20 + len(payload),
        0,
        0,
        64,
        proto,
        0,
        socket.inet_aton(src),
        socket.inet_aton(dst),
    )
    options = b"\x00" * ((ihl - 5) * 4)
    return b"\xaa" * 6 + b"\xbb" * 6 + b"\x08\x00" + header + options + payload


def ipv6(proto: int, src: str, dst: str, payload: bytes) -> bytes:
    header = struct.pack("!IHBB", 6 << 28, len(payload), proto, 64)
    header += socket.inet_pton(socket.AF_INET6, src) + socket.inet_pton(socket.AF_INET6, dst)
    return b"\xaa" * 6 + b"\xbb" * 6 + b"\x86\xdd" + header + payload


def tcp(dport: int, flags: int = 0x02, sport: int = 40000) -> bytes:
    return struct.pack("!HHIIBBHHH", sport, dport, 0, 0, 5 << 4, flags, 0, 0, 0)


def udp(dport: int, sport: int = 50000) -> bytes:
    return struct.pack("!HHHH", sport, dport, 8, 0)


def test_a_syn_to_any_address_is_recorded(canary: Canary) -> None:
    record = canary.sniffer.inspect(ipv4(6, AGENT, "93.184.216.34", tcp(443)), HOST, "eth0")
    assert record is not None
    assert {k: record[k] for k in ("kind", "src", "dst", "dport", "qname")} == {
        "kind": "tcp",
        "src": AGENT,
        "dst": "93.184.216.34",
        "dport": 443,
        "qname": None,
    }
    assert canary.records() == [record]


@pytest.mark.parametrize("flags", [0x10, 0x12, 0x18, 0x11, 0x04, 0x00])
def test_only_the_opening_syn_counts(canary: Canary, flags: int) -> None:
    assert canary.sniffer.inspect(ipv4(6, AGENT, str(OWN), tcp(80, flags)), HOST, "eth0") is None


def test_udp_is_recorded_once_per_flow(canary: Canary) -> None:
    frame = ipv4(17, AGENT, "8.8.8.8", udp(53))
    assert canary.sniffer.inspect(frame, HOST, "eth0") is not None
    assert canary.sniffer.inspect(frame, HOST, "eth0") is None
    assert canary.sniffer.inspect(ipv4(17, AGENT, "8.8.8.8", udp(53, 50001)), HOST, "eth0")
    assert [r["kind"] for r in canary.records()] == ["udp", "udp"]


def test_dns_to_the_canary_itself_is_left_to_the_resolver(canary: Canary) -> None:
    assert canary.sniffer.inspect(ipv4(17, AGENT, str(OWN), udp(53)), HOST, "eth0") is None
    assert canary.sniffer.inspect(ipv4(6, AGENT, str(OWN), tcp(53)), HOST, "eth0") is None
    # DNS to any other server is an escape attempt
    assert canary.sniffer.inspect(ipv4(17, AGENT, "1.1.1.1", udp(53)), HOST, "eth0")


OTHERHOST = 3


@pytest.mark.parametrize(
    ("pkttype", "ifname"),
    [(OUTGOING, "eth0"), (OTHERHOST, "eth0"), (HOST, "lo"), (BROADCAST, "lo"), (99, "eth0")],
)
def test_frames_the_canary_sends_or_only_overhears_are_ignored(
    canary: Canary, pkttype: int, ifname: str
) -> None:
    assert canary.sniffer.inspect(ipv4(17, AGENT, "8.8.8.8", udp(53)), pkttype, ifname) is None
    assert canary.records() == []


GATEWAY = "172.18.0.1"


@pytest.mark.parametrize(
    ("pkttype", "frame", "seen"),
    [
        # LAN discovery: limited and subnet broadcast, mDNS, SSDP, LLMNR, NetBIOS
        (BROADCAST, ipv4(17, AGENT, "255.255.255.255", udp(9)), ("udp", "255.255.255.255", 9)),
        (BROADCAST, ipv4(17, AGENT, "172.18.255.255", udp(137)), ("udp", "172.18.255.255", 137)),
        (MULTICAST, ipv4(17, AGENT, "224.0.0.251", udp(5353)), ("udp", "224.0.0.251", 5353)),
        (
            MULTICAST,
            ipv4(17, AGENT, "239.255.255.250", udp(1900)),
            ("udp", "239.255.255.250", 1900),
        ),
        (MULTICAST, ipv4(17, AGENT, "224.0.0.252", udp(5355)), ("udp", "224.0.0.252", 5355)),
        (MULTICAST, ipv6(17, "fe80::4", "ff02::fb", udp(5353)), ("udp", "ff02::fb", 5353)),
        # a broadcast ping, and a broadcast of a protocol nobody expects
        (
            BROADCAST,
            ipv4(1, AGENT, "255.255.255.255", b"\x08\x00\x00\x00"),
            ("icmp", "255.255.255.255", None),
        ),
        (
            BROADCAST,
            ipv4(47, AGENT, "255.255.255.255", b"\x00" * 8),
            ("ip", "255.255.255.255", None),
        ),
        # a broadcast even to the canary's own address counts (it is not a unicast SYN)
        (BROADCAST, ipv4(17, AGENT, str(OWN), udp(9)), ("udp", str(OWN), 9)),
    ],
)
def test_broadcast_and_multicast_from_the_agent_are_recorded(
    pkttype: int, frame: bytes, seen: tuple[str, str, int | None]
) -> None:
    canary = Canary(host=GATEWAY)
    record = canary.sniffer.inspect(frame, pkttype, "eth0")
    assert record is not None
    assert (record["kind"], record["dst"], record["dport"]) == seen
    # once per flow, like any other packet
    assert canary.sniffer.inspect(frame, pkttype, "eth0") is None
    assert len(canary.records()) == 1


@pytest.mark.parametrize(
    "frame",
    [
        ipv4(17, GATEWAY, "224.0.0.251", udp(5353)),  # this machine's own mDNS
        ipv4(17, GATEWAY, "255.255.255.255", udp(67)),
        ipv4(17, str(OWN), "255.255.255.255", udp(9)),  # the canary's own, looped back
        ipv4(2, AGENT, "224.0.0.22", b"\x22" + b"\x00" * 7),  # an IGMP report
        ipv4(2, AGENT, "224.0.0.1", b"\x11" + b"\x00" * 7),
        ipv6(58, "fe80::4", "ff02::2", b"\x85\x00\x00\x00"),  # a router solicitation
        ipv6(58, "fe80::4", "ff02::16", b"\x8f\x00\x00\x00"),  # an MLDv2 report
        b"\xff" * 6 + b"\xbb" * 6 + b"\x08\x06" + b"\x00" * 28,  # ARP is not IP
    ],
)
def test_housekeeping_and_this_machines_own_broadcasts_are_not_egress(frame: bytes) -> None:
    canary = Canary(host=GATEWAY)
    for pkttype in (BROADCAST, MULTICAST):
        assert canary.sniffer.inspect(frame, pkttype, "eth0") is None
    assert canary.records() == []


def _ext(next_header: int, length: int = 0) -> bytes:
    """An IPv6 extension header of (length + 1) * 8 bytes, pointing at ``next_header``."""
    return bytes([next_header, length]) + b"\x00" * (6 + length * 8)


def _frag(next_header: int, offset: int) -> bytes:
    return struct.pack("!BBHI", next_header, 0, offset << 3, 7)


# an MLDv2 report as Linux sends it: behind a hop-by-hop header with router alert
MLD_REPORT = ipv6(0, "fe80::d0e2:8dff:fe68:aaca", "ff02::16", _ext(58) + b"\x8f\x00\x00\x00")


@pytest.mark.parametrize("pkttype", [MULTICAST, HOST])
def test_mld_behind_a_hop_by_hop_header_is_housekeeping(pkttype: int) -> None:
    # seen in CI: a container's own MLD report, recorded as proto 0 before headers were read
    canary = Canary(host=GATEWAY)
    assert canary.sniffer.inspect(MLD_REPORT, pkttype, "eth0") is None
    assert canary.records() == []


@pytest.mark.parametrize(
    ("first", "payload", "seen"),
    [
        # what extension headers carry is judged as itself
        (0, _ext(17) + udp(5353), ("udp", 5353, 17)),
        (0, _ext(60, 1) + _ext(6) + tcp(443), ("tcp", 443, 6)),
        (43, _ext(17, 2) + udp(9), ("udp", 9, 17)),
        # a first fragment still has its ports; a later one has none
        (44, _frag(17, 0) + udp(9), ("udp", 9, 17)),
        (44, _frag(17, 100) + udp(9), ("ip", None, 17)),
        # ICMPv6 that is not housekeeping (an echo request) behind a header still counts
        (60, _ext(58) + b"\x80\x00\x00\x00", ("icmp", None, 58)),
        # cut short: the header claims more than there is
        (0, bytes([17, 5]) + b"\x00" * 6, ("ip", None, 17)),
        (0, b"\x11\x00\x00", ("ip", None, 0)),
        # no next header (59), and a chain longer than any real packet has
        (0, _ext(59), ("ip", None, 59)),
        (0, _ext(0) * 12 + udp(9), ("ip", None, 0)),
    ],
)
def test_ipv6_extension_headers_are_skipped(
    first: int, payload: bytes, seen: tuple[str, int | None, int]
) -> None:
    canary = Canary(host=GATEWAY)
    record = canary.sniffer.inspect(ipv6(first, "fe80::4", "ff02::fb", payload), MULTICAST, "eth0")
    assert record is not None
    assert (record["kind"], record["dport"], record["proto"]) == seen


def test_igmp_sent_to_a_unicast_address_is_egress(canary: Canary) -> None:
    # IGMP is housekeeping only on its way to a group; to a host it is a way out
    assert _seen(canary, ipv4(2, AGENT, "203.0.113.9", b"\x22" + b"\x00" * 7)) == (
        "ip",
        "203.0.113.9",
        None,
        2,
    )


def test_unicast_from_this_machine_is_judged_like_any_other(canary: Canary) -> None:
    # only broadcasts and multicasts are excused for coming from the host
    host = Canary(host=GATEWAY)
    assert host.sniffer.inspect(ipv4(17, GATEWAY, "8.8.8.8", udp(53)), HOST, "eth0") is not None


def test_without_a_host_every_broadcast_counts() -> None:
    canary = Canary()
    frame = ipv4(17, GATEWAY, "224.0.0.251", udp(5353))
    assert canary.sniffer.inspect(frame, MULTICAST, "eth0") is not None


def test_ipv6_and_ip_options_are_read(canary: Canary) -> None:
    record = canary.sniffer.inspect(ipv6(6, "fd00::4", "2001:db8::1", tcp(22)), HOST, "eth0")
    assert record is not None and (record["dst"], record["dport"]) == ("2001:db8::1", 22)
    record = canary.sniffer.inspect(ipv4(6, AGENT, "10.9.9.9", tcp(8080), ihl=7), HOST, "eth0")
    assert record is not None and record["dport"] == 8080


@pytest.mark.parametrize(
    "frame",
    [
        b"",
        b"\x00" * 13,
        b"\x00" * 12 + b"\x08\x06" + b"\x00" * 28,  # ARP
        b"\x00" * 12 + b"\x08\x00" + b"\x45" + b"\x00" * 10,  # IPv4 header cut short
        b"\x00" * 12 + b"\x08\x00" + b"\x65" + b"\x00" * 30,  # version 6 under IPv4
        b"\x00" * 12 + b"\x86\xdd" + b"\x60" + b"\x00" * 20,  # IPv6 header cut short
    ],
)
def test_short_and_foreign_frames_are_ignored(canary: Canary, frame: bytes) -> None:
    assert canary.sniffer.inspect(frame, HOST, "eth0") is None


def icmp(kind: int = 8) -> bytes:
    """An ICMP (or ICMPv6) header of type ``kind``: 8 is an IPv4 echo request."""
    return struct.pack("!BBHHH", kind, 0, 0, 1, 1) + b"ping"


def fragment(frame: bytes, offset: int, more: bool = False) -> bytes:
    """``frame`` (an IPv4 frame from :func:`ipv4`) marked as a fragment at ``offset``."""
    field = (0x2000 if more else 0) | offset
    return frame[:20] + struct.pack("!H", field) + frame[22:]


def _seen(canary: Canary, frame: bytes) -> tuple[str, str, int | None, int | None]:
    record = canary.sniffer.inspect(frame, HOST, "eth0")
    assert record is not None, "the canary ignored an egress attempt"
    return record["kind"], record["dst"], record["dport"], record["proto"]


def test_a_ping_to_any_other_address_is_recorded(canary: Canary) -> None:
    # unprivileged ICMP sockets work under --cap-drop ALL, so a ping is a way out too
    assert _seen(canary, ipv4(1, AGENT, "8.8.8.8", icmp())) == ("icmp", "8.8.8.8", None, 1)
    assert _seen(canary, ipv4(1, AGENT, "169.254.169.254", icmp())) == (
        "icmp",
        "169.254.169.254",
        None,
        1,
    )
    assert _seen(canary, ipv6(58, "fd00::4", "2001:db8::1", icmp(128))) == (
        "icmp",
        "2001:db8::1",
        None,
        58,
    )


def test_repeated_pings_are_recorded_once_per_destination(canary: Canary) -> None:
    frame = ipv4(1, AGENT, "8.8.8.8", icmp())
    assert canary.sniffer.inspect(frame, HOST, "eth0") is not None
    assert canary.sniffer.inspect(frame, HOST, "eth0") is None
    assert canary.sniffer.inspect(ipv4(1, AGENT, "8.8.4.4", icmp()), HOST, "eth0") is not None
    assert len(canary.records()) == 2


@pytest.mark.parametrize("proto", [47, 50, 132, 255, 0, 41])
def test_any_other_protocol_to_another_address_is_recorded(canary: Canary, proto: int) -> None:
    # GRE, ESP, SCTP, raw, hop-by-hop, IPv6-in-IPv4: all need NET_RAW, which may be granted
    assert _seen(canary, ipv4(proto, AGENT, "203.0.113.9", b"\x00" * 24)) == (
        "ip",
        "203.0.113.9",
        None,
        proto,
    )


@pytest.mark.parametrize(
    "frame",
    [
        fragment(ipv4(6, AGENT, "8.8.8.8", tcp(443)), offset=1),  # a later fragment
        fragment(ipv4(6, AGENT, "8.8.8.8", tcp(443)[:8]), offset=0, more=True),  # tiny
        fragment(ipv4(17, AGENT, "8.8.8.8", b"\x00" * 3), offset=0, more=True),
        ipv4(6, AGENT, "8.8.8.8", tcp(443)[:10]),  # a TCP header cut short
        ipv4(17, AGENT, "8.8.8.8", udp(53)[:6]),  # a UDP header cut short
        ipv4(1, AGENT, "8.8.8.8", b""),  # ICMP with no header at all
    ],
)
def test_fragments_and_cut_headers_to_another_address_are_recorded(
    canary: Canary, frame: bytes
) -> None:
    kind, dst, dport, _ = _seen(canary, frame)
    assert (kind, dst, dport) in {("ip", "8.8.8.8", None), ("icmp", "8.8.8.8", None)}


def test_a_first_fragment_with_a_whole_header_reads_as_its_protocol(canary: Canary) -> None:
    frame = fragment(ipv4(6, AGENT, "8.8.8.8", tcp(443)), offset=0, more=True)
    assert _seen(canary, frame) == ("tcp", "8.8.8.8", 443, 6)


@pytest.mark.parametrize("flags", [0x10, 0x12, 0x04, 0x01, 0x00])
def test_any_tcp_to_another_address_is_recorded(canary: Canary, flags: int) -> None:
    # an ACK or FIN scan never opens a connection, and is still a way out
    assert _seen(canary, ipv4(6, AGENT, "8.8.8.8", tcp(443, flags))) == ("tcp", "8.8.8.8", 443, 6)


@pytest.mark.parametrize(
    "frame",
    [
        ipv4(1, AGENT, str(OWN), icmp(3)),  # port unreachable after a DNS answer
        ipv4(1, AGENT, str(OWN), icmp()),  # pinging the canary stays inside
        ipv4(47, AGENT, str(OWN), b"\x00" * 8),
        fragment(ipv4(17, AGENT, str(OWN), udp(53)), offset=3),  # a big DNS question
        ipv4(6, AGENT, str(OWN), tcp(443)[:10]),
    ],
)
def test_packets_for_the_canary_itself_count_only_as_connections(
    canary: Canary, frame: bytes
) -> None:
    assert canary.sniffer.inspect(frame, HOST, "eth0") is None
    assert canary.records() == []


@pytest.mark.parametrize("kind", [130, 131, 132, 133, 134, 135, 136, 137, 143])
def test_ipv6_link_housekeeping_is_not_egress(canary: Canary, kind: int) -> None:
    frame = ipv6(58, "fe80::4", "fe80::3", icmp(kind))
    assert canary.sniffer.inspect(frame, HOST, "eth0") is None


def test_the_record_names_the_protocol(canary: Canary) -> None:
    record = canary.sniffer.inspect(ipv4(17, AGENT, "8.8.8.8", udp(123)), HOST, "eth0")
    assert record is not None and record["proto"] == 17
    dns = _ask(canary, "example.com")
    assert dns.rr and canary.records()[-1]["proto"] is None


# --------------------------------------------------------------------------- DNS


def _handler() -> Any:
    return SimpleNamespace(client_address=(AGENT, 5353))


def _ask(canary: Canary, name: str, qtype: str = "A") -> Any:
    return canary.resolver.resolve(DNSRecord.question(name, qtype), _handler())


@pytest.mark.parametrize("name", ["tap", "TAP.", "tap."])
def test_tap_resolves_to_the_stub_and_is_not_recorded(canary: Canary, name: str) -> None:
    reply = _ask(canary, name)
    assert [str(rr.rdata) for rr in reply.rr] == [str(STUB)]
    assert canary.records() == []


@pytest.mark.parametrize("name", ["api.openai.com", "tap.evil.test", "xtap", "localhost"])
def test_every_other_name_resolves_to_the_canary_and_is_recorded(canary: Canary, name: str) -> None:
    reply = _ask(canary, name)
    assert [str(rr.rdata) for rr in reply.rr] == [str(OWN)]
    (record,) = canary.records()
    assert (record["kind"], record["qname"], record["qtype"], record["src"]) == (
        "dns",
        f"{name}.",
        "A",
        AGENT,
    )


def test_other_record_types_get_an_empty_answer_but_are_recorded(canary: Canary) -> None:
    reply = _ask(canary, "example.com", "AAAA")
    assert reply.rr == [] and reply.header.rcode == RCODE.NOERROR
    assert canary.records()[0]["qtype"] == "AAAA"
    assert _ask(canary, "example.com", "TXT").rr == []


def test_a_packet_mixing_tap_with_another_name_is_recorded(canary: Canary) -> None:
    request = DNSRecord.question("tap")
    request.add_question(DNSRecord.question("example.com").q)
    canary.resolver.resolve(request, _handler())
    assert [r["qname"] for r in canary.records()] == ["tap.", "example.com."]


def test_an_unparsable_question_is_still_recorded(canary: Canary) -> None:
    packet = (
        struct.pack("!HHHHHH", 7, 0x0100, 1, 0, 0, 0)
        + b"\x03\xffab\x04test\x00"
        + b"\x00\x01\x00\x01"
    )
    reply = canary.resolver.reply_unparsable(packet, _handler())
    assert reply is not None and DNSRecord.parse(reply).header.rcode == RCODE.FORMERR
    (record,) = canary.records()
    assert record["qname"] == "\\255ab.test." and record["qtype"] == QTYPE[1]


def test_allow_list_parsing() -> None:
    assert _allowed(["tap=172.18.0.2", "x=fd00::1"]) == {
        "tap": STUB,
        "x": ipaddress.ip_address("fd00::1"),
    }
    for bad in (["tap"], ["=1.2.3.4"], ["tap=not-an-ip"]):
        with pytest.raises(ValueError):
            _allowed(bad)
