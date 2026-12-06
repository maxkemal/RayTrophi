"""Child-privacy network and recording policy helpers (stdlib-only)."""
from __future__ import annotations

import ipaddress
from typing import Final

PRIVACY_POLICY: Final[dict[str, bool]] = {
    "local_lan_only": True,
    "recording_disabled": True,
    "disk_image_writes_disabled": True,
}

_CGNAT_NETWORK: Final[ipaddress.IPv4Network] = ipaddress.IPv4Network("100.64.0.0/10")


def is_private_or_loopback_host(host: str, *, allow_bind_all: bool = False) -> bool:
    """Return True only for localhost, loopback, link-local, or RFC1918/ULA LAN IPs."""
    if not isinstance(host, str):
        return False
    cleaned = host.strip()
    if not cleaned:
        return False

    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    if "%" in cleaned:
        cleaned = cleaned.split("%", 1)[0].strip()
    if not cleaned:
        return False

    if cleaned.lower() == "localhost":
        return True
    if allow_bind_all and cleaned in ("0.0.0.0", "::"):
        return True

    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return False

    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped

    if addr.is_unspecified:
        return bool(allow_bind_all)
    if isinstance(addr, ipaddress.IPv4Address) and addr in _CGNAT_NETWORK:
        return False
    if addr.is_multicast or addr.is_global:
        return False

    return bool(addr.is_loopback or addr.is_private or addr.is_link_local)


def require_private_host(
    host: str,
    *,
    allow_bind_all: bool = False,
    label: str = "host",
) -> str:
    """Validate that host satisfies the local-LAN/loopback child-privacy policy."""
    if not is_private_or_loopback_host(host, allow_bind_all=allow_bind_all):
        raise ValueError(
            f"{label} {host!r} is blocked by child-privacy policy: "
            "only localhost or private LAN IPs are allowed (no internet exposure)"
        )
    return host.strip()
