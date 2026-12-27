"""Safe download for importing from a URL.

Because the server sends a request to an address supplied by the user, access to the internal network
(SSRF) is blocked:

- Only `http` and `https`; a username/password in the address is not accepted.
- The host name is resolved; if ANY of the resolved addresses is not public (loopback, private network,
  link-local, the cloud metadata address 169.254.169.254, CGNAT, IPv6 local addresses...) the request is
  rejected.
- The connection is made to the checked IP address (the name is not resolved again): the check cannot be
  bypassed by changing the DNS record between the check and the connection (DNS rebinding). TLS verification
  is still done against the domain name.
- Redirects are followed manually and every hop goes through the same check.
- Total time and (decompressed) body size are limited; the environment's proxy settings are not used.
"""

import asyncio
import ipaddress
import socket
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpx

from ..config import settings

MAX_REDIRECTS = 5
MAX_URL_LENGTH = 2000
USER_AGENT = "RagLLM/1.0 (local document importer)"
ACCEPT = "text/html,application/xhtml+xml,text/plain;q=0.9,text/markdown;q=0.9,application/pdf;q=0.8,*/*;q=0.1"

# Content type → file extension to store under. Types not in the list are rejected.
CONTENT_TYPES = {
    "text/html": ".html",
    "application/xhtml+xml": ".html",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/x-markdown": ".md",
    "application/pdf": ".pdf",
}

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
# (host, port) → IP addresses. Tests pass a fake one.
Resolver = Callable[[str, int], Awaitable[list[IPAddress]]]

_NAT64 = ipaddress.ip_network("64:ff9b::/96")


class UrlError(ValueError):
    """`status`: the HTTP code the endpoint will return (400 invalid/blocked address, 502 download failed, 413, 415)."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class FetchedPage:
    url: str  # final address after redirects
    content: bytes
    content_type: str
    charset: str | None
    extension: str


def is_public_ip(ip: IPAddress) -> bool:
    """Is the address public? IPv4 addresses embedded in IPv6 (mapped, 6to4, NAT64, Teredo) are unpacked and checked."""
    if isinstance(ip, ipaddress.IPv6Address):
        embedded = ip.ipv4_mapped or ip.sixtofour
        if embedded is None and ip.teredo is not None:
            embedded = ip.teredo[1]
        if embedded is None and ip in _NAT64:
            embedded = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if embedded is not None:
            return is_public_ip(embedded)
    return ip.is_global and not ip.is_multicast


def validate_url(url: str) -> tuple[str, str, int]:
    """Validates the address; returns (scheme, host, port). Does no network access."""
    if not isinstance(url, str) or not url.strip():
        raise UrlError("The address is empty.")
    url = url.strip()
    if len(url) > MAX_URL_LENGTH:
        raise UrlError("The address is too long.")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise UrlError(f"The address could not be parsed: {exc}") from exc
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise UrlError("Only http and https addresses are accepted.")
    if parts.username is not None or parts.password is not None:
        raise UrlError("Addresses containing a user name or password are not accepted.")
    host = (parts.hostname or "").rstrip(".").lower()
    if not host:
        raise UrlError("The address has no host name.")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise UrlError("Requests to internal network addresses are not allowed.")
    # A host written as an IP is checked directly (without going to DNS).
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None and not is_public_ip(literal):
        raise UrlError("Requests to internal network addresses are not allowed.")
    if literal is None:
        try:
            host = host.encode("idna").decode("ascii")  # domain names with Turkish characters
        except UnicodeError as exc:
            raise UrlError("The host name is invalid.") from exc
    return scheme, host, port or (443 if scheme == "https" else 80)


async def resolve_host(host: str, port: int) -> list[IPAddress]:
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError) as exc:
        raise UrlError(f"The host name could not be resolved: {host}", 502) from exc
    addresses: list[IPAddress] = []
    for info in infos:
        # In IPv6 the address can carry a zone, as in "fe80::1%eth0".
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if ip not in addresses:
            addresses.append(ip)
    return addresses


async def checked_address(host: str, port: int, resolver: Resolver) -> IPAddress:
    """Resolves the host; if all addresses are public, returns the one to connect to (IPv4 preferred)."""
    addresses = await resolver(host, port)
    if not addresses:
        raise UrlError(f"The host name could not be resolved: {host}", 502)
    if not all(is_public_ip(ip) for ip in addresses):
        raise UrlError("Requests to internal network addresses are not allowed.")
    return next((ip for ip in addresses if ip.version == 4), addresses[0])


def _pinned_request(url: str, scheme: str, host: str, port: int, ip: IPAddress) -> tuple[str, dict, dict]:
    """Points the request at the checked IP: the address uses the IP, the `Host` header and TLS SNI the domain name."""
    parts = urlsplit(url)
    address = f"[{ip}]" if ip.version == 6 else str(ip)
    default_port = 443 if scheme == "https" else 80
    target = f"{scheme}://{address}:{port}{parts.path or '/'}" + (f"?{parts.query}" if parts.query else "")
    headers = {
        "Host": host if port == default_port else f"{host}:{port}",
        "User-Agent": USER_AGENT,
        "Accept": ACCEPT,
    }
    extensions = {"sni_hostname": host} if scheme == "https" else {}
    return target, headers, extensions


def _content_type(response: httpx.Response) -> tuple[str, str | None]:
    header = response.headers.get("content-type", "")
    media = header.split(";")[0].strip().lower()
    charset = None
    for param in header.split(";")[1:]:
        key, _, value = param.partition("=")
        if key.strip().lower() == "charset" and value.strip():
            charset = value.strip().strip("\"'")
    return media, charset


async def fetch_url(
    url: str,
    *,
    resolver: Resolver = resolve_host,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout: float | None = None,
    max_bytes: int | None = None,
) -> FetchedPage:
    """Downloads the address. Raises `UrlError` if it is blocked or fails."""
    timeout = settings.url_fetch_timeout if timeout is None else timeout
    max_bytes = settings.url_max_mb * 1024 * 1024 if max_bytes is None else max_bytes
    deadline = time.monotonic() + timeout
    current = url.strip() if isinstance(url, str) else url

    # trust_env=False: so the HTTP(S)_PROXY environment variables cannot bypass the check.
    async with httpx.AsyncClient(follow_redirects=False, trust_env=False, transport=transport) as client:
        for _hop in range(MAX_REDIRECTS + 1):
            scheme, host, port = validate_url(current)
            ip = await checked_address(host, port, resolver)
            target, headers, extensions = _pinned_request(current, scheme, host, port, ip)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise UrlError("The page could not be downloaded within the time limit.", 504)
            try:
                async with asyncio.timeout(remaining):
                    async with client.stream(
                        "GET", target, headers=headers, extensions=extensions, timeout=min(remaining, 10)
                    ) as response:
                        if response.status_code in (301, 302, 303, 307, 308):
                            location = response.headers.get("location")
                            if not location:
                                raise UrlError("The redirect response has no target address.", 502)
                            current = urljoin(current, location)
                            continue
                        if response.status_code >= 400:
                            raise UrlError(f"The page could not be downloaded: HTTP {response.status_code}", 502)
                        media, charset = _content_type(response)
                        if media not in CONTENT_TYPES:
                            raise UrlError(
                                f"Unsupported content type: {media or 'unknown'} "
                                "(must be HTML, plain text, Markdown or PDF).",
                                415,
                            )
                        limit_mb = max_bytes / (1024 * 1024)
                        declared = response.headers.get("content-length", "")
                        if declared.isdigit() and int(declared) > max_bytes:
                            raise UrlError(f"The page exceeds the {limit_mb:g} MB limit.", 413)
                        body = bytearray()
                        # aiter_bytes yields the body decompressed: the limit applies to the decompressed size.
                        async for chunk in response.aiter_bytes():
                            body.extend(chunk)
                            if len(body) > max_bytes:
                                raise UrlError(f"The page exceeds the {limit_mb:g} MB limit.", 413)
                        if not body:
                            raise UrlError("The page is empty.", 502)
                        return FetchedPage(current, bytes(body), media, charset, CONTENT_TYPES[media])
            except TimeoutError as exc:
                raise UrlError("The page could not be downloaded within the time limit.", 504) from exc
            except httpx.TimeoutException as exc:
                raise UrlError("The page could not be downloaded within the time limit.", 504) from exc
            except httpx.HTTPError as exc:
                raise UrlError(f"The page could not be downloaded: {type(exc).__name__}: {exc}", 502) from exc
    raise UrlError(f"Too many redirects (at most {MAX_REDIRECTS}).", 502)
