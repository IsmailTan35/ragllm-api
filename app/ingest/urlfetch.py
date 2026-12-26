"""URL'den içe aktarma için güvenli indirme.

Sunucu, kullanıcının verdiği adrese istek attığı için iç ağa erişim (SSRF) engellenir:

- Yalnızca `http` ve `https`; adreste kullanıcı adı/parola kabul edilmez.
- Ana makine adı çözülür; çözülen adreslerden HERHANGİ biri herkese açık değilse (loopback, özel ağ,
  link-local, bulut üstveri adresi 169.254.169.254, CGNAT, IPv6 yerel adresleri...) istek reddedilir.
- Bağlantı, denetlenen IP adresine kurulur (ad yeniden çözülmez): denetimle bağlantı arasında DNS kaydını
  değiştirerek (DNS rebinding) denetimi atlatmak mümkün olmaz. TLS doğrulaması yine alan adına göre yapılır.
- Yönlendirmeler elle izlenir ve her adım aynı denetimden geçer.
- Toplam süre ve (açılmış) gövde boyutu sınırlıdır; ortamdaki proxy ayarları kullanılmaz.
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
USER_AGENT = "RagLLM/1.0 (yerel belge aktarici)"
ACCEPT = "text/html,application/xhtml+xml,text/plain;q=0.9,text/markdown;q=0.9,application/pdf;q=0.8,*/*;q=0.1"

# İçerik türü → saklanacak dosya uzantısı. Listede olmayan türler reddedilir.
CONTENT_TYPES = {
    "text/html": ".html",
    "application/xhtml+xml": ".html",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/x-markdown": ".md",
    "application/pdf": ".pdf",
}

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
# (ana makine, port) → IP adresleri. Testte sahtesi verilir.
Resolver = Callable[[str, int], Awaitable[list[IPAddress]]]

_NAT64 = ipaddress.ip_network("64:ff9b::/96")


class UrlError(ValueError):
    """`status`: uç noktanın döndüreceği HTTP kodu (400 geçersiz/engelli adres, 502 indirilemedi, 413, 415)."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class FetchedPage:
    url: str  # yönlendirmelerden sonraki son adres
    content: bytes
    content_type: str
    charset: str | None
    extension: str


def is_public_ip(ip: IPAddress) -> bool:
    """Adres internete açık mı? IPv6 içine gömülü IPv4 adresleri (eşlenmiş, 6to4, NAT64, Teredo) açılıp denetlenir."""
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
    """Adresi denetler; (şema, ana makine, port) döndürür. Ağ erişimi yapmaz."""
    if not isinstance(url, str) or not url.strip():
        raise UrlError("Adres boş.")
    url = url.strip()
    if len(url) > MAX_URL_LENGTH:
        raise UrlError("Adres çok uzun.")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise UrlError(f"Adres çözümlenemedi: {exc}") from exc
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise UrlError("Yalnızca http ve https adresleri kabul edilir.")
    if parts.username is not None or parts.password is not None:
        raise UrlError("Kullanıcı adı ya da parola içeren adresler kabul edilmez.")
    host = (parts.hostname or "").rstrip(".").lower()
    if not host:
        raise UrlError("Adreste ana makine adı yok.")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise UrlError("İç ağ adreslerine istek atılamaz.")
    # IP olarak yazılmış ana makine doğrudan denetlenir (DNS'e gitmeden).
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None and not is_public_ip(literal):
        raise UrlError("İç ağ adreslerine istek atılamaz.")
    if literal is None:
        try:
            host = host.encode("idna").decode("ascii")  # Türkçe karakterli alan adları
        except UnicodeError as exc:
            raise UrlError("Ana makine adı geçersiz.") from exc
    return scheme, host, port or (443 if scheme == "https" else 80)


async def resolve_host(host: str, port: int) -> list[IPAddress]:
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError) as exc:
        raise UrlError(f"Ana makine adı çözülemedi: {host}", 502) from exc
    addresses: list[IPAddress] = []
    for info in infos:
        # IPv6'da adres "fe80::1%eth0" biçiminde bölge taşıyabilir.
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if ip not in addresses:
            addresses.append(ip)
    return addresses


async def checked_address(host: str, port: int, resolver: Resolver) -> IPAddress:
    """Ana makineyi çözer; adreslerin hepsi herkese açıksa bağlanılacak olanı döndürür (IPv4 tercih edilir)."""
    addresses = await resolver(host, port)
    if not addresses:
        raise UrlError(f"Ana makine adı çözülemedi: {host}", 502)
    if not all(is_public_ip(ip) for ip in addresses):
        raise UrlError("İç ağ adreslerine istek atılamaz.")
    return next((ip for ip in addresses if ip.version == 4), addresses[0])


def _pinned_request(url: str, scheme: str, host: str, port: int, ip: IPAddress) -> tuple[str, dict, dict]:
    """İsteği denetlenen IP'ye yöneltir: adres IP ile, `Host` başlığı ve TLS SNI alan adıyla kurulur."""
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
    """Adresi indirir. Engelli ya da hatalı durumda `UrlError` fırlatır."""
    timeout = settings.url_fetch_timeout if timeout is None else timeout
    max_bytes = settings.url_max_mb * 1024 * 1024 if max_bytes is None else max_bytes
    deadline = time.monotonic() + timeout
    current = url.strip() if isinstance(url, str) else url

    # trust_env=False: HTTP(S)_PROXY ortam değişkenleri denetimi dolanmasın.
    async with httpx.AsyncClient(follow_redirects=False, trust_env=False, transport=transport) as client:
        for _hop in range(MAX_REDIRECTS + 1):
            scheme, host, port = validate_url(current)
            ip = await checked_address(host, port, resolver)
            target, headers, extensions = _pinned_request(current, scheme, host, port, ip)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise UrlError("Sayfa süre sınırı içinde indirilemedi.", 504)
            try:
                async with asyncio.timeout(remaining):
                    async with client.stream(
                        "GET", target, headers=headers, extensions=extensions, timeout=min(remaining, 10)
                    ) as response:
                        if response.status_code in (301, 302, 303, 307, 308):
                            location = response.headers.get("location")
                            if not location:
                                raise UrlError("Yönlendirme cevabında hedef adres yok.", 502)
                            current = urljoin(current, location)
                            continue
                        if response.status_code >= 400:
                            raise UrlError(f"Sayfa indirilemedi: HTTP {response.status_code}", 502)
                        media, charset = _content_type(response)
                        if media not in CONTENT_TYPES:
                            raise UrlError(
                                f"Desteklenmeyen içerik türü: {media or 'bilinmiyor'} "
                                "(HTML, düz metin, Markdown ya da PDF olmalı).",
                                415,
                            )
                        limit_mb = max_bytes / (1024 * 1024)
                        declared = response.headers.get("content-length", "")
                        if declared.isdigit() and int(declared) > max_bytes:
                            raise UrlError(f"Sayfa {limit_mb:g} MB sınırını aşıyor.", 413)
                        body = bytearray()
                        # aiter_bytes sıkıştırılmış gövdeyi açarak verir: sınır açılmış boyuta uygulanır.
                        async for chunk in response.aiter_bytes():
                            body.extend(chunk)
                            if len(body) > max_bytes:
                                raise UrlError(f"Sayfa {limit_mb:g} MB sınırını aşıyor.", 413)
                        if not body:
                            raise UrlError("Sayfa boş.", 502)
                        return FetchedPage(current, bytes(body), media, charset, CONTENT_TYPES[media])
            except TimeoutError as exc:
                raise UrlError("Sayfa süre sınırı içinde indirilemedi.", 504) from exc
            except httpx.TimeoutException as exc:
                raise UrlError("Sayfa süre sınırı içinde indirilemedi.", 504) from exc
            except httpx.HTTPError as exc:
                raise UrlError(f"Sayfa indirilemedi: {type(exc).__name__}: {exc}", 502) from exc
    raise UrlError(f"Çok fazla yönlendirme (en fazla {MAX_REDIRECTS}).", 502)
