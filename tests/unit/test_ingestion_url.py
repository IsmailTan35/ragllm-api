"""URL import: address validation and internal-network (SSRF) protection. Needs no network: DNS and HTTP are fake."""

import asyncio
import ipaddress

import httpx
import pytest

from app.ingest import urlfetch
from app.ingest.urlfetch import UrlError, fetch_url, is_public_ip, validate_url

PUBLIC = "93.184.216.34"


def resolver(table: dict[str, list[str]]):
    """Fake DNS: {host: [ip, ...]}. A name not in the table cannot be resolved."""
    calls: list[str] = []

    async def resolve(host: str, _port: int):
        calls.append(host)
        if host not in table:
            raise UrlError(f"The host name could not be resolved: {host}", 502)
        return [ipaddress.ip_address(ip) for ip in table[host]]

    resolve.calls = calls
    return resolve


def fetch(url: str, handler, table: dict[str, list[str]], **kwargs):
    return asyncio.run(fetch_url(url, resolver=resolver(table), transport=httpx.MockTransport(handler), **kwargs))


def html_response(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, content=b"<p>Merhaba</p>")


# ---------------------------------------------------------------------------- address validation


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1", "127.8.9.1", "0.0.0.0", "10.0.0.5", "172.16.0.1", "172.31.255.254", "192.168.1.1",
        "169.254.169.254", "169.254.0.1", "100.64.0.1", "224.0.0.1", "255.255.255.255", "192.0.2.1",
        "::1", "::", "fe80::1", "fc00::1", "fd12:3456::1", "ff02::1",
        "::ffff:127.0.0.1", "::ffff:10.0.0.1", "::ffff:169.254.169.254", "64:ff9b::7f00:1", "2002:7f00:1::",
    ],
)  # fmt: skip
def test_internal_addresses_are_not_public(ip):
    assert is_public_ip(ipaddress.ip_address(ip)) is False


@pytest.mark.parametrize("ip", [PUBLIC, "8.8.8.8", "1.1.1.1", "2606:4700:4700::1111", "::ffff:8.8.8.8"])
def test_internet_addresses_are_public(ip):
    assert is_public_ip(ipaddress.ip_address(ip)) is True


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost",
        "http://localhost:8000/api/health",
        "http://LOCALHOST./",
        "http://api.localhost/",
        "http://127.0.0.1",
        "http://127.0.0.1:5432/",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.1.2.3/",
        "http://192.168.0.10/yonetim",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[fe80::1]/",
        "http://0.0.0.0/",
        "http://servis.internal/",
        "http://yazici.local/",
    ],
)
def test_internal_urls_are_rejected_without_network(url):
    with pytest.raises(UrlError, match="internal network") as error:
        validate_url(url)
    assert error.value.status == 400


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("ftp://example.com/dosya", "http and https"),
        ("file:///etc/passwd", "http and https"),
        ("gopher://example.com/", "http and https"),
        ("javascript:alert(1)", "http and https"),
        ("example.com/sayfa", "http and https"),
        ("http://", "host name"),
        ("http://kullanici:parola@example.com/", "password"),
        ("http://example.com:99999/", "could not be parsed"),
        ("", "empty"),
        ("http://example.com/" + "a" * 3000, "too long"),
    ],
)
def test_malformed_urls_are_rejected(url, message):
    with pytest.raises(UrlError, match=message):
        validate_url(url)


def test_valid_url_parts():
    assert validate_url("https://Example.com/a?b=1") == ("https", "example.com", 443)
    assert validate_url(" http://example.com:8080/ ") == ("http", "example.com", 8080)
    assert validate_url(f"http://{PUBLIC}/") == ("http", PUBLIC, 80)
    # A domain name with Turkish characters is converted to punycode.
    assert validate_url("https://örnek.com/")[1] == "xn--rnek-4qa.com"


# ---------------------------------------------------------------------------- download


def test_fetch_connects_to_checked_ip_and_keeps_host_header():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return html_response(request)

    page = fetch("https://example.com/yol?x=1", handler, {"example.com": [PUBLIC]})
    assert (page.content, page.content_type, page.charset, page.extension) == (
        b"<p>Merhaba</p>", "text/html", "utf-8", ".html",
    )  # fmt: skip
    assert page.url == "https://example.com/yol?x=1"
    request = seen[0]
    # The connection is made to the checked IP (the name is not resolved again); Host and SNI carry the domain name.
    assert str(request.url) == f"https://{PUBLIC}:443/yol?x=1" or str(request.url) == f"https://{PUBLIC}/yol?x=1"
    assert request.headers["host"] == "example.com"
    assert request.extensions["sni_hostname"] == "example.com"


def test_dns_name_resolving_to_private_address_is_rejected():
    def handler(_request):
        raise AssertionError("iç ağ adresine istek atılmamalı")

    for ip in ("127.0.0.1", "10.0.0.7", "169.254.169.254", "::1"):
        with pytest.raises(UrlError, match="internal network"):
            fetch("http://masum-gorunen.example/", handler, {"masum-gorunen.example": [ip]})


def test_any_private_address_among_several_rejects_the_host():
    def handler(_request):
        raise AssertionError("istek atılmamalı")

    with pytest.raises(UrlError, match="internal network"):
        fetch("http://karisik.example/", handler, {"karisik.example": [PUBLIC, "192.168.1.5"]})


@pytest.mark.parametrize(
    "target",
    [
        "http://127.0.0.1:8000/api/health",
        "http://localhost/",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/",
        "http://ic-servis.example/",  # innocent name, resolves to a private address
        "//192.168.1.1/",
        "ftp://example.com/",
    ],
)
def test_redirect_to_internal_address_is_rejected(target):
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.headers["host"])
        if request.headers["host"] == "acik.example":
            return httpx.Response(302, headers={"location": target})
        raise AssertionError(f"yönlendirme hedefine istek atılmamalı: {request.url}")

    with pytest.raises(UrlError) as error:
        fetch("http://acik.example/", handler, {"acik.example": [PUBLIC], "ic-servis.example": ["10.9.8.7"]})
    assert error.value.status == 400
    assert hosts == ["acik.example"]


def test_redirect_between_public_hosts_is_followed_and_each_hop_is_checked():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers["host"] == "eski.example":
            return httpx.Response(301, headers={"location": "https://yeni.example/sayfa"})
        return html_response(request)

    resolve = resolver({"eski.example": [PUBLIC], "yeni.example": ["8.8.8.8"]})
    page = asyncio.run(fetch_url("http://eski.example/", resolver=resolve, transport=httpx.MockTransport(handler)))
    assert page.url == "https://yeni.example/sayfa"
    assert resolve.calls == ["eski.example", "yeni.example"]


def test_relative_redirect_is_resolved_against_current_url():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/a":
            return httpx.Response(307, headers={"location": "/b"})
        return html_response(request)

    assert fetch("http://example.com/a", handler, {"example.com": [PUBLIC]}).url == "http://example.com/b"


def test_too_many_redirects():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": request.url.path + "x"})

    with pytest.raises(UrlError, match="redirects") as error:
        fetch("http://example.com/", handler, {"example.com": [PUBLIC]})
    assert error.value.status == 502


def test_size_limit_applies_to_declared_and_actual_body():
    def declared(_request):
        return httpx.Response(200, headers={"content-type": "text/html", "content-length": "5000"}, content=b"x")

    def streamed(_request):
        return httpx.Response(200, headers={"content-type": "text/html"}, content=b"x" * 5000)

    for handler in (declared, streamed):
        with pytest.raises(UrlError, match="exceeds the") as error:
            fetch("http://example.com/", handler, {"example.com": [PUBLIC]}, max_bytes=1000)
        assert error.value.status == 413


@pytest.mark.parametrize(
    ("content_type", "extension"),
    [("text/html", ".html"), ("application/xhtml+xml", ".html"), ("text/plain; charset=iso-8859-9", ".txt"),
     ("text/markdown", ".md"), ("application/pdf", ".pdf")],
)  # fmt: skip
def test_supported_content_types(content_type, extension):
    page = fetch(
        "http://example.com/",
        lambda _r: httpx.Response(200, headers={"content-type": content_type}, content=b"veri"),
        {"example.com": [PUBLIC]},
    )
    assert page.extension == extension


@pytest.mark.parametrize("content_type", ["application/json", "image/png", "application/octet-stream", ""])
def test_unsupported_content_type_is_rejected(content_type):
    headers = {"content-type": content_type} if content_type else {}
    with pytest.raises(UrlError, match="content type") as error:
        handler = lambda _r: httpx.Response(200, headers=headers, content=b"{}")  # noqa: E731
        fetch("http://example.com/", handler, {"example.com": [PUBLIC]})
    assert error.value.status == 415


def test_http_error_unresolvable_host_and_timeout():
    with pytest.raises(UrlError, match="HTTP 404") as error:
        fetch("http://example.com/", lambda _r: httpx.Response(404), {"example.com": [PUBLIC]})
    assert error.value.status == 502

    with pytest.raises(UrlError, match="could not be resolved"):
        fetch("http://yok.example/", html_response, {})

    def slow(_request):
        raise httpx.ReadTimeout("yavaş")

    with pytest.raises(UrlError, match="time limit") as error:
        fetch("http://example.com/", slow, {"example.com": [PUBLIC]})
    assert error.value.status == 504

    with pytest.raises(UrlError, match="time limit"):
        fetch("http://example.com/", html_response, {"example.com": [PUBLIC]}, timeout=0)


def test_environment_proxies_are_ignored(monkeypatch):
    # Even if a proxy is defined the request does not go to it (the proxy would resolve the checked address).
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:3128")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
    assert fetch("http://example.com/", html_response, {"example.com": [PUBLIC]}).content == b"<p>Merhaba</p>"
    assert urlfetch.MAX_REDIRECTS == 5
