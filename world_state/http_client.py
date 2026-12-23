"""Polite HTTP client with request retries, per-host throttles and raw response cache."""
from __future__ import annotations
import hashlib
import json
import logging
import time
from pathlib import Path
from urllib.parse import urlparse
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

LOG = logging.getLogger(__name__)

class DownloadError(RuntimeError):
    pass

class HttpClient:
    def __init__(self, cache_dir: Path, user_agent: str, timeout: int = 35, session=None):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.last_request = {}
        self.session = session or requests.Session()
        retries = Retry(total=3, backoff_factor=1.2, status_forcelist=[429, 500, 502, 503, 504],
                        allowed_methods=["GET"], respect_retry_after_header=True)
        self.session.mount("https://", HTTPAdapter(max_retries=retries))
        # GDELT sometimes returns persistent 429s; do not hammer it with retries.
        # NewsSource falls back to a public RSS feed for discovery.
        self.session.mount("https://api.gdeltproject.org/", HTTPAdapter(max_retries=Retry(total=0)))
        self.session.headers.update({"User-Agent": user_agent or "NVDAWorldResearch/0.1 (contact: set SEC_USER_AGENT)",
                                     "Accept": "application/json,text/csv,text/plain,*/*"})

    def get(self, url: str, params: dict | None = None, ttl_hours: float = 0) -> bytes:
        # Cache exact URL/parameters to avoid repeated downloads of multi-megabyte SEC files.
        identity = json.dumps([url, params or {}], sort_keys=True, default=str)
        key = hashlib.sha256(identity.encode()).hexdigest()
        cache = self.cache_dir / (key + ".response")
        if ttl_hours and cache.exists() and (time.time() - cache.stat().st_mtime) < ttl_hours * 3600:
            return cache.read_bytes()
        hostname = urlparse(url).hostname or ""
        interval = 0.2 if hostname.endswith("sec.gov") else 5.2 if hostname.endswith("gdeltproject.org") else 0.25
        now = time.monotonic()
        delay = interval - (now - self.last_request.get(hostname, -1000))
        if delay > 0:
            time.sleep(delay)
        self.last_request[hostname] = time.monotonic()
        try:
            response = self.session.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            body = response.content
        except requests.RequestException as exc:
            # Do not silently treat stale cached data as a fresh successful update.
            raise DownloadError(f"GET {hostname} failed: {exc}") from exc
        if not body:
            raise DownloadError(f"GET {hostname} returned an empty response")
        temp = cache.with_suffix(".tmp")
        temp.write_bytes(body)
        temp.replace(cache)
        LOG.debug("Downloaded %s (%s bytes)", hostname, len(body))
        return body

    def json(self, url: str, params: dict | None = None, ttl_hours: float = 0) -> dict:
        try:
            value = json.loads(self.get(url, params=params, ttl_hours=ttl_hours))
        except (ValueError, UnicodeDecodeError) as exc:
            raise DownloadError(f"Invalid JSON from {url}: {exc}") from exc
        if not isinstance(value, dict):
            raise DownloadError(f"Expected JSON object from {url}")
        return value
