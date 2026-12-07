from __future__ import annotations

import hashlib
import io
import json
import urllib.error
import urllib.parse
from pathlib import Path
from typing import Any

import pytest

from gpupie.providers.colab import ColabAuthError, ColabTokenManager


class _FakeHTTPResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _write_adc(path: Path, *, client_id: str = "cid-1", refresh_token: str = "rt-1") -> None:
    path.write_text(
        json.dumps(
            {
                "client_id": client_id,
                "client_secret": "csec-1",
                "refresh_token": refresh_token,
                "quota_project_id": "proj-1",
            }
        ),
        encoding="utf-8",
    )


def test_colab_token_disk_cache_hit_permissions_and_env_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adc_file = tmp_path / "adc.json"
    _write_adc(adc_file, client_id="cid-alpha", refresh_token="rt-secret-1")
    cache_file = tmp_path / "nested" / "colab_access_token.json"
    monkeypatch.setenv("GPUPIE_COLAB_TOKEN_CACHE", str(cache_file))

    now = 1_000.0
    http_calls = 0

    def fake_urlopen(req: Any, timeout: int = 30) -> _FakeHTTPResponse:
        nonlocal http_calls
        http_calls += 1
        return _FakeHTTPResponse(
            json.dumps({"access_token": f"at-{http_calls}", "expires_in": 3600}).encode("utf-8")
        )

    mgr1 = ColabTokenManager(adc_path=adc_file, urlopen=fake_urlopen, clock=lambda: now)
    tok1, qp1 = mgr1.get_credentials()
    assert (tok1, qp1) == ("at-1", "proj-1")
    assert http_calls == 1
    assert cache_file.exists()
    assert (cache_file.stat().st_mode & 0o777) == 0o600

    raw_text = cache_file.read_text(encoding="utf-8")
    assert "rt-secret-1" not in raw_text
    assert "csec-1" not in raw_text
    expected_prefix = hashlib.sha256(b"rt-secret-1").hexdigest()[:16]
    expected_key = f"cid-alpha:{expected_prefix}"
    payload = json.loads(raw_text)
    assert expected_key in payload["tokens"]
    entry = payload["tokens"][expected_key]
    assert entry["access_token"] == "at-1"
    assert entry["expires_at"] == pytest.approx(1_000.0 + 3600 - 120)

    mgr2 = ColabTokenManager(adc_path=adc_file, urlopen=fake_urlopen, clock=lambda: now + 60.0)
    tok2, qp2 = mgr2.get_credentials()
    assert (tok2, qp2) == ("at-1", "proj-1")
    assert http_calls == 1


def test_colab_token_disk_cache_expiry_and_rotation_invalidation(tmp_path: Path) -> None:
    adc_file = tmp_path / "adc.json"
    _write_adc(adc_file, client_id="cid-beta", refresh_token="rt-v1")
    cache_file = tmp_path / "cache.json"

    now = 2_000.0
    seen_refresh_tokens: list[str] = []

    def fake_urlopen(req: Any, timeout: int = 30) -> _FakeHTTPResponse:
        form = urllib.parse.parse_qs(req.data.decode("utf-8"))
        seen_refresh_tokens.append(form["refresh_token"][0])
        return _FakeHTTPResponse(
            json.dumps(
                {"access_token": f"at-{len(seen_refresh_tokens)}", "expires_in": 3600}
            ).encode("utf-8")
        )

    mgr = ColabTokenManager(
        adc_path=adc_file,
        urlopen=fake_urlopen,
        clock=lambda: now,
        cache_path=cache_file,
    )
    assert mgr.get_credentials()[0] == "at-1"
    assert len(seen_refresh_tokens) == 1

    now = 2_000.0 + 3600 - 121
    mgr_before_margin = ColabTokenManager(
        adc_path=adc_file,
        urlopen=fake_urlopen,
        clock=lambda: now,
        cache_path=cache_file,
    )
    assert mgr_before_margin.get_credentials()[0] == "at-1"
    assert len(seen_refresh_tokens) == 1

    now = 2_000.0 + 3600 - 120
    mgr_at_margin = ColabTokenManager(
        adc_path=adc_file,
        urlopen=fake_urlopen,
        clock=lambda: now,
        cache_path=cache_file,
    )
    assert mgr_at_margin.get_credentials()[0] == "at-2"
    assert len(seen_refresh_tokens) == 2

    _write_adc(adc_file, client_id="cid-beta", refresh_token="rt-v2")
    assert mgr_at_margin.get_credentials()[0] == "at-3"
    assert seen_refresh_tokens == ["rt-v1", "rt-v1", "rt-v2"]

    mgr_v2_cached = ColabTokenManager(
        adc_path=adc_file,
        urlopen=fake_urlopen,
        clock=lambda: now + 10.0,
        cache_path=cache_file,
    )
    assert mgr_v2_cached.get_credentials()[0] == "at-3"
    assert len(seen_refresh_tokens) == 3


def test_colab_token_invalid_grant_400_invalidates_cached_entry(tmp_path: Path) -> None:
    adc_file = tmp_path / "adc.json"
    _write_adc(adc_file, client_id="cid-gamma", refresh_token="rt-revoked")
    cache_file = tmp_path / "cache.json"

    now = 3_000.0
    fail_next = False

    def fake_urlopen(req: Any, timeout: int = 30) -> _FakeHTTPResponse:
        if fail_next:
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=400,
                msg="Bad Request",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(
                    b'{"error":"invalid_grant","error_description":"Token has been expired or revoked."}'
                ),
            )
        return _FakeHTTPResponse(
            json.dumps({"access_token": "at-initial", "expires_in": 3600}).encode("utf-8")
        )

    mgr = ColabTokenManager(
        adc_path=adc_file,
        urlopen=fake_urlopen,
        clock=lambda: now,
        cache_path=cache_file,
    )
    assert mgr.get_credentials()[0] == "at-initial"
    key = f"cid-gamma:{hashlib.sha256(b'rt-revoked').hexdigest()[:16]}"
    assert key in json.loads(cache_file.read_text(encoding="utf-8"))["tokens"]

    fail_next = True
    with pytest.raises(ColabAuthError, match="invalid_grant"):
        mgr.get_credentials(force_refresh=True)

    assert (cache_file.stat().st_mode & 0o777) == 0o600
    assert key not in json.loads(cache_file.read_text(encoding="utf-8"))["tokens"]
    assert mgr._access_token is None
