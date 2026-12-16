from __future__ import annotations

import httpx
import pytest
import respx

from langchain_neuraltrust._client import TrustGuardClient, _retry_delay
from langchain_neuraltrust._types import (
    AUTH_FAILED,
    ENTITLEMENTS,
    REQUEST_FAILED,
    UNKNOWN_VERDICT,
    UNREACHABLE,
    TrustGuardAuthError,
    TrustGuardEntitlementError,
    TrustGuardRequestError,
    TrustGuardUnknownVerdictError,
    TrustGuardUnreachableError,
)

URL = "https://trustguard.neuraltrust.ai/v1/evaluate"

_SKIP_FINDINGS: list[dict[str, object]] = [
    {
        "source": {
            "kind": "gate",
            "gate_name": "Skip internal health checks",
            "gate_id": "2b9c7e14-58a1-4f3d-b6e2-91d0c4a7f385",
            "policy_id": "7d1f9a52-3c4e-4b8a-9f21-6a0c5e8d2b17",
        },
        "signal": {"type": "gate_skip"},
        "outcome": {"action": "skip"},
    }
]
_REPORT_THEN_SKIP_FINDINGS: list[dict[str, object]] = [
    {
        "source": {
            "kind": "gate",
            "gate_name": "Report internal consumers",
            "gate_id": "c41e8b2d-7f60-4a95-8d3c-5e2b1a9f0c64",
            "policy_id": "7d1f9a52-3c4e-4b8a-9f21-6a0c5e8d2b17",
        },
        "signal": {"type": "gate_report"},
        "outcome": {"action": "report"},
    },
    *_SKIP_FINDINGS,
]


def _client() -> TrustGuardClient:
    return TrustGuardClient(
        api_key="tgk_test",
        api_base="https://trustguard.neuraltrust.ai/",
        timeout=5.0,
    )


def _body() -> dict[str, object]:
    return {
        "payload": {"messages": [{"role": "user", "content": "hello"}]},
        "direction": "input",
        "protocol": "llm",
        "attributes": {"content_type": "application/json", "model": {"name": ""}},
    }


@respx.mock
def test_evaluate_parses_known_status() -> None:
    respx.post(URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "status": "ALLOW",
                "trace_id": "tr-1",
                "request_id": "rq-1",
                "findings": [],
            },
        )
    )
    verdict = _client().evaluate(_body())
    assert verdict.status == "allow"
    assert verdict.trace_id == "tr-1"
    assert verdict.request_id == "rq-1"
    assert verdict.findings == []


@respx.mock
def test_evaluate_sends_bearer_and_json() -> None:
    route = respx.post(URL).mock(
        return_value=httpx.Response(200, json={"status": "allow"})
    )
    _client().evaluate(_body())
    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer tgk_test"
    assert request.headers["Content-Type"] == "application/json"
    assert request.url.path == "/v1/evaluate"


@pytest.mark.asyncio
@respx.mock
async def test_aevaluate_allow() -> None:
    respx.post(URL).mock(return_value=httpx.Response(200, json={"status": "report"}))
    verdict = await _client().aevaluate(_body())
    assert verdict.status == "report"


@pytest.mark.parametrize("status_code", [401, 403])
@respx.mock
def test_auth_errors_fail_closed(status_code: int) -> None:
    respx.post(URL).mock(return_value=httpx.Response(status_code, text="nope"))
    with pytest.raises(TrustGuardAuthError, match=AUTH_FAILED):
        _client().evaluate(_body())


@respx.mock
def test_entitlements_503() -> None:
    respx.post(URL).mock(return_value=httpx.Response(503, text="down"))
    with pytest.raises(TrustGuardEntitlementError, match=ENTITLEMENTS):
        _client().evaluate(_body())


@pytest.mark.parametrize("status_code", [502, 504])
@respx.mock
def test_bad_gateway_is_unreachable(status_code: int) -> None:
    respx.post(URL).mock(return_value=httpx.Response(status_code, text="gw"))
    with pytest.raises(TrustGuardUnreachableError, match=UNREACHABLE):
        _client().evaluate(_body())


@respx.mock
def test_429_retries_then_unreachable() -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(429, text="slow"))
    with pytest.raises(TrustGuardUnreachableError, match=UNREACHABLE):
        _client().evaluate(_body())
    assert route.call_count == 3


@respx.mock
def test_429_then_allow_succeeds() -> None:
    respx.post(URL).mock(
        side_effect=[
            httpx.Response(429, text="slow"),
            httpx.Response(200, json={"status": "allow"}),
        ]
    )
    verdict = _client().evaluate(_body())
    assert verdict.status == "allow"


@pytest.mark.parametrize("retry_after", ["-5", "nan", "inf", "-inf"])
@respx.mock
def test_invalid_retry_after_falls_back_to_backoff(
    retry_after: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    slept: list[float] = []
    monkeypatch.setattr("langchain_neuraltrust._client.time.sleep", slept.append)
    respx.post(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": retry_after}),
            httpx.Response(200, json={"status": "allow"}),
        ]
    )
    verdict = _client().evaluate(_body())
    assert verdict.status == "allow"
    assert slept == [0.25]


@pytest.mark.parametrize("retry_after", ["-5", "nan", "inf", "-inf"])
@respx.mock
async def test_aevaluate_invalid_retry_after_falls_back_to_backoff(
    retry_after: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    slept: list[float] = []

    async def _record(delay: float) -> None:
        slept.append(delay)

    monkeypatch.setattr("langchain_neuraltrust._client.asyncio.sleep", _record)
    respx.post(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": retry_after}),
            httpx.Response(200, json={"status": "allow"}),
        ]
    )
    verdict = await _client().aevaluate(_body())
    assert verdict.status == "allow"
    assert slept == [0.25]


@pytest.mark.parametrize(
    ("retry_after", "expected"),
    [("0", 0.0), ("0.5", 0.5), ("3", 3.0), ("10", 5.0)],
)
def test_valid_retry_after_is_honored_and_capped(
    retry_after: str, expected: float
) -> None:
    response = httpx.Response(429, headers={"Retry-After": retry_after})
    assert _retry_delay(response, 0) == expected


@respx.mock
def test_timeout_is_unreachable() -> None:
    respx.post(URL).mock(side_effect=httpx.TimeoutException("timeout"))
    with pytest.raises(TrustGuardUnreachableError, match=UNREACHABLE):
        _client().evaluate(_body())


@respx.mock
def test_connect_error_is_unreachable() -> None:
    respx.post(URL).mock(side_effect=httpx.ConnectError("boom"))
    with pytest.raises(TrustGuardUnreachableError, match=UNREACHABLE):
        _client().evaluate(_body())


@respx.mock
def test_non_json_200_is_unknown_verdict() -> None:
    respx.post(URL).mock(return_value=httpx.Response(200, text="not-json"))
    with pytest.raises(TrustGuardUnknownVerdictError, match=UNKNOWN_VERDICT):
        _client().evaluate(_body())


@respx.mock
def test_json_array_200_is_unknown_verdict() -> None:
    respx.post(URL).mock(return_value=httpx.Response(200, json=["allow"]))
    with pytest.raises(TrustGuardUnknownVerdictError, match=UNKNOWN_VERDICT):
        _client().evaluate(_body())


@respx.mock
@pytest.mark.parametrize(
    "findings",
    [_SKIP_FINDINGS, _REPORT_THEN_SKIP_FINDINGS],
    ids=["skip", "skip_with_earlier_report"],
)
def test_skip_status_is_accepted(findings: list[dict[str, object]]) -> None:
    respx.post(URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "status": "skip",
                "transformed_payload": None,
                "findings": findings,
                "trace_id": "tr-skip",
                "request_id": "rq-skip",
            },
        )
    )
    verdict = _client().evaluate(_body())
    assert verdict.status == "skip"
    assert verdict.findings == findings
    assert verdict.trace_id == "tr-skip"


@pytest.mark.parametrize("status", ["maybe", "ask"])
@respx.mock
def test_unknown_status_is_unknown_verdict(status: str) -> None:
    respx.post(URL).mock(return_value=httpx.Response(200, json={"status": status}))
    with pytest.raises(TrustGuardUnknownVerdictError, match=UNKNOWN_VERDICT):
        _client().evaluate(_body())


@respx.mock
def test_missing_status_is_unknown_verdict() -> None:
    respx.post(URL).mock(return_value=httpx.Response(200, json={"ok": True}))
    with pytest.raises(TrustGuardUnknownVerdictError, match=UNKNOWN_VERDICT):
        _client().evaluate(_body())


@respx.mock
def test_remote_protocol_error_is_request_failed() -> None:
    respx.post(URL).mock(side_effect=httpx.RemoteProtocolError("oops"))
    with pytest.raises(TrustGuardRequestError, match=REQUEST_FAILED):
        _client().evaluate(_body())


@respx.mock
def test_decoding_error_is_unknown_verdict() -> None:
    respx.post(URL).mock(side_effect=httpx.DecodingError("bad gzip"))
    with pytest.raises(TrustGuardUnknownVerdictError, match=UNKNOWN_VERDICT):
        _client().evaluate(_body())


@respx.mock
def test_user_agent_includes_package_version() -> None:
    route = respx.post(URL).mock(
        return_value=httpx.Response(200, json={"status": "allow"})
    )
    _client().evaluate(_body())
    from langchain_neuraltrust._version import __version__

    assert (
        route.calls.last.request.headers["User-Agent"]
        == f"langchain-neuraltrust/{__version__}"
    )


def test_tls_error_is_request_failed_not_unreachable() -> None:
    import ssl

    from langchain_neuraltrust._client import _map_request_error

    failure = httpx.ConnectError("certificate verify failed")
    failure.__cause__ = ssl.SSLError("certificate verify failed")
    mapped = _map_request_error(failure)
    assert isinstance(mapped, TrustGuardRequestError)
    assert str(mapped) == REQUEST_FAILED


def test_async_client_is_recreated_for_a_new_event_loop() -> None:
    import asyncio
    import gc

    client = _client()

    async def grab() -> httpx.AsyncClient:
        return client._async_http()

    first = asyncio.run(grab())
    gc.collect()
    second = asyncio.run(grab())
    assert first is not second


def test_connect_error_ssl_text_without_sslerror_is_unreachable() -> None:
    from langchain_neuraltrust._client import _map_request_error

    failure = httpx.ConnectError("certificate verify failed")
    mapped = _map_request_error(failure)
    assert isinstance(mapped, TrustGuardUnreachableError)


@pytest.mark.asyncio
async def test_aevaluate_does_not_retry_runtime_error() -> None:
    client = _client()
    calls = {"n": 0}

    class _Boom(httpx.AsyncClient):
        async def post(self, *args: object, **kwargs: object) -> httpx.Response:
            calls["n"] += 1
            raise RuntimeError("not a loop error, just boom")

    client._injected_async = _Boom()
    with pytest.raises(RuntimeError, match="not a loop error"):
        await client.aevaluate(_body())
    assert calls["n"] == 1
