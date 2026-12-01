"""
Tests for separate ITPM/OTPM deployment rate limits (enforce_model_rate_limits).
"""

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Final, Literal
from unittest.mock import AsyncMock

import httpx
import pytest
import respx
from starlette.websockets import WebSocket

import litellm
from litellm import Router
from litellm.litellm_core_utils.internal_call_metadata import ROUTER_IO_RESERVATION_KEY
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObject
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.routing_common_utils import ROUTER_OUTCOME_LEAD
from litellm.redis.stores.connection import connect
from litellm.redis.stores.router_usage import CounterIncrement, UsageCounter
from litellm.router import router_arguments
from litellm.router_config import build_router_config
from litellm.router_utils.pre_call_checks.io_token_rate_limit_check import (
    async_socket_opening_facts,
    build_io_token_rate_limit_headers,
    claim_router_reservation,
    deployment_has_io_token_limits,
    explicit_max_tokens,
    opens_new_socket,
    response_io_usage,
    stash_router_reservation,
    strip_reservation_keys,
    usage_io_split,
)
from litellm.types.llms.openai import InputTokensDetails, ResponseAPIUsage, ResponsesAPIResponse
from litellm.types.utils import ModelResponse, Usage
from litellm.utils import get_utc_datetime
from tests.unit.redis.stores.router_usage_double import FakeUsageHandle, UsageHost

MANTLE_OPUS = "bedrock_mantle/anthropic.claude-opus-4-7"
MANTLE_OPUS_MAX_OUTPUT = litellm.get_model_info(model=MANTLE_OPUS)["max_output_tokens"]
UNMAPPED_MODEL = "openai/litellm-io-unmapped-model"
UNMAPPED_MODEL_DEFAULT_MAX_OUTPUT = 4096
AZURE_BASE_MODEL = "azure/gpt-5"
AZURE_BASE_MODEL_MAX_OUTPUT = litellm.get_model_info(model=AZURE_BASE_MODEL)["max_output_tokens"]


def _io(deployment_id: str, model: str, kind: Literal["itpm", "otpm"], window: str) -> UsageCounter:
    return UsageCounter("global_router", deployment_id, model, window, kind)


class TestIOTokenRateLimitHelpers:
    def test_deployment_has_io_token_limits(self):
        assert deployment_has_io_token_limits({"litellm_params": {"itpm": 100, "otpm": 50}})
        assert not deployment_has_io_token_limits({"litellm_params": {"model": "x"}})

    @pytest.mark.parametrize(
        "request_kwargs, expected",
        [
            ({"max_tokens": 0}, 0),
            ({"max_completion_tokens": 12}, 12),
            ({"max_output_tokens": 9}, 9),
            ({"max_tokens": 5, "max_completion_tokens": 12}, 5),
            ({"max_tokens": None, "max_output_tokens": 9}, 9),
            ({"max_tokens": [100]}, None),
            ({"messages": []}, None),
            (None, None),
        ],
    )
    def testexplicit_max_tokens_reads_every_output_cap_key(
        self, request_kwargs: dict[str, object] | None, expected: int | None
    ):
        assert explicit_max_tokens(request_kwargs) == expected

    def test_build_io_token_rate_limit_headers(self):
        headers = build_io_token_rate_limit_headers(
            itpm_limit=200,
            otpm_limit=40,
            current_itpm=15,
            current_otpm=4,
        )
        assert headers["x-ratelimit-limit-input-tokens"] == 200
        assert headers["x-ratelimit-remaining-input-tokens"] == 185
        assert headers["x-ratelimit-limit-output-tokens"] == 40
        assert headers["x-ratelimit-remaining-output-tokens"] == 36


def _reply_using(prompt_tokens: int, completion_tokens: int) -> ModelResponse:
    return ModelResponse(
        choices=[{"message": {"role": "assistant", "content": "hi"}, "index": 0, "finish_reason": "stop"}],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


_CACHED_RESPONSES_USAGE: Final = ResponseAPIUsage(
    input_tokens=50, output_tokens=5, total_tokens=55, input_tokens_details=InputTokensDetails(cached_tokens=30)
)


class TestIoUsage:
    @pytest.mark.parametrize(
        ("response", "used"),
        [
            pytest.param(_reply_using(3, 0), (3, 0), id="chat_usage"),
            pytest.param(
                ModelResponse(
                    choices=[{"message": {"role": "assistant", "content": "ok"}, "index": 0, "finish_reason": "stop"}]
                ),
                None,
                id="chat_without_usage",
            ),
            pytest.param({"type": "message", "usage": {"total_tokens": 13}}, None, id="total_tokens_only"),
            pytest.param({"type": "message", "role": "assistant", "content": []}, None, id="messages_without_usage"),
            pytest.param(
                {
                    "type": "message",
                    "usage": {
                        "input_tokens": 3,
                        "output_tokens": 2,
                        "cache_read_input_tokens": 1,
                        "cache_creation_input_tokens": 4,
                    },
                },
                (3 + 4, 2),
                id="anthropic_cache_read_and_write",
            ),
            pytest.param(
                ResponsesAPIResponse(id="resp_cached", created_at=0, output=[], usage=_CACHED_RESPONSES_USAGE),
                (50 - 30, 5),
                id="responses_usage_object",
            ),
            pytest.param({"usage": _CACHED_RESPONSES_USAGE.model_dump()}, (50 - 30, 5), id="responses_usage_dict"),
        ],
    )
    def test_a_response_is_charged_its_uncached_input_and_its_output_or_nothing_without_a_split(
        self, response: object, used: tuple[int, int] | None
    ):
        assert response_io_usage(response) == used

    @pytest.mark.parametrize(
        ("usage", "used"),
        [
            pytest.param(_CACHED_RESPONSES_USAGE, (50 - 30, 5), id="responses_usage"),
            pytest.param(None, None, id="no_usage"),
        ],
    )
    def test_a_websocket_turn_is_charged_its_uncached_input_and_its_output(
        self, usage: object, used: tuple[int, int] | None
    ):
        assert usage_io_split(usage) == used

    def test_a_reservation_a_client_writes_on_any_metadata_channel_is_stripped(self):
        forged: Final = {ROUTER_IO_RESERVATION_KEY: {"id": "forged", "reservation": {}}}
        kwargs: Final[dict[str, object]] = {
            "metadata": {**forged, "user_api_key_hash": "kept"},
            "litellm_metadata": dict(forged),
            "litellm_params": {"metadata": dict(forged), "litellm_metadata": dict(forged)},
        }

        strip_reservation_keys(kwargs)

        assert kwargs == {
            "metadata": {"user_api_key_hash": "kept"},
            "litellm_metadata": {},
            "litellm_params": {"metadata": {}, "litellm_metadata": {}},
        }


ROUTER_IO_MODEL: Final = "anthropic/claude-haiku-5-5"
RouterCall = Callable[[Router, str | Exception], Awaitable[tuple[int, int]]]


def _router_with_io_limits() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "limited",
                "litellm_params": {"model": ROUTER_IO_MODEL, "api_key": "sk-test", "itpm": 50000, "otpm": 50000},
            }
        ],
        optional_pre_call_checks=["enforce_model_rate_limits"],
        num_retries=1,
    )


def _current_minute() -> str:
    return get_utc_datetime().strftime("%H-%M")


def _counter(router: Router, kind: Literal["itpm", "otpm"], minutes: frozenset[str]) -> int:
    deployment: Final = router.model_list[0]
    usage: Final = router._core._usage  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # the store the router counts io tokens in
    return sum(
        int(
            usage.get_local(_io(deployment["model_info"]["id"], deployment["litellm_params"]["model"], kind, minute))
            or 0
        )
        for minute in minutes
    )


async def _io_counters_since(router: Router, first_minute: str) -> tuple[int, int]:
    await asyncio.sleep(0)
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)
    minutes: Final = frozenset({first_minute, _current_minute()})
    return _counter(router, "itpm", minutes), _counter(router, "otpm", minutes)


async def _sdk_chat(router: Router, mock_response: str | Exception) -> tuple[int, int]:
    response: Final = await router.acompletion(
        model="limited",
        messages=[{"role": "user", "content": "hello there"}],
        max_tokens=100,
        mock_response=mock_response,
    )
    return response.usage.prompt_tokens, response.usage.completion_tokens


async def _proxy_chat(router: Router, mock_response: str | Exception) -> tuple[int, int]:
    response: Final = await router.acompletion(
        model="limited",
        messages=[{"role": "user", "content": "hello there"}],
        max_tokens=100,
        metadata={"user_api_key_hash": "hashed-key"},
        mock_response=mock_response,
    )
    return response.usage.prompt_tokens, response.usage.completion_tokens


async def _proxy_responses(router: Router, mock_response: str | Exception) -> tuple[int, int]:
    response: Final = await router.aresponses(
        model="limited",
        input="hello there",
        max_output_tokens=100,
        litellm_metadata={"user_api_key_hash": "hashed-key"},
        mock_response=mock_response,
    )
    return response.usage.input_tokens, response.usage.output_tokens


async def _proxy_messages(router: Router, mock_response: str | Exception) -> tuple[int, int]:
    response: Final = await router.aanthropic_messages(
        model="limited",
        messages=[{"role": "user", "content": "hello there"}],
        max_tokens=100,
        litellm_metadata={"user_api_key_hash": "hashed-key"},
        mock_response=mock_response,
    )
    return response["usage"]["input_tokens"], response["usage"]["output_tokens"]


ProxyCallSharingLogging = Callable[[Router, str | Exception, LiteLLMLoggingObject], Awaitable[object]]
PROXY_MESSAGES: Final = [{"role": "user", "content": "hello there"}]


def _logging_obj_shared_across_attempts(original_function: str) -> LiteLLMLoggingObject:
    logging_obj, _ = litellm.utils.function_setup(
        original_function,
        litellm.utils.Rules(),
        datetime.now(),
        model="limited",
        messages=PROXY_MESSAGES,
        litellm_call_id="proxy-call",
    )
    return logging_obj


async def _proxy_chat_sharing_logging(
    router: Router, mock_error: str | Exception, logging_obj: LiteLLMLoggingObject
) -> object:
    return await router.acompletion(
        model="limited",
        messages=PROXY_MESSAGES,
        max_tokens=100,
        metadata={"user_api_key_hash": "hashed-key"},
        mock_response=mock_error,
        litellm_call_id="proxy-call",
        litellm_logging_obj=logging_obj,
    )


async def _proxy_responses_sharing_logging(
    router: Router, mock_error: str | Exception, logging_obj: LiteLLMLoggingObject
) -> object:
    return await router.aresponses(
        model="limited",
        input="hello there",
        max_output_tokens=100,
        litellm_metadata={"user_api_key_hash": "hashed-key"},
        mock_response=mock_error,
        litellm_call_id="proxy-call",
        litellm_logging_obj=logging_obj,
    )


async def _proxy_messages_sharing_logging(
    router: Router, mock_error: str | Exception, logging_obj: LiteLLMLoggingObject
) -> object:
    return await router.aanthropic_messages(
        model="limited",
        messages=PROXY_MESSAGES,
        max_tokens=100,
        litellm_metadata={"user_api_key_hash": "hashed-key"},
        mock_response=mock_error,
        litellm_call_id="proxy-call",
        litellm_logging_obj=logging_obj,
    )


class TestRouterIOTokenIntegration:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "call",
        [_sdk_chat, _proxy_chat, _proxy_responses, _proxy_messages],
        ids=["sdk_chat", "proxy_chat_metadata", "proxy_responses_litellm_metadata", "proxy_messages_litellm_metadata"],
    )
    async def test_success_reconciles_io_counters_to_real_usage(self, call: RouterCall):
        router: Final = _router_with_io_limits()
        first_minute: Final = _current_minute()

        usage: Final = await call(router, "hi")

        assert await _io_counters_since(router, first_minute) == usage

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("call", "mock_error"),
        [
            (
                _proxy_responses,
                litellm.InternalServerError(message="mock 500", llm_provider="anthropic", model=ROUTER_IO_MODEL),
            ),
            (_proxy_messages, "litellm.InternalServerError"),
        ],
        ids=["proxy_responses_litellm_metadata", "proxy_messages_litellm_metadata"],
    )
    async def test_retried_failure_refunds_each_io_reservation_once(
        self, call: RouterCall, mock_error: str | Exception
    ):
        router: Final = _router_with_io_limits()
        first_minute: Final = _current_minute()

        with pytest.raises(litellm.InternalServerError):
            await call(router, mock_error)

        assert await _io_counters_since(router, first_minute) == (0, 0)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("call", "original_function", "mock_error"),
        [
            (_proxy_chat_sharing_logging, "acompletion", "litellm.InternalServerError"),
            (
                _proxy_responses_sharing_logging,
                "aresponses",
                litellm.InternalServerError(message="mock 500", llm_provider="anthropic", model=ROUTER_IO_MODEL),
            ),
            (_proxy_messages_sharing_logging, "anthropic_messages", "litellm.InternalServerError"),
        ],
        ids=["proxy_chat", "proxy_responses", "proxy_messages"],
    )
    async def test_retried_failure_sharing_one_logging_object_refunds_every_attempt(
        self, call: ProxyCallSharingLogging, original_function: str, mock_error: str | Exception
    ):
        router: Final = _router_with_io_limits()
        first_minute: Final = _current_minute()

        with pytest.raises(litellm.InternalServerError):
            await call(router, mock_error, _logging_obj_shared_across_attempts(original_function))

        assert await _io_counters_since(router, first_minute) == (0, 0)

    @pytest.mark.asyncio
    async def test_model_group_info_aggregates_io_limits(self):
        router = Router(
            model_list=[
                {
                    "model_name": "opus",
                    "litellm_params": {
                        "model": "bedrock_mantle/anthropic.claude-opus-4-7",
                        "itpm": 100,
                        "otpm": 20,
                    },
                }
            ],
            optional_pre_call_checks=["enforce_model_rate_limits"],
        )
        info = router.get_model_group_info("opus")
        assert info is not None
        assert info.itpm == 100
        assert info.otpm == 20


_RESERVATION: Final = {"input": {"counter": {"deployment_id": "d"}, "tokens": 0}, "output": None}


@pytest.mark.parametrize("channel", ["metadata", "litellm_metadata"])
def test_a_stashed_reservation_is_claimed_once_however_many_copies_of_its_metadata_are_logged(channel: str) -> None:
    request: Final[dict[str, object]] = {channel: {}}
    stash_router_reservation(request, channel, _RESERVATION)
    logged_copy: Final = {"litellm_params": {"metadata": dict(request[channel])}}  # pyright: ignore[reportArgumentType]  # the stash is a dict

    claims: Final = tuple(claim_router_reservation(kwargs) for kwargs in (request, request, logged_copy))

    assert claims == (_RESERVATION, None, None)


def test_a_claimed_reservation_stays_claimed_however_many_others_are_claimed_after_it() -> None:
    def stashed() -> dict[str, object]:
        request: Final[dict[str, object]] = {"metadata": {}}
        stash_router_reservation(request, "metadata", _RESERVATION)
        return request

    first: Final = stashed()
    logged_copy: Final = {"litellm_params": {"metadata": dict(first["metadata"])}}  # pyright: ignore[reportArgumentType]  # the stash is a dict
    claimed_first: Final = claim_router_reservation(first)
    others: Final = sum(claim_router_reservation(stashed()) is not None for _ in range(10_001))

    assert (claimed_first, others, claim_router_reservation(logged_copy)) == (_RESERVATION, 10_001, None)


_TURN_MODEL: Final = "openai/gpt-5-mini"
_EMPTY_TURN: Final[Mapping[str, object]] = MappingProxyType({})
_EMPTY_TURN_TOKENS: Final = MappingProxyType({"itpm": 1, "otpm": 0})


def _turn_deployment(kind: str) -> dict[str, object]:
    return {
        "model_name": "ws-turn",
        "litellm_params": {"model": _TURN_MODEL, kind: 100},
        "model_info": {"id": f"ws-turn-{kind}"},
    }


def _turn_windows(kind: Literal["itpm", "otpm"], used: float, deployment_id: str = "") -> dict[UsageCounter, float]:
    """``used`` tokens in every minute a turn admitted now may read."""
    owner: Final = deployment_id or f"ws-turn-{kind}"
    return {_io(owner, _TURN_MODEL, kind, minute): used for minute in _this_minute_and_next()}


async def _admit_turn(
    handle: FakeUsageHandle, deployment: Mapping[str, object], turn_params: Mapping[str, object] = _EMPTY_TURN
) -> Mapping[str, object]:
    """What a Responses websocket's later turn on ``deployment`` carries, admitted by a router counting in ``handle``."""
    router: Final = _io_router(deployment, handle)
    try:
        return await router._core.admit_io_turn(deployment, turn_params)  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # the admission a websocket's later turns go through
    finally:
        router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
@pytest.mark.parametrize("used", [100, 101, 250])
async def test_turn_admission_refuses_once_the_minutes_tokens_reach_the_limit(
    kind: Literal["itpm", "otpm"], used: int
) -> None:
    with pytest.raises(
        litellm.RateLimitError, match=f"{kind.upper()} limit=100, current usage={used + _EMPTY_TURN_TOKENS[kind]}"
    ):
        await _admit_turn(FakeUsageHandle(local=_turn_windows(kind, used)), _turn_deployment(kind))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
@pytest.mark.parametrize("used", [0, 1, 99])
async def test_an_admitted_turn_reserves_nothing_and_counts_its_actual_tokens(
    kind: Literal["itpm", "otpm"], used: int
) -> None:
    handle: Final = FakeUsageHandle(local=_turn_windows(kind, used))
    deployment: Final = _turn_deployment(kind)
    before: Final = _windows_count(handle, f"ws-turn-{kind}", _TURN_MODEL)
    router: Final = _io_router(deployment, handle)
    try:
        turn: Final = await router._core.admit_io_turn(deployment, _EMPTY_TURN)  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # see _admit_turn
        held: Final = _windows_count(handle, f"ws-turn-{kind}", _TURN_MODEL)
        reservation: Final = claim_router_reservation({"litellm_params": {"metadata": dict(turn)}})
        await router._core.settle_io(reservation, usage_io_split(_reply_using(5, 2).usage))  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # as TurnUsageRecorder settles a turn
    finally:
        router.discard()

    counted: Final = {"itpm": (before[0] + 5, before[1]), "otpm": (before[0], before[1] + 2)}[kind]
    assert (held, _windows_count(handle, f"ws-turn-{kind}", _TURN_MODEL)) == (before, counted)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment",
    [
        {
            "model_name": "ws-turn",
            "litellm_params": {"model": _TURN_MODEL, "tpm": 1},
            "model_info": {"id": "ws-turn-unlimited"},
        },
        {"model_name": "ws-turn", "litellm_params": {"model": _TURN_MODEL, "otpm": 1}},
    ],
)
async def test_a_turn_without_io_token_counters_is_admitted_with_nothing_to_settle(
    deployment: dict[str, object],
) -> None:
    assert await _admit_turn(FakeUsageHandle(), deployment) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
async def test_a_turn_is_refused_on_this_instance_s_count_when_reading_the_shared_counter_fails(
    kind: Literal["itpm", "otpm"],
) -> None:
    handle: Final = FakeUsageHandle(local=_turn_windows(kind, 100), redis={}, redis_down=True)

    with pytest.raises(
        litellm.RateLimitError, match=f"{kind.upper()} limit=100, current usage={100 + _EMPTY_TURN_TOKENS[kind]}"
    ):
        await _admit_turn(handle, _turn_deployment(kind))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
async def test_a_turn_is_admitted_once_the_shared_counter_drops_below_the_limit_this_instance_last_read(
    kind: Literal["itpm", "otpm"],
) -> None:
    handle: Final = FakeUsageHandle(local=_turn_windows(kind, 100), redis=_turn_windows(kind, 99))

    assert ROUTER_IO_RESERVATION_KEY in await _admit_turn(handle, _turn_deployment(kind))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
async def test_a_later_turn_is_refused_when_another_instance_filled_the_shared_minute(
    kind: Literal["itpm", "otpm"],
) -> None:
    with pytest.raises(
        litellm.RateLimitError, match=f"{kind.upper()} limit=100, current usage={100 + _EMPTY_TURN_TOKENS[kind]}"
    ):
        await _admit_turn(FakeUsageHandle(redis=_turn_windows(kind, 100)), _turn_deployment(kind))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["itpm", "otpm"])
async def test_a_later_turn_is_admitted_on_this_instance_s_count_when_the_shared_counter_is_unreachable(
    kind: Literal["itpm", "otpm"],
) -> None:
    handle: Final = FakeUsageHandle(local=_turn_windows(kind, 99), redis={}, breaker_open=True)

    assert ROUTER_IO_RESERVATION_KEY in await _admit_turn(handle, _turn_deployment(kind))


_ITPM_350_DEPLOYMENT: Final = {
    "model_name": "ws-io",
    "litellm_params": {"model": _TURN_MODEL, "itpm": 350},
    "model_info": {"id": "ws-itpm-350"},
}
_INPUT_PAST_40_TOKENS: Final = "Write one plain sentence about how the ocean tides follow the moon. " * 4


@pytest.mark.asyncio
@pytest.mark.parametrize(("used", "admitted"), [(99, True), (100, False)])
async def test_a_warmup_turn_is_not_refused_for_its_own_input(used: int, admitted: bool) -> None:
    handle: Final = FakeUsageHandle(local=_turn_windows("itpm", used))
    warmup: Final = {"input": _INPUT_PAST_40_TOKENS * 4, "generate": False}

    if admitted:
        assert ROUTER_IO_RESERVATION_KEY in await _admit_turn(handle, _turn_deployment("itpm"), warmup)
        return
    with pytest.raises(litellm.RateLimitError):
        await _admit_turn(handle, _turn_deployment("itpm"), warmup)


_SOCKET: Final = WebSocket({"type": "websocket"}, AsyncMock(), AsyncMock())
_SOCKET_TURN: Final = MappingProxyType({"websocket": _SOCKET, "first_message": "{}", "input": _INPUT_PAST_40_TOKENS})


@pytest.mark.parametrize(
    ("request_kwargs", "opens"),
    [
        pytest.param(_SOCKET_TURN, True, id="first_turn"),
        pytest.param({"input": _INPUT_PAST_40_TOKENS}, False, id="http"),
        pytest.param({"first_message": "x", "input": _INPUT_PAST_40_TOKENS}, False, id="no_socket"),
        pytest.param({**_SOCKET_TURN, "websocket": "x"}, False, id="not_a_socket"),
        pytest.param({**_SOCKET_TURN, "first_message": None}, False, id="no_first_message"),
        pytest.param({**_SOCKET_TURN, "previous_response_id": "resp_1"}, False, id="continued"),
    ],
)
def test_only_a_new_socket_s_first_turn_is_sized_for_routing(request_kwargs: Mapping[str, object], opens: bool) -> None:
    assert opens_new_socket(request_kwargs) is opens


def _socket_deployment(deployment_id: str) -> dict[str, object]:
    return {
        "model_name": "g",
        "litellm_params": {"model": _TURN_MODEL, "itpm": 100},
        "model_info": {"id": deployment_id},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("used_a", "used_b", "request_kwargs", "picked"),
    [
        (90, 0, _SOCKET_TURN, {"b"}),
        (100, 90, _SOCKET_TURN, {"a"}),
        (90, 90, _SOCKET_TURN, {"a", "b"}),
        (90, 0, {"input": _INPUT_PAST_40_TOKENS}, {"a", "b"}),
        (90, 0, {**_SOCKET_TURN, "generate": False}, {"a", "b"}),
    ],
)
async def test_a_new_socket_is_routed_to_a_deployment_with_room_for_its_first_turn(
    used_a: int, used_b: int, request_kwargs: Mapping[str, object], picked: set[str]
) -> None:
    handle: Final = FakeUsageHandle(local={**_turn_windows("itpm", used_a, "a"), **_turn_windows("itpm", used_b, "b")})
    router: Final = Router.from_config(
        build_router_config(
            router_arguments(
                model_list=[_socket_deployment("a"), _socket_deployment("b")],
                optional_pre_call_checks=["enforce_model_rate_limits"],
            )
        ),
        UsageHost(handle),
    )
    try:
        picks: Final = [
            await router.async_get_available_deployment(model="g", messages=None, request_kwargs=dict(request_kwargs))
            for _ in range(40)
        ]
    finally:
        router.discard()

    assert {deployment["model_info"]["id"] for deployment in picks} == picked


def _typed_user_message(text: str) -> dict[str, object]:
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


_TURN_WITH_A_LARGE_INPUT_AND_OUTPUT_CAP: Final[Mapping[str, object]] = MappingProxyType(
    {"input": _INPUT_PAST_40_TOKENS * 10, "max_output_tokens": 1000}
)


@pytest.mark.asyncio
async def test_an_otpm_limited_turn_below_the_limit_is_admitted_whatever_its_input_and_output_cap() -> None:
    handle: Final = FakeUsageHandle(local=_turn_windows("otpm", 99))
    before: Final = _windows_count(handle, "ws-turn-otpm", _TURN_MODEL)

    turn: Final = await _admit_turn(handle, _turn_deployment("otpm"), _TURN_WITH_A_LARGE_INPUT_AND_OUTPUT_CAP)

    assert (ROUTER_IO_RESERVATION_KEY in turn, _windows_count(handle, "ws-turn-otpm", _TURN_MODEL)) == (True, before)


@pytest.mark.asyncio
async def test_an_otpm_limited_turn_at_the_limit_is_refused_reporting_only_the_minutes_count() -> None:
    handle: Final = FakeUsageHandle(local=_turn_windows("otpm", 100))

    with pytest.raises(litellm.RateLimitError) as refusal:
        await _admit_turn(handle, _turn_deployment("otpm"), _TURN_WITH_A_LARGE_INPUT_AND_OUTPUT_CAP)

    assert str(refusal.value).partition(ROUTER_OUTCOME_LEAD)[0].rstrip().endswith("OTPM limit=100, current usage=100")


_HELD_DEPLOYMENT: Final = {
    "litellm_params": {"model": ROUTER_IO_MODEL, "itpm": 50000, "otpm": 50000},
    "model_info": {"id": "held-id"},
    "model_name": "limited",
}


class _HeldIncrement(FakeUsageHandle):
    """A connected usage store holding the first increment matching ``holds`` until ``release`` is set."""

    def __init__(self, holds: Callable[[UsageCounter, float], bool]) -> None:
        super().__init__(redis={})
        self._holds: Final = holds
        self.holding: Final = asyncio.Event()
        self.release: Final = asyncio.Event()

    async def increment(self, counter: UsageCounter, value: float, ttl_seconds: int) -> float:
        if not self.holding.is_set() and self._holds(counter, value):
            self.holding.set()
            await self.release.wait()
        return self.increment_sync(counter, value, ttl_seconds)


def _anthropic_reply() -> dict[str, object]:
    return {
        "id": "msg_held",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": "done"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 3, "output_tokens": 1},
    }


@pytest.mark.parametrize(
    "attempts",
    [("hang",), ("503", "hang")],
    ids=["cancelled_while_waiting_on_the_provider", "cancelled_on_its_retry"],
)
@pytest.mark.asyncio
async def test_a_cancelled_request_sharing_one_logging_object_hands_back_every_reservation(
    attempts: tuple[str, ...], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    waiting_on_provider: Final = asyncio.Event()
    script: Final = iter((*attempts, "ok"))

    async def upstream(_: httpx.Request) -> httpx.Response:
        match next(script):
            case "503":
                return httpx.Response(
                    503, json={"type": "error", "error": {"type": "overloaded_error", "message": "x"}}
                )
            case "hang":
                waiting_on_provider.set()
                await asyncio.Event().wait()
        return httpx.Response(200, json=_anthropic_reply())

    respx_mock.post("https://api.anthropic.com/v1/messages").mock(side_effect=upstream)
    router: Final = _router_with_io_limits()
    first_minute: Final = _current_minute()
    call: Final[asyncio.Task[object]] = asyncio.create_task(
        router.acompletion(
            model="limited",
            messages=PROXY_MESSAGES,
            max_tokens=100,
            metadata={"user_api_key_hash": "hashed-key"},
            litellm_call_id="proxy-call",
            litellm_logging_obj=_logging_obj_shared_across_attempts("acompletion"),
        )
    )
    await waiting_on_provider.wait()
    call.cancel()

    with pytest.raises(asyncio.CancelledError):
        await call

    assert await _io_counters_since(router, first_minute) == (0, 0)
    assert await _proxy_chat(router, "hi") == await _io_counters_since(router, first_minute)


@pytest.mark.asyncio
async def test_a_request_cancelled_after_its_provider_answered_keeps_the_tokens_it_spent_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.integrations.custom_logger import CustomLogger

    answered: Final = asyncio.Event()

    class SlowSuccessHook(CustomLogger):
        async def async_post_call_success_deployment_hook(self, request_data, response, call_type):
            answered.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(litellm, "callbacks", [*litellm.callbacks, SlowSuccessHook()])
    router: Final = _router_with_io_limits()
    first_minute: Final = _current_minute()
    call: Final[asyncio.Task[tuple[int, int]]] = asyncio.create_task(_proxy_chat(router, "hi"))
    await answered.wait()
    call.cancel()

    with pytest.raises(asyncio.CancelledError):
        await call

    _, otpm = await _io_counters_since(router, first_minute)
    assert otpm == 100


class _FirstChunkNeverArrives(httpx.AsyncByteStream):
    def __init__(self, reading: asyncio.Event) -> None:
        self._reading: Final = reading

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self._reading.set()
        await asyncio.Event().wait()
        yield b""


@pytest.mark.asyncio
async def test_a_stream_cancelled_before_its_first_chunk_hands_back_its_reservation(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    reading_first_chunk: Final = asyncio.Event()
    respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=_FirstChunkNeverArrives(reading_first_chunk)
        )
    )
    router: Final = _router_with_io_limits()
    first_minute: Final = _current_minute()
    call: Final[asyncio.Task[object]] = asyncio.create_task(
        router.acompletion(
            model="limited",
            messages=PROXY_MESSAGES,
            max_tokens=100,
            stream=True,
            metadata={"user_api_key_hash": "hashed-key"},
        )
    )
    await reading_first_chunk.wait()
    call.cancel()

    with pytest.raises(asyncio.CancelledError):
        await call

    assert await _io_counters_since(router, first_minute) == (0, 0)


@pytest.mark.asyncio
async def test_a_turn_counts_under_mains_redis_keys() -> None:
    store: Final = connect(None).router_usage()
    deployment: Final = {
        "model_name": "claude",
        "litellm_params": {"model": "bedrock/claude", "itpm": 100, "otpm": 100},
        "model_info": {"id": "dep-1"},
    }
    minutes: Final = _this_minute_and_next()
    router: Final = Router.from_config(
        build_router_config(
            router_arguments(model_list=[deployment], optional_pre_call_checks=["enforce_model_rate_limits"])
        ),
        UsageHost(store),  # pyright: ignore[reportArgumentType]  # the native memory store in place of the double
    )
    try:
        turn: Final = await router._core.admit_io_turn(deployment, _EMPTY_TURN)  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # see _admit_turn
        await router._core.settle_io(claim_router_reservation({"metadata": dict(turn)}), (5, 2))  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # see above
    finally:
        router.discard()

    assert store.snapshot() in [
        {f"global_router:dep-1:bedrock/claude:itpm:{minute}": 5, f"global_router:dep-1:bedrock/claude:otpm:{minute}": 2}
        for minute in minutes
    ]


def _this_minute_and_next() -> tuple[str, str]:
    now: Final = datetime.now(timezone.utc)
    return now.strftime("%H-%M"), (now + timedelta(minutes=1)).strftime("%H-%M")


def _io_router(deployment: Mapping[str, object], handle: FakeUsageHandle, num_retries: int = 0) -> Router:
    """A router serving ``deployment`` under ``enforce_model_rate_limits``, counting in ``handle``."""
    return Router.from_config(
        build_router_config(
            router_arguments(
                model_list=[dict(deployment)],
                optional_pre_call_checks=["enforce_model_rate_limits"],
                num_retries=num_retries,
            )
        ),
        UsageHost(handle),
    )


def _windows_count(handle: FakeUsageHandle, deployment_id: str, model: str) -> tuple[int, int]:
    """The input and output tokens counted this minute and the next, which router-core's clock reads."""
    minutes: Final = _this_minute_and_next()
    return (
        int(sum(handle.local.get(_io(deployment_id, model, "itpm", minute), 0) for minute in minutes)),
        int(sum(handle.local.get(_io(deployment_id, model, "otpm", minute), 0) for minute in minutes)),
    )


_ITPM_350_ROUTED: Final = {
    "model_name": "ws-io",
    "litellm_params": {"model": "openai/gpt-5-mini", "api_key": "sk-fake", "itpm": 350},
    "model_info": {"id": "ws-itpm-350"},
}


async def _http_itpm_350_refusal(request_input: object) -> str:
    """What an HTTP Responses request is refused with once the minute holds 310 input tokens, less the
    router's note on the fallbacks it tried. The refusal takes nothing from the window."""
    handle: Final = FakeUsageHandle()
    for minute in _this_minute_and_next():
        handle.local[_io("ws-itpm-350", "openai/gpt-5-mini", "itpm", minute)] = 310
    router: Final = _io_router(_ITPM_350_ROUTED, handle)
    try:
        with pytest.raises(litellm.RateLimitError) as refusal:
            await router.aresponses(model="ws-io", input=request_input)
    finally:
        router.discard()
    assert _windows_count(handle, "ws-itpm-350", "openai/gpt-5-mini") == (620, 0)
    return str(refusal.value).partition(ROUTER_OUTCOME_LEAD)[0]


@pytest.mark.asyncio
async def test_a_socket_opening_is_sized_on_its_first_turn_s_input_with_no_output_to_reserve() -> None:
    facts: Final = await async_socket_opening_facts(
        _ITPM_350_DEPLOYMENT, {"input": _INPUT_PAST_40_TOKENS, "max_output_tokens": 1000}
    )

    assert (facts["opens_socket"], facts["requested_output"], facts["input_tokens"] > 40) == (True, None, True)


@pytest.mark.asyncio
async def test_an_http_request_whose_string_list_input_would_pass_the_itpm_limit_is_refused_like_its_string() -> None:
    string_refusal: Final = await _http_itpm_350_refusal(_INPUT_PAST_40_TOKENS)

    string_list_refusal: Final = await _http_itpm_350_refusal([_INPUT_PAST_40_TOKENS])

    assert string_list_refusal == string_refusal


@pytest.mark.asyncio
async def test_a_conversation_item_list_larger_than_itpm_is_not_refused_on_http_or_a_socket_turn() -> None:
    conversation: Final = [_typed_user_message(_INPUT_PAST_40_TOKENS * 100)]
    router: Final = _io_router(_ITPM_350_ROUTED, FakeUsageHandle())
    try:
        served: Final = await router.aresponses(model="ws-io", input=conversation, mock_response="hi")
        turn: Final = await router._core.admit_io_turn(_ITPM_350_ROUTED, {"input": conversation})  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]  # see _admit_turn
    finally:
        router.discard()

    assert (served is not None, ROUTER_IO_RESERVATION_KEY in turn) == (True, True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra_field",
    [
        pytest.param({"prompt": "x"}, id="prompt"),
        pytest.param({"messages": [{"role": "user", "content": "x"}]}, id="messages"),
    ],
)
async def test_an_extra_frame_field_does_not_shrink_a_socket_turn_s_input_estimate(
    extra_field: Mapping[str, object],
) -> None:
    http_refusal: Final = await _http_itpm_350_refusal(_INPUT_PAST_40_TOKENS)
    handle: Final = FakeUsageHandle(local=_turn_windows("itpm", 310, "ws-itpm-350"))

    with pytest.raises(litellm.RateLimitError) as turn_refusal:
        await _admit_turn(handle, _ITPM_350_ROUTED, {"input": _INPUT_PAST_40_TOKENS, **extra_field})

    assert str(turn_refusal.value).partition(ROUTER_OUTCOME_LEAD)[0] == http_refusal


_GPT_4O_MINI: Final = "openai/gpt-4o-mini"
_GPT_4O_MINI_MAX_OUTPUT: Final = litellm.get_model_info(model=_GPT_4O_MINI)["max_output_tokens"]
_CHAT_REPLY: Final = {
    "id": "chatcmpl-held",
    "object": "chat.completion",
    "created": 1767268830,
    "model": "gpt-4o-mini",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
}
_RESPONSES_REPLY: Final = {
    "id": "resp_held",
    "object": "response",
    "created_at": 1767268830,
    "status": "completed",
    "model": "gpt-4o-mini",
    "output": [
        {
            "type": "message",
            "id": "msg_held",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "hi", "annotations": []}],
        }
    ],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "usage": {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
}


class _HeldProvider:
    """A provider that holds every request until ``release`` is set, then answers ``reply``."""

    def __init__(self, reply: Mapping[str, object]) -> None:
        self._reply: Final = reply
        self.holding: Final = asyncio.Event()
        self.release: Final = asyncio.Event()

    async def __call__(self, _: httpx.Request) -> httpx.Response:
        self.holding.set()
        await self.release.wait()
        return httpx.Response(200, json=dict(self._reply))


async def _reserved_while_the_provider_holds(
    respx_mock: respx.MockRouter,
    deployment: Mapping[str, object],
    call: Callable[[Router], Awaitable[object]],
    reply: Mapping[str, object],
) -> tuple[int, int]:
    """The input and output tokens a request holds from its deployment's windows while its provider works."""
    provider: Final = _HeldProvider(reply)
    respx_mock.route().mock(side_effect=provider)
    handle: Final = FakeUsageHandle()
    router: Final = _io_router(deployment, handle)
    params: Final = deployment["litellm_params"]
    assert isinstance(params, dict)
    try:
        served: Final[asyncio.Task[object]] = asyncio.create_task(call(router))
        await asyncio.wait_for(provider.holding.wait(), timeout=10)
        held: Final = _windows_count(handle, "held", str(params["model"]))
        provider.release.set()
        await served
    finally:
        router.discard()
    return held


def _held_deployment(model: str, **params: object) -> dict[str, object]:
    return {
        "model_name": "held",
        "litellm_params": {"model": model, "api_key": "sk-fake", "itpm": 10_000_000, "otpm": 10_000_000, **params},
        "model_info": {"id": "held"},
    }


def _chat(**request: object) -> Callable[[Router], Awaitable[object]]:
    async def call(router: Router) -> object:
        return await router.acompletion(model="held", messages=[{"role": "user", "content": "hello"}], **request)  # pyright: ignore[reportUnknownMemberType]  # Router.acompletion kwargs are untyped

    return call


def _responses(**request: object) -> Callable[[Router], Awaitable[object]]:
    async def call(router: Router) -> object:
        return await router.aresponses(model="held", input="hello there, how are you today?", **request)  # pyright: ignore[reportUnknownMemberType]  # Router.aresponses kwargs are untyped

    return call


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment", "call", "reply", "reserved_output"),
    [
        pytest.param(_held_deployment(_GPT_4O_MINI), _chat(), _CHAT_REPLY, _GPT_4O_MINI_MAX_OUTPUT, id="catalog_max"),
        pytest.param(
            _held_deployment(UNMAPPED_MODEL), _chat(), _CHAT_REPLY, UNMAPPED_MODEL_DEFAULT_MAX_OUTPUT, id="unmapped"
        ),
        pytest.param(_held_deployment(_GPT_4O_MINI), _chat(max_tokens=300), _CHAT_REPLY, 300, id="max_tokens"),
        pytest.param(
            _held_deployment(_GPT_4O_MINI),
            _chat(max_completion_tokens=120),
            _CHAT_REPLY,
            120,
            id="max_completion_tokens",
        ),
        pytest.param(
            _held_deployment(_GPT_4O_MINI), _responses(max_output_tokens=70), _RESPONSES_REPLY, 70, id="responses_cap"
        ),
        pytest.param(_held_deployment(_GPT_4O_MINI, max_tokens=55), _chat(), _CHAT_REPLY, 55, id="chat_deployment_cap"),
        pytest.param(
            _held_deployment(_GPT_4O_MINI, max_output_tokens=55),
            _responses(),
            _RESPONSES_REPLY,
            55,
            id="responses_deployment_cap",
        ),
        pytest.param(
            _held_deployment(_GPT_4O_MINI, max_tokens=55),
            _responses(),
            _RESPONSES_REPLY,
            _GPT_4O_MINI_MAX_OUTPUT,
            id="a_chat_cap_on_a_responses_request",
        ),
    ],
)
async def test_a_request_reserves_its_own_output_cap_else_its_deployments_else_its_models(
    deployment: Mapping[str, object],
    call: Callable[[Router], Awaitable[object]],
    reply: Mapping[str, object],
    reserved_output: int,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    reserved_input, output = await _reserved_while_the_provider_holds(respx_mock, deployment, call, reply)

    assert (reserved_input > 1, output) == (True, reserved_output)


@pytest.mark.asyncio
async def test_a_deployments_base_model_does_not_size_its_output_reservation(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    azure: Final = {"api_base": "https://litellm-io.openai.azure.com", "api_version": "2024-10-21"}

    async def reserved(model_info: Mapping[str, str]) -> tuple[int, int]:
        deployment: Final = {
            **_held_deployment("azure/litellm-io-custom-deployment", **azure),
            "model_info": {"id": "held", **model_info},
        }
        return await _reserved_while_the_provider_holds(respx_mock, deployment, _chat(), _CHAT_REPLY)

    with_base_model: Final = await reserved({"base_model": AZURE_BASE_MODEL})
    without_base_model: Final = await reserved({})

    assert with_base_model[1] == without_base_model[1] != AZURE_BASE_MODEL_MAX_OUTPUT


@pytest.mark.asyncio
async def test_a_custom_azure_deployment_name_estimates_its_input_on_its_base_models_tokenizer() -> None:
    async def refused_input(params: Mapping[str, object]) -> str:
        router: Final = _io_router(
            {
                "model_name": "named",
                "litellm_params": {"api_key": "sk-fake", "itpm": 1, **params},
                "model_info": {"id": "estimated"},
            },
            FakeUsageHandle(),
        )
        try:
            with pytest.raises(litellm.RateLimitError) as refusal:
                await router.acompletion(
                    model="named",
                    messages=[{"role": "user", "content": "日本語のテキストとहिन्दी पाठ और русский текст. " * 20}],
                    max_tokens=5,
                )
        finally:
            router.discard()
        return str(refusal.value).partition("current usage=")[2].partition(ROUTER_OUTCOME_LEAD)[0]

    named: Final = await refused_input({"model": "azure/my-gpt-6", "base_model": "azure/gpt-6.1-sol"})
    served: Final = await refused_input({"model": "azure/gpt-6.1-sol"})

    assert named == served
    assert int(served) > 1


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [True, False], ids=["async", "sync"])
@pytest.mark.parametrize("max_tokens", [2**63 - 1, 2**63])
async def test_an_output_cap_too_large_for_the_store_to_count_is_refused_taking_nothing(
    asynchronous: bool, max_tokens: int
) -> None:
    handle: Final = FakeUsageHandle()
    router: Final = _io_router(
        {
            "model_name": "capped",
            "litellm_params": {"model": MANTLE_OPUS, "api_key": "sk-fake", "otpm": 50},
            "model_info": {"id": "oversized-cap-id"},
        },
        handle,
    )
    request: Final = {"model": "capped", "messages": [{"role": "user", "content": "hi"}], "max_tokens": max_tokens}
    try:
        with pytest.raises(litellm.RateLimitError, match="OTPM limit=50"):
            if asynchronous:
                await router.acompletion(**request)  # pyright: ignore[reportUnknownMemberType, reportArgumentType]  # Router.acompletion kwargs are untyped
            else:
                router.completion(**request)  # pyright: ignore[reportUnknownMemberType, reportArgumentType]  # see above
    finally:
        router.discard()

    assert _windows_count(handle, "oversized-cap-id", MANTLE_OPUS) == (0, 0)


@pytest.mark.asyncio
async def test_concurrent_requests_share_the_output_window_without_overshooting_it(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    provider: Final = _HeldProvider(_CHAT_REPLY)
    respx_mock.route().mock(side_effect=provider)
    handle: Final = FakeUsageHandle()
    router: Final = _io_router(
        {
            "model_name": "held",
            "litellm_params": {"model": _GPT_4O_MINI, "api_key": "sk-fake", "otpm": 10},
            "model_info": {"id": "held"},
        },
        handle,
    )
    try:
        calls: Final = [asyncio.create_task(_chat(max_tokens=4)(router)) for _ in range(8)]
        await _until(lambda: sum(call.done() for call in calls) == 6)
        held: Final = _windows_count(handle, "held", _GPT_4O_MINI)
        provider.release.set()
        outcomes: Final = await asyncio.gather(*calls, return_exceptions=True)
    finally:
        router.discard()

    assert held == (0, 8)
    assert sorted(type(outcome).__name__ for outcome in outcomes) == ["ModelResponse"] * 2 + ["RateLimitError"] * 6


async def _until(holds: Callable[[], bool]) -> None:
    for _ in range(500):
        if holds():
            return
        await asyncio.sleep(0.01)
    pytest.fail("the condition never held")


def test_a_sync_call_reserves_and_settles_its_io_tokens_on_what_it_used() -> None:
    handle: Final = FakeUsageHandle()
    router: Final = _io_router(_held_deployment(MANTLE_OPUS), handle)
    try:
        served: Final = router.completion(
            model="held", messages=[{"role": "user", "content": "hello"}], max_tokens=10, mock_response="hi"
        )
    finally:
        router.discard()

    usage: Final = served.usage  # pyright: ignore[reportAttributeAccessIssue]  # a ModelResponse
    assert _windows_count(handle, "held", MANTLE_OPUS) == (usage.prompt_tokens, usage.completion_tokens)


@pytest.mark.asyncio
async def test_a_request_cancelled_mid_reservation_hands_back_what_it_reserved() -> None:
    held_store: Final = _HeldIncrement(lambda counter, value: counter.kind == "otpm" and value > 0)
    router: Final = _io_router(_held_deployment(MANTLE_OPUS), held_store)
    try:
        call: Final[asyncio.Task[object]] = asyncio.create_task(_chat(max_tokens=100, mock_response="hi")(router))
        await held_store.holding.wait()
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        held_store.release.set()
        for _ in range(10):
            await asyncio.sleep(0)
    finally:
        router.discard()

    assert _windows_count(held_store, "held", MANTLE_OPUS) == (0, 0)


class _HeldPipeline(FakeUsageHandle):
    """A connected usage store holding its first pipelined increment until ``release`` is set."""

    def __init__(self) -> None:
        super().__init__(redis={})
        self.holding: Final = asyncio.Event()
        self.release: Final = asyncio.Event()

    async def increment_pipeline(self, increments: Sequence[CounterIncrement]) -> list[float]:  # pyright: ignore[reportIncompatibleMethodOverride]  # awaited like the future it returns
        if not self.holding.is_set():
            self.holding.set()
            await self.release.wait()
        return await super().increment_pipeline(increments)


@pytest.mark.asyncio
async def test_a_request_cancelled_after_its_reservation_but_before_its_attempt_hands_it_back() -> None:
    held_store: Final = _HeldPipeline()
    router: Final = _io_router(_held_deployment(MANTLE_OPUS, rpm=5), held_store)
    try:
        call: Final[asyncio.Task[object]] = asyncio.create_task(_chat(max_tokens=100, mock_response="hi")(router))
        await held_store.holding.wait()
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        held_store.release.set()
        for _ in range(10):
            await asyncio.sleep(0)
    finally:
        router.discard()

    assert _windows_count(held_store, "held", MANTLE_OPUS) == (0, 0)


@pytest.mark.asyncio
async def test_a_request_whose_output_cap_cannot_be_read_is_served_reserving_nothing() -> None:
    handle: Final = FakeUsageHandle(redis={})
    router: Final = _io_router(_held_deployment("openai/gpt-4.1-mini"), handle)
    try:
        served: Final = await _chat(max_tokens="not a number", mock_response="hi")(router)
    finally:
        router.discard()

    assert (served.choices[0].message.content, _windows_count(handle, "held", "openai/gpt-4.1-mini")) == ("hi", (0, 0))  # pyright: ignore[reportAttributeAccessIssue]  # a ModelResponse


async def _settled(handle: FakeUsageHandle, model: str, expected: tuple[int, int]) -> tuple[int, int]:
    """The io windows once the stream's logging settled them, or as they stand when it never did."""
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)
    for _ in range(200):
        if _windows_count(handle, "held", model) == expected:
            break
        await asyncio.sleep(0.01)
    return _windows_count(handle, "held", model)


_STREAMED_RESPONSE: Final = {
    **_RESPONSES_REPLY,
    "id": "resp_streamed",
    "usage": {"input_tokens": 9, "input_tokens_details": {"cached_tokens": 4}, "output_tokens": 3, "total_tokens": 12},
}


def _responses_event_stream(_: httpx.Request) -> httpx.Response:
    events: Final = (
        {"type": "response.created", "response": {**_STREAMED_RESPONSE, "status": "in_progress", "usage": None}},
        {"type": "response.completed", "response": _STREAMED_RESPONSE},
    )
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events),
    )


def _responses_stream(router: Router) -> Awaitable[object]:
    return router.aresponses(model="held", input="hello", stream=True)  # pyright: ignore[reportUnknownMemberType, reportReturnType]  # Router.aresponses kwargs are untyped


def _messages_stream(router: Router) -> Awaitable[object]:
    return router.aanthropic_messages(  # pyright: ignore[reportUnknownMemberType, reportReturnType]  # Router.aanthropic_messages kwargs are untyped
        model="held", messages=[{"role": "user", "content": "hello"}], max_tokens=50, stream=True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("open_stream", [_responses_stream, _messages_stream], ids=["responses", "messages"])
async def test_a_streamed_reply_settles_its_reservation_on_its_uncached_input_and_output(
    open_stream: Callable[[Router], Awaitable[object]], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post("https://api.openai.com/v1/responses").mock(side_effect=_responses_event_stream)
    handle: Final = FakeUsageHandle()
    router: Final = _io_router(_held_deployment("openai/gpt-4.1-mini"), handle)
    try:
        stream: Final = await open_stream(router)
        _ = [item async for item in stream]  # pyright: ignore[reportGeneralTypeIssues, reportUnknownVariableType]  # a stream
        settled: Final = await _settled(handle, "openai/gpt-4.1-mini", (9 - 4, 3))
    finally:
        router.discard()

    assert settled == (9 - 4, 3)


@pytest.mark.asyncio
async def test_a_streamed_response_settles_its_reservation_on_the_tokens_it_used() -> None:
    handle: Final = FakeUsageHandle()
    router: Final = _io_router(_held_deployment("openai/gpt-4.1-mini"), handle)
    try:
        stream: Final = await router.acompletion(  # pyright: ignore[reportUnknownMemberType]  # Router.acompletion kwargs are untyped
            model="held",
            messages=[{"role": "user", "content": "hello"}],
            mock_response="a streamed answer",
            stream=True,
            stream_options={"include_usage": True},
        )
        chunks: Final = [chunk async for chunk in stream]  # pyright: ignore[reportGeneralTypeIssues, reportUnknownVariableType]  # a CustomStreamWrapper
        usage: Final = chunks[-1].usage  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # the final chunk carries the usage
        used: Final = (usage.prompt_tokens, usage.completion_tokens)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # see above
        settled: Final = await _settled(handle, "openai/gpt-4.1-mini", used)  # pyright: ignore[reportUnknownArgumentType]  # see above
    finally:
        router.discard()

    assert settled == used


class _CutAfterOneChunk(httpx.AsyncByteStream):
    """An OpenAI chat stream that sends one chunk, then loses the connection."""

    async def __aiter__(self) -> AsyncIterator[bytes]:
        chunk: Final = {
            "id": "chatcmpl-cut",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4.1-mini",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "a"}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(chunk)}\n\n".encode()
        raise httpx.ReadError("connection lost")


@pytest.mark.asyncio
async def test_a_stream_that_fails_after_it_opened_hands_its_reservation_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    handle: Final = FakeUsageHandle()
    router: Final = _io_router(_held_deployment("openai/gpt-4.1-mini", api_base="https://cut.invalid/v1"), handle)
    try:
        with respx.mock(assert_all_called=False) as provider:
            _ = provider.post("https://cut.invalid/v1/chat/completions").mock(
                return_value=httpx.Response(
                    200, stream=_CutAfterOneChunk(), headers={"content-type": "text/event-stream"}
                )
            )
            stream: Final = await router.acompletion(  # pyright: ignore[reportUnknownMemberType]  # Router.acompletion kwargs are untyped
                model="held", messages=[{"role": "user", "content": "hello"}], max_tokens=50, stream=True
            )
            with pytest.raises(Exception):  # noqa: B017  # whatever the cut stream raises
                async for _ in stream:  # pyright: ignore[reportGeneralTypeIssues]  # a CustomStreamWrapper
                    pass
        settled: Final = await _settled(handle, "openai/gpt-4.1-mini", (0, 0))
    finally:
        router.discard()

    assert settled == (0, 0)


def test_a_sync_stream_settles_its_reservation_on_the_tokens_it_used() -> None:
    handle: Final = FakeUsageHandle()
    router: Final = _io_router(_held_deployment("openai/gpt-4.1-mini"), handle)
    try:
        stream: Final = router.completion(  # pyright: ignore[reportUnknownMemberType]  # Router.completion kwargs are untyped
            model="held",
            messages=[{"role": "user", "content": "hello"}],
            mock_response="a streamed answer",
            stream=True,
            stream_options={"include_usage": True},
        )
        chunks: Final = list(stream)  # pyright: ignore[reportArgumentType, reportUnknownVariableType]  # a CustomStreamWrapper
    finally:
        router.discard()

    usage: Final = chunks[-1].usage  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # the final chunk carries the usage
    assert _windows_count(handle, "held", "openai/gpt-4.1-mini") == (usage.prompt_tokens, usage.completion_tokens)  # pyright: ignore[reportUnknownMemberType]  # see above
