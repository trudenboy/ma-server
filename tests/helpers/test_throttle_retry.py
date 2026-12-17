"""Tests for the throttle_with_retries decorator and ThrottlerManager."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Generator
from unittest.mock import AsyncMock, patch

import pytest
from music_assistant_models.errors import ResourceTemporarilyUnavailable, RetriesExhausted

from music_assistant.helpers.throttle_retry import (
    MAX_RETRY_AFTER,
    MAX_WAIT_TIME,
    ThrottlerManager,
    _give_up,
    current_priority,
    is_rate_limit_error,
    parse_retry_after,
    rate_limit_translation,
    request_priority,
    set_request_priority,
    throttle_with_retries,
    with_request_priority,
    without_rate_limit_waits,
)


class FakeProvider:
    """
    Minimal provider stub for testing the decorator.

    The decorator requires `self.throttler` and `self.logger`.
    """

    def __init__(self) -> None:
        """Initialize."""
        # a fresh throttler per provider: a cooldown armed by one test must not leak
        self.throttler = ThrottlerManager(
            rate_limit=100, period=0.01, retry_attempts=5, initial_backoff=4
        )
        self.logger = logging.getLogger("test.fake_provider")
        self.call_count = 0
        self.on_call: Callable[[int], None] | None = None
        self._side_effects: list[Exception | str] = []

    def set_side_effects(self, effects: list[Exception | str]) -> None:
        """Configure what happens on each call.

        :param effects: List of exceptions to raise, or "ok" to return successfully.
        """
        self._side_effects = list(effects)
        self.call_count = 0

    @throttle_with_retries
    async def api_call(self, value: str) -> str:
        """Simulate an API call."""
        self.call_count += 1
        if self.on_call:
            self.on_call(self.call_count)
        if self._side_effects:
            effect = self._side_effects.pop(0)
            if isinstance(effect, Exception):
                raise effect
        return value


@pytest.fixture
def provider() -> FakeProvider:
    """Create a FakeProvider with fast throttler for tests."""
    return FakeProvider()


class FakeClock:
    """Virtual monotonic clock, advanced by the sleeps of the code under test."""

    def __init__(self) -> None:
        """Initialize."""
        self.now = 0.0
        self.sleeps: list[float] = []

    async def sleep(self, seconds: float) -> None:
        """Advance the clock instead of waiting, recording what was slept."""
        self.sleeps.append(seconds)
        self.now += seconds

    def monotonic(self) -> float:
        """Return the current virtual time."""
        return self.now


@pytest.fixture
def fake_clock() -> Generator[FakeClock]:
    """Run the throttler on a virtual clock, so backoffs cost no wall time."""
    clock = FakeClock()
    with (
        patch("music_assistant.helpers.throttle_retry.asyncio.sleep", clock.sleep),
        patch("music_assistant.helpers.throttle_retry.time.monotonic", clock.monotonic),
    ):
        yield clock


class TestBasicBehavior:
    """Basic success/failure behavior."""

    async def test_successful_call(self, provider: FakeProvider) -> None:
        """Successful call passes through cleanly."""
        result = await provider.api_call("hello")
        assert result == "hello"
        assert provider.call_count == 1

    async def test_retries_exhausted(self, provider: FakeProvider, fake_clock: FakeClock) -> None:
        """Exhausting all retries raises RetriesExhausted."""
        provider.set_side_effects([ResourceTemporarilyUnavailable("fail")] * 5)
        with pytest.raises(RetriesExhausted) as exc_info:
            await provider.api_call("test")
        assert provider.call_count == 5
        assert exc_info.value.translation_key == "retries_exhausted"

    async def test_recovery_after_failures(
        self, provider: FakeProvider, fake_clock: FakeClock
    ) -> None:
        """Succeeds after transient failures."""
        provider.set_side_effects(
            [
                ResourceTemporarilyUnavailable("fail"),
                ResourceTemporarilyUnavailable("fail"),
                "ok",
            ]
        )
        result = await provider.api_call("recovered")
        assert result == "recovered"
        assert provider.call_count == 3


class TestServerProvidedBackoff:
    """When the server provides a Retry-After value, use it exactly."""

    async def test_server_backoff_used_exactly(
        self, provider: FakeProvider, mock_sleep: AsyncMock
    ) -> None:
        """Server-provided backoff should be used without doubling."""
        provider.set_side_effects(
            [
                ResourceTemporarilyUnavailable("rate limited", backoff_time=2),
                ResourceTemporarilyUnavailable("rate limited", backoff_time=2),
                ResourceTemporarilyUnavailable("rate limited", backoff_time=2),
                "ok",
            ]
        )
        result = await provider.api_call("ok")
        assert result == "ok"
        assert provider.call_count == 4

        # All three retries should sleep exactly 2s, not 2→4→8
        sleep_times = [call.args[0] for call in mock_sleep.call_args_list]
        assert sleep_times == [2.0, 2.0, 2.0]

    async def test_varying_server_backoff(
        self, provider: FakeProvider, fake_clock: FakeClock
    ) -> None:
        """Each retry should use the server's current value."""
        provider.set_side_effects(
            [
                ResourceTemporarilyUnavailable("rate limited", backoff_time=3),
                ResourceTemporarilyUnavailable("rate limited", backoff_time=5),
                ResourceTemporarilyUnavailable("rate limited", backoff_time=1),
                "ok",
            ]
        )
        result = await provider.api_call("ok")
        assert result == "ok"

        sleep_times = [call.args[0] for call in mock_sleep.call_args_list]
        assert sleep_times == [3.0, 5.0, 1.0]


class TestExponentialBackoffWithJitter:
    """When no server backoff is provided, use exponential backoff with jitter."""

    async def test_exponential_backoff_increases(
        self, provider: FakeProvider, fake_clock: FakeClock
    ) -> None:
        """Backoff should roughly double each retry (with jitter)."""
        provider.set_side_effects(
            [
                ResourceTemporarilyUnavailable("error"),
                ResourceTemporarilyUnavailable("error"),
                ResourceTemporarilyUnavailable("error"),
                ResourceTemporarilyUnavailable("error"),
                "ok",
            ]
        )
        result = await provider.api_call("ok")
        assert result == "ok"

        sleep_times = fake_clock.sleeps
        assert len(sleep_times) == 4

        # With initial_backoff=4 and jitter ±25%:
        # Attempt 0: base=4, range [3.0, 5.0]
        # Attempt 1: base=8, range [6.0, 10.0]
        # Attempt 2: base=16, range [12.0, 20.0]
        # Attempt 3: base=32, range [24.0, 40.0]
        assert 3.0 <= sleep_times[0] <= 5.0
        assert 6.0 <= sleep_times[1] <= 10.0
        assert 12.0 <= sleep_times[2] <= 20.0
        assert 24.0 <= sleep_times[3] <= 40.0

    async def test_backoff_capped_at_max(self, fake_clock: FakeClock) -> None:
        """Exponential backoff should not exceed MAX_BACKOFF (120s)."""
        provider = FakeProvider()
        # Override with a very high initial_backoff
        provider.throttler = ThrottlerManager(
            rate_limit=100, period=0.01, retry_attempts=5, initial_backoff=100
        )
        provider.set_side_effects(
            [
                ResourceTemporarilyUnavailable("error"),
                ResourceTemporarilyUnavailable("error"),
                ResourceTemporarilyUnavailable("error"),
                ResourceTemporarilyUnavailable("error"),
                "ok",
            ]
        )
        await provider.api_call("ok")

        sleep_times = fake_clock.sleeps
        # Jitter is applied before capping, so no value should exceed MAX_BACKOFF (120)
        for t in sleep_times:
            assert t <= 120.0


class TestMixedBackoff:
    """Test switching between server-provided and exponential backoff."""

    async def test_server_then_exponential(
        self, provider: FakeProvider, fake_clock: FakeClock
    ) -> None:
        """After server-provided backoff, exponential continues from its own counter."""
        provider.set_side_effects(
            [
                # First: server says wait 2s
                ResourceTemporarilyUnavailable("rate limited", backoff_time=2),
                # Then: no server guidance, fall back to exponential
                ResourceTemporarilyUnavailable("error"),
                ResourceTemporarilyUnavailable("error"),
                "ok",
            ]
        )
        result = await provider.api_call("ok")
        assert result == "ok"

        sleep_times = [call.args[0] for call in mock_sleep.call_args_list]
        # Retry 1: server says 2
        assert sleep_times[0] == 2.0
        # Retry 2: exponential starts at initial=4 (unchanged by server retry), jitter ±25%
        assert 3.0 <= sleep_times[1] <= 5.0
        # Retry 3: doubled to 8, jitter ±25%
        assert 6.0 <= sleep_times[2] <= 10.0

    async def test_exponential_then_server(
        self, provider: FakeProvider, fake_clock: FakeClock
    ) -> None:
        """Server-provided backoff overrides even after exponential was growing."""
        provider.set_side_effects(
            [
                ResourceTemporarilyUnavailable("error"),  # no server guidance
                ResourceTemporarilyUnavailable("error"),  # no server guidance
                ResourceTemporarilyUnavailable("rate limited", backoff_time=1),  # server says 1
                "ok",
            ]
        )
        result = await provider.api_call("ok")
        assert result == "ok"

        sleep_times = fake_clock.sleeps
        # Retries 1-2: exponential (4 jittered, 8 jittered)
        assert 3.0 <= sleep_times[0] <= 5.0
        assert 6.0 <= sleep_times[1] <= 10.0
        # Retry 3: server says 1, used exactly
        assert sleep_times[2] == 1.0


class TestRequestPriority:
    """The priority of a request follows the context it is made from."""

    def test_default_is_normal(self) -> None:
        """A request made without a priority set counts as a user action."""
        assert current_priority() is RequestPriority.NORMAL

    def test_request_priority_applies_within_the_block(self) -> None:
        """The priority applies within the block and is reset after it."""
        with request_priority(RequestPriority.LOW):
            assert current_priority() is RequestPriority.LOW
            with request_priority(RequestPriority.HIGH):
                assert current_priority() is RequestPriority.HIGH
            assert current_priority() is RequestPriority.LOW
        assert REQUEST_PRIORITY.get() is RequestPriority.NORMAL

    def test_request_priority_resets_after_an_exception(self) -> None:
        """The priority is reset when the block raises."""
        with pytest.raises(ValueError, match="boom"), request_priority(RequestPriority.HIGH):
            raise ValueError("boom")
        assert REQUEST_PRIORITY.get() is RequestPriority.NORMAL

    async def test_with_request_priority_applies_during_the_call_only(self) -> None:
        """The decorated function runs with the priority, its caller keeps its own."""

        @with_request_priority(RequestPriority.HIGH)
        async def playback_call(value: str) -> tuple[str, RequestPriority]:
            return value, current_priority()

        assert await playback_call("a") == ("a", RequestPriority.HIGH)
        assert current_priority() is RequestPriority.NORMAL

    async def test_set_request_priority_overrides_the_inherited_priority(self) -> None:
        """A task entry sets its priority, whatever it inherited from its caller."""

        async def task_entry(priority: RequestPriority) -> RequestPriority:
            set_request_priority(priority)
            return current_priority()

        assert await asyncio.create_task(task_entry(RequestPriority.HIGH)) is RequestPriority.HIGH
        with request_priority(RequestPriority.HIGH):
            low_task = asyncio.create_task(task_entry(RequestPriority.LOW))
            assert current_priority() is RequestPriority.HIGH
        assert await low_task is RequestPriority.LOW


class TestThrottlerOrder:
    """Waiters are served by priority, and by arrival within the same priority."""

    async def test_higher_priority_is_served_first(self) -> None:
        """Waiters that queued as low, normal and high are served high, normal, low."""
        throttler = Throttler(rate_limit=1, period=0.1)
        await throttler.acquire(RequestPriority.NORMAL)
        served, tasks = await _acquire_in_order(
            throttler, [RequestPriority.LOW, RequestPriority.NORMAL, RequestPriority.HIGH]
        )
        async with asyncio.timeout(5):
            await asyncio.gather(*tasks)
        assert served == [2, 1, 0]

    async def test_same_priority_is_served_in_order_of_arrival(self) -> None:
        """Waiters of the same priority are served in the order they arrived."""
        throttler = Throttler(rate_limit=1, period=0.1)
        await throttler.acquire(RequestPriority.NORMAL)
        served, tasks = await _acquire_in_order(throttler, [RequestPriority.NORMAL] * 3)
        async with asyncio.timeout(5):
            await asyncio.gather(*tasks)
        assert served == [0, 1, 2]

    async def test_later_caller_does_not_overtake_a_queued_one(self) -> None:
        """A caller queues behind a waiter of the same priority, even when a slot is free."""
        throttler = Throttler(rate_limit=1, period=0.2)
        await throttler.acquire(RequestPriority.NORMAL)
        served, tasks = await _acquire_in_order(throttler, [RequestPriority.NORMAL])
        # a slot is free now, but the first waiter is still asleep until the window moves on
        throttler.rate_limit = 2
        late_served, late_tasks = await _acquire_in_order(throttler, [RequestPriority.NORMAL])
        await asyncio.sleep(0.05)
        assert not late_tasks[0].done()
        async with asyncio.timeout(5):
            await asyncio.gather(*tasks)
            await asyncio.gather(*late_tasks)
        assert served == [0]
        assert late_served == [0]

    async def test_cancelled_waiter_does_not_block_the_next_one(self) -> None:
        """A waiter that is cancelled leaves the line and the waiter behind it is served."""
        throttler = Throttler(rate_limit=1, period=0.1)
        await throttler.acquire(RequestPriority.NORMAL)
        served, tasks = await _acquire_in_order(throttler, [RequestPriority.NORMAL] * 2)
        tasks[0].cancel()
        async with asyncio.timeout(5):
            await tasks[1]
        assert served == [1]
        assert tasks[0].cancelled()


class TestThrottlerPriorities:
    """Low priority requests use half of the rate limit and are paced, the others are not."""

    async def test_low_priority_leaves_headroom(self, fake_clock: FakeClock) -> None:
        """Low priority gets at most half of the window while normal requests still pass."""
        throttler = Throttler(rate_limit=4, period=100)
        assert await throttler.acquire(RequestPriority.LOW) == 0
        assert await throttler.acquire(RequestPriority.LOW) == pytest.approx(50)
        assert await throttler.acquire(RequestPriority.NORMAL) == 0
        assert await throttler.acquire(RequestPriority.NORMAL) == 0
        # the pacer alone would allow it at 100, the window holds it until two slots expire
        assert await throttler.acquire(RequestPriority.LOW) == pytest.approx(100)

    async def test_low_priority_yields_to_normal_requests(self, fake_clock: FakeClock) -> None:
        """Once normal requests hold half of the window, a low priority request waits."""
        throttler = Throttler(rate_limit=4, period=100)
        await throttler.acquire(RequestPriority.NORMAL)
        await throttler.acquire(RequestPriority.NORMAL)
        assert await throttler.acquire(RequestPriority.LOW) == pytest.approx(100)
        assert fake_clock.sleeps == [pytest.approx(100)]

    async def test_low_priority_is_paced(self, fake_clock: FakeClock) -> None:
        """Two low priority requests in a row are spread over the low priority share."""
        throttler = Throttler(rate_limit=30, period=30)
        assert await throttler.acquire(RequestPriority.LOW) == 0
        assert await throttler.acquire(RequestPriority.LOW) == pytest.approx(2)
        assert fake_clock.now == pytest.approx(2)

    async def test_normal_burst_is_not_paced(self, fake_clock: FakeClock) -> None:
        """A burst of normal requests up to the rate limit passes without delay."""
        throttler = Throttler(rate_limit=30, period=30)
        for _ in range(30):
            assert await throttler.acquire(RequestPriority.NORMAL) == 0
        assert fake_clock.sleeps == []

    async def test_low_priority_gets_half_of_a_rate_limit_of_one(
        self, fake_clock: FakeClock
    ) -> None:
        """At a rate limit of one, low priority takes every other period and leaves the rest."""
        throttler = Throttler(rate_limit=1, period=10)
        assert await throttler.acquire(RequestPriority.LOW) == 0
        assert await throttler.acquire(RequestPriority.LOW) == pytest.approx(20)
        # the period in between is free for a user action
        assert await throttler.acquire(RequestPriority.NORMAL) == pytest.approx(10)

    async def test_every_granted_slot_counts(self, fake_clock: FakeClock) -> None:
        """A high priority request takes a slot of the window like any other request."""
        throttler = Throttler(rate_limit=2, period=100)
        await throttler.acquire(RequestPriority.HIGH)
        assert await throttler.acquire(RequestPriority.NORMAL) == 0
        assert await throttler.acquire(RequestPriority.NORMAL) == pytest.approx(100)

    async def test_priority_defaults_to_the_current_context(self, fake_clock: FakeClock) -> None:
        """Without an explicit priority the throttler uses the priority of the context."""
        throttler = Throttler(rate_limit=30, period=30)
        with request_priority(RequestPriority.LOW):
            assert await throttler.acquire() == 0
            # the second low priority request meets the pacer
            assert await throttler.acquire() == pytest.approx(2)
        # a user action is not paced
        assert await throttler.acquire() == 0


class TestThrottlerVirtualClock:
    """A single waiting caller gets its slot after one sleep on the virtual clock."""

    async def test_normal_caller_behind_a_full_window(self, fake_clock: FakeClock) -> None:
        """A normal caller behind a full window sleeps once, until the oldest slot expires."""
        fake_clock.now = 0.7
        throttler = Throttler(rate_limit=2, period=0.1)
        await throttler.acquire(RequestPriority.NORMAL)
        await throttler.acquire(RequestPriority.NORMAL)
        assert await throttler.acquire(RequestPriority.NORMAL) == pytest.approx(0.1)
        assert fake_clock.sleeps == [pytest.approx(0.1)]

    async def test_low_caller_held_by_the_pacer(self, fake_clock: FakeClock) -> None:
        """A low priority caller held by the pacer sleeps once, for the pacing interval."""
        fake_clock.now = 0.7
        throttler = Throttler(rate_limit=30, period=0.3)
        await throttler.acquire(RequestPriority.LOW)
        assert await throttler.acquire(RequestPriority.LOW) == pytest.approx(0.02)
        assert fake_clock.sleeps == [pytest.approx(0.02)]


class TestThrottlerManagerPriority:
    """Playback takes a slot without sitting out a cooldown."""

    @pytest.mark.parametrize("cooldown", [5, MAX_WAIT_TIME])
    async def test_high_priority_passes_a_short_cooldown(
        self, fake_clock: FakeClock, cooldown: int
    ) -> None:
        """A high priority request neither waits out nor fails on a short cooldown."""
        throttler = ThrottlerManager(rate_limit=1, period=10)
        throttler.set_cooldown(cooldown)
        with request_priority(RequestPriority.HIGH):
            async with throttler.acquire() as delay:
                assert delay == 0
        assert fake_clock.now == 0
        assert throttler.cooldown_remaining == cooldown

    async def test_high_priority_fails_on_a_long_cooldown(self, fake_clock: FakeClock) -> None:
        """A high priority request fails right away instead of passing a long cooldown."""
        throttler = ThrottlerManager(rate_limit=1, period=10)
        throttler.set_cooldown(MAX_WAIT_TIME + 1)
        with request_priority(RequestPriority.HIGH), pytest.raises(RateLimited) as exc_info:
            async with throttler.acquire():
                pytest.fail("a request went out during a long cooldown")
        assert exc_info.value.backoff_time == MAX_WAIT_TIME + 1
        assert fake_clock.now == 0

    async def test_high_priority_waits_for_a_free_slot(self, fake_clock: FakeClock) -> None:
        """A high priority request still waits for a free slot when the window is full."""
        throttler = ThrottlerManager(rate_limit=1, period=10)
        throttler.set_cooldown(MAX_WAIT_TIME)
        with request_priority(RequestPriority.HIGH):
            async with throttler.acquire():
                pass
            async with throttler.acquire() as delay:
                assert delay == pytest.approx(10)

    @pytest.mark.parametrize("priority", [RequestPriority.NORMAL, RequestPriority.HIGH])
    async def test_foreground_that_does_not_wait_fails_on_any_cooldown(
        self, fake_clock: FakeClock, priority: RequestPriority
    ) -> None:
        """A call that can be served elsewhere fails on a short cooldown instead of waiting."""
        throttler = ThrottlerManager(rate_limit=1, period=10, foreground_waits_out_cooldown=False)
        throttler.set_cooldown(5)
        with request_priority(priority), pytest.raises(RateLimited) as exc_info:
            async with throttler.acquire():
                pytest.fail("a request went out during a cooldown")
        assert exc_info.value.backoff_time == 5
        assert fake_clock.now == 0

    async def test_call_failed_on_a_short_cooldown_gets_the_generic_message(
        self, provider: FakeProvider, fake_clock: FakeClock
    ) -> None:
        """A call that fails on a cooldown of a minute or less does not name the wait."""
        provider.throttler = ThrottlerManager(
            rate_limit=100, period=0.01, foreground_waits_out_cooldown=False
        )
        provider.throttler.set_cooldown(5)
        with pytest.raises(RetriesExhausted) as exc_info:
            await provider.api_call("ok")
        assert provider.call_count == 0
        assert exc_info.value.translation_key == "rate_limited"
        assert exc_info.value.translation_args == []

    async def test_background_waits_out_a_short_cooldown_either_way(
        self, fake_clock: FakeClock
    ) -> None:
        """Background work waits out a short cooldown, also when foreground calls do not."""
        throttler = ThrottlerManager(rate_limit=1, period=10, foreground_waits_out_cooldown=False)
        throttler.set_cooldown(5)
        with request_priority(RequestPriority.LOW):
            async with throttler.acquire() as delay:
                assert delay == pytest.approx(5)
        assert fake_clock.now == pytest.approx(5)

    async def test_foreground_that_stood_in_line_fails_on_a_cooldown_armed_meanwhile(
        self, fake_clock: FakeClock
    ) -> None:
        """A cooldown armed while a call waited for a free slot fails it instead of holding it."""
        throttler = ThrottlerManager(rate_limit=1, period=10, foreground_waits_out_cooldown=False)
        take_slot = throttler.throttler.acquire

        async def _limited_meanwhile(priority: RequestPriority | None = None) -> float:
            delay = await take_slot(priority)
            throttler.set_cooldown(5)
            return delay

        with (
            patch.object(throttler.throttler, "acquire", _limited_meanwhile),
            request_priority(RequestPriority.NORMAL),
            pytest.raises(RateLimited),
        ):
            async with throttler.acquire():
                pytest.fail("a request went out during a cooldown")
        assert fake_clock.now == 0

    async def test_set_rate_limit_changes_the_low_limit(self, fake_clock: FakeClock) -> None:
        """A raised rate limit raises the share of low priority requests along with it."""
        throttler = ThrottlerManager(rate_limit=2, period=100)
        throttler.set_rate_limit(rate_limit=4, period=100)
        with request_priority(RequestPriority.LOW):
            async with throttler.acquire():
                pass
            # low limit 2 of 4: only the pacer holds the second one, not the window
            async with throttler.acquire() as delay:
                assert delay == pytest.approx(50)


class TestParseRetryAfter:
    """Tests for RFC 9110 Retry-After header parsing."""

    def test_none_returns_zero(self) -> None:
        """Missing header returns 0."""
        assert parse_retry_after(None) == 0

    def test_integer_string(self) -> None:
        """Standard delay-seconds format."""
        assert parse_retry_after("120") == 120
        assert parse_retry_after("0") == 0
        assert parse_retry_after("1") == 1

    def test_negative_clamped_to_zero(self) -> None:
        """Negative values (non-conforming) are clamped to 0."""
        assert parse_retry_after("-5") == 0

    def test_http_date(self) -> None:
        """RFC 9110 HTTP-date format returns seconds until that time."""
        import datetime  # noqa: PLC0415

        # Create a date 60 seconds in the future
        future = datetime.datetime.now(tz=datetime.UTC) + datetime.timedelta(seconds=60)
        date_str = future.strftime("%a, %d %b %Y %H:%M:%S GMT")
        result = parse_retry_after(date_str)
        # Allow ±2 seconds tolerance for test execution time
        assert 58 <= result <= 62

    def test_http_date_in_past(self) -> None:
        """HTTP-date in the past returns 0 (clamped)."""
        assert parse_retry_after("Mon, 01 Jan 2024 00:00:00 GMT") == 0

    def test_garbage_returns_zero(self) -> None:
        """Unparsable values return 0."""
        assert parse_retry_after("not-a-number") == 0
        assert parse_retry_after("") == 0
        assert parse_retry_after("1.5") == 0  # floats are not valid per RFC 9110


class TestIsRateLimitError:
    """Tests for recognising a rate limit among the errors a call fails with."""

    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            pytest.param(RateLimited("Rate limited", backoff_time=90), True, id="rate-limited"),
            pytest.param(
                _give_up(RateLimited("Rate limited", backoff_time=30), 30),
                True,
                id="given-up-rate-limit",
            ),
            pytest.param(
                _give_up(RateLimited("Rate limited", backoff_time=90), 90),
                True,
                id="given-up-rate-limit-in-minutes",
            ),
            pytest.param(
                _give_up(RateLimited("Rate limited", backoff_time=7200), 7200),
                True,
                id="given-up-rate-limit-in-hours",
            ),
            # what Spotify raises itself for a rate limit
            pytest.param(
                RetriesExhausted("Rate limited", translation_key=RateLimited.translation_key),
                True,
                id="keyed-retries-exhausted",
            ),
            pytest.param(
                RetriesExhausted("Retries exhausted, failed after 5 attempts"),
                False,
                id="retries-exhausted",
            ),
            # a 503 with a long Retry-After
            pytest.param(
                _give_up(ResourceTemporarilyUnavailable("Unavailable", backoff_time=120), 120),
                False,
                id="given-up-unavailable",
            ),
        ],
    )
    def test_recognises_a_rate_limit(self, error: Exception, expected: bool) -> None:
        """A rate limit is recognised whether it was raised as is or given up on."""
        assert is_rate_limit_error(error) is expected


class TestRateLimitTranslation:
    """Tests for the rate limit message that names the wait."""

    @pytest.mark.parametrize(
        ("wait", "expected"),
        [
            (60, ("rate_limited", [])),
            (61, ("rate_limited_minutes", [2])),
            (3600, ("rate_limited_minutes", [60])),
            (7199, ("rate_limited_minutes", [120])),
            (7200, ("rate_limited_hours", [2])),
            (61500, ("rate_limited_hours", [17])),
            (86400, ("rate_limited_hours", [24])),
        ],
    )
    def test_wait_is_named_from_over_a_minute(
        self, wait: float, expected: tuple[str, list[int]]
    ) -> None:
        """A wait over a minute is named in minutes, from two hours on in hours."""
        assert rate_limit_translation(wait) == expected
