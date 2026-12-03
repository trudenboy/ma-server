"""Cache controller implementation."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import time
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from music_assistant_models.background_task import TaskSchedule
from music_assistant_models.config_entries import ConfigActionResult, ConfigEntry
from music_assistant_models.enums import ConfigEntryType

from music_assistant.constants import (
    DB_TABLE_CACHE,
    DB_TABLE_SETTINGS,
    VACUUM_MIN_RECLAIM_RATIO,
)
from music_assistant.controllers.cache.constants import (
    BYPASS_CACHE,
    CACHE_DATABASE_CLEANUP_TASK_ID,
    CONF_CLEAR_CACHE,
    DB_SCHEMA_VERSION,
    DEFAULT_CACHE_EXPIRATION,
    LOGGER,
    MAX_CACHE_DB_SIZE_MB,
    SWR_FALLBACK_MAX_AGE,
)
from music_assistant.controllers.tasks.context import (
    update_current_task_progress_text,
)
from music_assistant.helpers.database import DatabaseConnection
from music_assistant.helpers.datetime import local_clock_time_to_utc
from music_assistant.helpers.json import (
    JSON_DECODE_EXCEPTIONS,
    SerializableType,
    async_json_loads,
    json_dumps,
    json_loads,
)
from music_assistant.models.core_controller import CoreController

if TYPE_CHECKING:
    from music_assistant_models.config_entries import CoreConfig

    from music_assistant import MusicAssistant
    from music_assistant.models.provider import Provider

LOGGER = logging.getLogger(f"{MASS_LOGGER_NAME}.cache")
CONF_CLEAR_CACHE = "clear_cache"
DEFAULT_CACHE_EXPIRATION = 86400 * 30  # 30 days
DB_SCHEMA_VERSION = 7
MAX_CACHE_DB_SIZE_MB = 2048

BYPASS_CACHE: ContextVar[bool] = ContextVar("BYPASS_CACHE", default=False)


class CacheController(CoreController):
    """Controller handling caching of data throughout the application."""

    domain: str = "cache"

    def __init__(self, mass: MusicAssistant) -> None:
        """Initialize core controller."""
        super().__init__(mass)
        self.database: DatabaseConnection | None = None
        self.manifest.name = "Cache controller"
        self.manifest.description = (
            "Music Assistant's core controller for caching data throughout the application."
        )
        self.manifest.icon = "memory"

    async def get_config_entries(self) -> tuple[ConfigEntry, ...]:
        """Return all Config Entries for this core module (if any)."""
        return (
            ConfigEntry(
                key=CONF_CLEAR_CACHE,
                type=ConfigEntryType.ACTION,
            ),
        )

    async def handle_config_action(
        self, action: str
    ) -> tuple[ConfigEntry, ...] | ConfigActionResult | None:
        """Handle a one-shot action button press and report its outcome."""
        if action == CONF_CLEAR_CACHE:
            await self.clear()
            return ConfigActionResult(translation_key=f"{CONF_CLEAR_CACHE}.result")
        return await super().handle_config_action(action)

    async def setup(self, config: CoreConfig) -> None:
        """Async initialize of cache module."""
        self.logger.info("Initializing cache controller...")
        await self._setup_database()

    async def post_setup(self) -> None:
        """Handle logic after all core controllers have been set up."""
        self._register_cleanup_task()

    async def close(self) -> None:
        """Cleanup on exit."""
        if self.database:
            await self.database.close()

    async def get_diagnostics(self) -> dict[str, SerializableType]:
        """Return diagnostics info for this controller to include in diagnostics reports."""
        return {
            "db_schema_version": DB_SCHEMA_VERSION,
            "db_size_mb": round(await self._get_cache_db_size_mb(), 1),
            "entries": await self.database.get_count(DB_TABLE_CACHE) if self.database else None,
        }

    async def get(
        self,
        key: str,
        provider: str = "default",
        category: int = 0,
        checksum: str | int | None = None,
        default: Any = None,
        allow_bypass: bool | None = None,
        base_class: Any = None,
    ) -> Any:
        """
        Get data from cache.

        Returns JSON-deserialized data (dicts, lists, strings, numbers, booleans, None).

        If base_class is provided, the raw data is automatically reconstructed using
        its from_dict() method. If the cached data is a list of dicts, each item is
        reconstructed individually.

        :param key: The (unique) lookup key of the cache object.
        :param provider: Provider id to group cache objects.
        :param category: Category to group cache objects.
        :param checksum: If provided, only return data if the stored checksum matches.
        :param default: Value to return if no cache object is found.
        :param allow_bypass: Whether to respect the BYPASS_CACHE context variable.
        :param base_class: If provided, reconstruct data using base_class.from_dict().
        """
        assert self.database is not None
        assert key, "No key provided"
        if allow_bypass and BYPASS_CACHE.get():
            return None, False, False
        cur_time = int(time.time())
        if checksum is not None and not isinstance(checksum, str):
            checksum = str(checksum)
        if (
            db_row := await self.database.get_row(
                DB_TABLE_CACHE, {"category": category, "provider": provider, "key": key}
            )
        ) and (not checksum or db_row["checksum"] == checksum):
            # if allow_bypass is not explicitly set,
            # determine it based on the 'persistent' flag of the cache entry
            if allow_bypass is None:
                allow_bypass = not bool(db_row["persistent"])
            if allow_bypass and BYPASS_CACHE.get():
                return None, False, False
            is_fresh = bool(db_row["expires"] >= cur_time)
            # skip deserialization for an expired entry the caller will not use
            if not is_fresh and not include_expired:
                return None, False, False
            try:
                data = await async_json_loads(db_row["data"])
            except JSON_DECODE_EXCEPTIONS as exc:
                LOGGER.error(
                    "Error parsing cache data for %s/%s/%s: %s",
                    provider,
                    category,
                    key,
                    str(exc),
                    exc_info=exc if self.logger.isEnabledFor(10) else None,
                )
            else:
                if base_class is not None and data is not None:
                    if isinstance(data, list):
                        return [base_class.from_dict(item) for item in data], is_fresh, True
                    return base_class.from_dict(data), is_fresh, True
                return data, is_fresh, True
        return None, False, False

    async def get_all(
        self,
        provider: str = "default",
        category: int = 0,
        base_class: Any = None,
    ) -> dict[str, Any]:
        """
        Return every non-expired cache entry for a provider/category as a key -> data mapping.

        Use this instead of many individual :meth:`get` calls when a caller needs to check a
        large number of keys against the cache at once (e.g. while scanning a whole library),
        since it issues a single query and a single deserialization batch rather than one of
        each per key.

        :param provider: Provider id to group cache objects.
        :param category: Category to group cache objects.
        :param base_class: If provided, reconstruct each entry using base_class.from_dict().
        """
        assert self.database is not None
        cur_time = int(time.time())
        rows = await self.database.get_rows_from_query(
            f"SELECT key, data FROM {DB_TABLE_CACHE} "
            "WHERE category = :category AND provider = :provider AND expires >= :cur_time",
            {"category": category, "provider": provider, "cur_time": cur_time},
            limit=0,
        )
        # deserialize every row in one thread-pool submission instead of one per row, which
        # otherwise means thousands of thread submissions/context switches on a large result
        result = await asyncio.to_thread(self._deserialize_rows, rows, provider, category)
        if base_class is not None:
            for key, data in result.items():
                if data is None:
                    continue
                result[key] = (
                    [base_class.from_dict(item) for item in data]
                    if isinstance(data, list)
                    else base_class.from_dict(data)
                )
        return result

    async def get_expiration(
        self,
        key: str,
        provider: str = "default",
        category: int = 0,
    ) -> int | None:
        """
        Return the expiration timestamp (epoch seconds) of a cache entry, if any.

        Cheap existence/freshness probe: only the expiration column is read, the
        stored data is not. Returns None when no entry exists for the given key.

        :param key: The (unique) lookup key of the cache object.
        :param provider: Provider id to group cache objects.
        :param category: Category to group cache objects.
        """
        assert self.database is not None
        assert key, "No key provided"
        rows = await self.database.get_rows_from_query(
            f"SELECT expires FROM {DB_TABLE_CACHE} "
            "WHERE category = :category AND provider = :provider AND key = :key",
            {"category": category, "provider": provider, "key": key},
            limit=1,
        )
        return int(rows[0]["expires"]) if rows else None

    async def set(
        self,
        key: str,
        data: SerializableType,
        expiration: int = DEFAULT_CACHE_EXPIRATION,
        provider: str = "default",
        category: int = 0,
        checksum: str | None = None,
        persistent: bool = False,
        allow_expired_cache: bool = False,
    ) -> None:
        """
        Store data in cache.

        Data must be JSON-serializable (str, int, float, bool, None, list, dict).
        Do not pass model objects directly — use .to_dict() first.
        Non-serializable data will raise TypeError.

        :param key: The (unique) lookup key of the cache object.
        :param data: JSON-serializable data to store.
        :param expiration: Time in seconds the cache object should be valid.
        :param provider: Provider id to group cache objects.
        :param category: Category to group cache objects.
        :param checksum: Optional checksum to store with the cache object.
        :param persistent: If True, the entry survives cache clears.
        """
        assert self.database is not None
        if not key:
            return
        if checksum is not None:
            checksum = str(checksum)
        expires = int(time.time() + expiration)
        # always serialize to JSON to ensure data is serializable
        # this raises if the data contains non-serializable objects
        data = await asyncio.to_thread(json_dumps, data)
        # upsert (update in place on the UNIQUE(category, key, provider) conflict) instead of
        # INSERT OR REPLACE, which deletes and re-inserts the row and so rewrites every index
        await self.database.upsert(
            DB_TABLE_CACHE,
            {
                "category": category,
                "provider": provider,
                "key": key,
                "expires": expires,
                "checksum": checksum,
                "data": data,
                "persistent": persistent,
                "allow_expired_cache": allow_expired_cache,
            },
        )

    async def delete(
        self, key: str | None, category: int | None = None, provider: str | None = None
    ) -> None:
        """Delete data from cache."""
        assert self.database is not None
        match: dict[str, str | int] = {}
        if key is not None:
            match["key"] = key
        if category is not None:
            match["category"] = category
        if provider is not None:
            match["provider"] = provider
        await self.database.delete(DB_TABLE_CACHE, match)

    async def delete_prefix(self, prefix: str, provider: str, category: int = 0) -> None:
        """
        Delete the cache entries of a provider whose key starts with the given prefix.

        :param prefix: The start of the keys to delete.
        :param provider: Provider id the entries are grouped by.
        :param category: Category the entries are grouped by.
        """
        assert self.database is not None
        assert prefix, "No prefix provided"
        # a key range rather than LIKE keeps the delete on the (category, key, provider) index
        await self.database.execute_write(
            f"DELETE FROM {DB_TABLE_CACHE} WHERE category = :category AND provider = :provider "
            "AND key >= :prefix AND key < :end",
            {
                "category": category,
                "provider": provider,
                "prefix": prefix,
                "end": prefix[:-1] + chr(ord(prefix[-1]) + 1),
            },
        )

    async def clear(
        self,
        key_filter: str | None = None,
        category_filter: int | None = None,
        provider_filter: str | None = None,
        include_persistent: bool = False,
    ) -> None:
        """Clear all/partial items from cache."""
        assert self.database is not None
        self.logger.info("Clearing database...")
        query_parts: list[str] = []
        if category_filter is not None:
            query_parts.append(f"category = {category_filter}")
        if provider_filter is not None:
            query_parts.append(f"provider LIKE '%{provider_filter}%'")
        if key_filter is not None:
            query_parts.append(f"key LIKE '%{key_filter}%'")
        if not include_persistent:
            query_parts.append("persistent = 0")
        query = "WHERE " + " AND ".join(query_parts) if query_parts else None
        await self.database.delete(DB_TABLE_CACHE, query=query)
        self.logger.info("Clearing database DONE")

    async def auto_cleanup(self) -> None:
        """Run scheduled auto cleanup task."""
        assert self.database is not None
        self.logger.debug("Running automatic cleanup...")
        update_current_task_progress_text("Removing expired cache records")
        cur_timestamp = int(time.time())
        # remove expired entries; allow_expired_cache entries are kept as stale-while-revalidate
        # fallback, but only until they are expired beyond SWR_FALLBACK_MAX_AGE - past that their
        # key is clearly no longer requested and the row would otherwise live forever
        swr_cutoff = cur_timestamp - SWR_FALLBACK_MAX_AGE
        cursor = await self.database.execute(
            f"DELETE FROM {DB_TABLE_CACHE} WHERE "
            "(expires < :timestamp AND allow_expired_cache = 0) "
            "OR (expires < :swr_cutoff AND allow_expired_cache = 1)",
            {"timestamp": cur_timestamp, "swr_cutoff": swr_cutoff},
        )
        await self.database.commit()
        cleaned_records = cursor.rowcount
        update_current_task_progress_text(f"Cleaned up {cleaned_records} expired cache record(s)")
        self.logger.debug("Automatic cleanup finished (cleaned up %s records)", cleaned_records)

    @asynccontextmanager
    async def handle_refresh(self, bypass: bool) -> AsyncGenerator[None]:
        """Handle the cache bypass."""
        try:
            token = BYPASS_CACHE.set(bypass)
            yield None
        finally:
            BYPASS_CACHE.reset(token)

    async def _check_oversized_cache(self) -> None:
        """Warn if the cache database exceeds the recommended max size."""
        db_size_mb = await self._get_cache_db_size_mb()
        if db_size_mb > MAX_CACHE_DB_SIZE_MB:
            self.logger.warning(
                "Cache database size %.2f MB exceeds recommended maximum of %d MB",
                db_size_mb,
                MAX_CACHE_DB_SIZE_MB,
            )

    def _deserialize_rows(
        self, rows: list[Mapping[str, Any]], provider: str, category: int
    ) -> dict[str, Any]:
        """
        JSON-deserialize a batch of raw cache rows synchronously, skipping unparsable ones.

        :param rows: Raw ``key``/``data`` rows selected from the cache table.
        :param provider: Provider id the rows were selected for, used only for error logging.
        :param category: Category the rows were selected for, used only for error logging.
        """
        result: dict[str, Any] = {}
        for row in rows:
            try:
                result[row["key"]] = json_loads(row["data"])
            except ValueError as exc:
                LOGGER.error(
                    "Error parsing cache data for %s/%s/%s: %s",
                    provider,
                    category,
                    row["key"],
                    str(exc),
                    exc_info=exc if self.logger.isEnabledFor(10) else None,
                )
        return result

    async def _get_cache_db_size_mb(self) -> float:
        """Return the on-disk size of the cache database (in MB)."""
        db_path = os.path.join(self.mass.cache_path, "cache.db")
        # also include the write ahead log and shared memory db files
        db_files = [db_path + suffix for suffix in ("", "-wal", "-shm")]

        def _get_db_size() -> float:
            total = 0
            for path in db_files:
                if Path(path).exists():
                    total += Path(path).stat().st_size
            return total / (1024 * 1024)

        return await asyncio.to_thread(_get_db_size)

    async def _setup_database(self) -> None:
        """Initialize database."""
        await self._check_oversized_cache()
        db_path = os.path.join(self.mass.cache_path, "cache.db")
        self.database = DatabaseConnection(db_path)
        await self.database.setup()

        # always create db tables if they don't exist to prevent errors trying to access them later
        await self.__create_database_tables()

        try:
            if db_row := await self.database.get_row(DB_TABLE_SETTINGS, {"key": "version"}):
                prev_version = int(db_row["value"])
            else:
                prev_version = 0
        except KeyError, ValueError:
            prev_version = 0

        if prev_version not in (0, DB_SCHEMA_VERSION):
            LOGGER.warning(
                "Performing database migration from %s to %s",
                prev_version,
                DB_SCHEMA_VERSION,
            )
            try:
                await self.__migrate_database(prev_version)
            except Exception as err:  # noqa: BLE001 - a failed migration resets the cache instead of stopping startup
                LOGGER.warning("Cache database migration failed: %s, resetting cache", err)
                await self.database.execute(f"DROP TABLE IF EXISTS {DB_TABLE_CACHE}")
                await self.__create_database_tables()

        # store current schema version
        await self.database.insert_or_replace(
            DB_TABLE_SETTINGS,
            {"key": "version", "value": str(DB_SCHEMA_VERSION), "type": "str"},
        )
        await self.__create_database_indexes()

        # Skip the full rebuild unless a meaningful share of the file can be reclaimed.
        try:
            reclaimable_ratio = await self.database.get_reclaimable_ratio()
            if reclaimable_ratio < VACUUM_MIN_RECLAIM_RATIO:
                self.logger.debug(
                    "Skipping database compaction (only %.1f%% reclaimable)",
                    reclaimable_ratio * 100,
                )
            else:
                self.logger.debug(
                    "Compacting database (%.1f%% reclaimable)...", reclaimable_ratio * 100
                )
                await self.database.vacuum()
                self.logger.debug("Compacting database done")
        except sqlite3.Error as err:
            self.logger.warning("Database vacuum failed: %s", str(err))

    async def __create_database_tables(self) -> None:
        """Create database table(s)."""
        assert self.database is not None
        await self.database.execute(
            f"""CREATE TABLE IF NOT EXISTS {DB_TABLE_SETTINGS}(
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    type TEXT
                );"""
        )
        await self.database.execute(
            f"""CREATE TABLE IF NOT EXISTS {DB_TABLE_CACHE}(
                    [id] INTEGER PRIMARY KEY AUTOINCREMENT,
                    [category] INTEGER NOT NULL DEFAULT 0,
                    [key] TEXT NOT NULL,
                    [provider] TEXT NOT NULL,
                    [expires] INTEGER NOT NULL,
                    [data] TEXT NULL,
                    [checksum] TEXT NULL,
                    [persistent] INTEGER NOT NULL DEFAULT 0,
                    [allow_expired_cache] INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(category, key, provider)
                    )"""
        )

        await self.database.commit()

    async def __create_database_indexes(self) -> None:
        """Create database indexes."""
        assert self.database is not None
        # The UNIQUE(category, key, provider) constraint already provides an index that serves
        # every point lookup (get() matches exactly those three columns) and any delete that
        # includes the category. The only access pattern its column order cannot serve is a
        # delete that filters by (key, provider) without a category, so that is the single
        # secondary index kept here.
        await self.database.execute(
            f"CREATE INDEX IF NOT EXISTS {DB_TABLE_CACHE}_key_provider_idx "
            f"ON {DB_TABLE_CACHE}(key,provider);"
        )
        await self.database.commit()

    async def __migrate_database(self, prev_version: int) -> None:
        """Perform a database migration."""
        assert self.database is not None
        if prev_version <= 6:
            # clear spotify cache entries to fix bloated cache from playlist pagination bug
            await self.database.delete(DB_TABLE_CACHE, query="WHERE provider LIKE '%spotify%'")
        if prev_version <= 7:
            await self.database.execute(
                f"ALTER TABLE {DB_TABLE_CACHE} "
                "ADD COLUMN allow_expired_cache INTEGER NOT NULL DEFAULT 0"
            )
        if prev_version <= 8:
            # drop the redundant secondary indexes: they either duplicate the
            # UNIQUE(category, key, provider) autoindex or are a left-prefix of it, so the
            # autoindex already serves their lookups. The (key, provider) index is (re)created
            # by __create_database_indexes and intentionally kept.
            for index_name in (
                "category_idx",
                "key_idx",
                "provider_idx",
                "category_key_idx",
                "category_provider_idx",
                "category_key_provider_idx",
            ):
                await self.database.execute(f"DROP INDEX IF EXISTS {DB_TABLE_CACHE}_{index_name}")
        await self.database.commit()

    def __schedule_cleanup_task(self) -> None:
        """Schedule the cleanup task."""
        self.mass.create_task(self.auto_cleanup())
        # reschedule self
        self.mass.loop.call_later(3600, self.__schedule_cleanup_task)


Param = ParamSpec("Param")
RetType = TypeVar("RetType")


ProviderT = TypeVar("ProviderT", bound="Provider | CoreController")
P = ParamSpec("P")
R = TypeVar("R")


def use_cache(
    expiration: int = DEFAULT_CACHE_EXPIRATION,
    category: int = 0,
    persistent: bool = False,
    cache_checksum: str | None = None,
    allow_bypass: bool = True,
) -> Callable[
    [Callable[Concatenate[ProviderT, P], Awaitable[R]]],
    Callable[Concatenate[ProviderT, P], Coroutine[Any, Any, R]],
]:
    """Return decorator that can be used to cache a method's result."""

    def _decorator(
        func: Callable[Concatenate[ProviderT, P], Awaitable[R]],
    ) -> Callable[Concatenate[ProviderT, P], Coroutine[Any, Any, R]]:
        @functools.wraps(func)
        async def wrapper(self: ProviderT, *args: P.args, **kwargs: P.kwargs) -> R:
            cache = self.mass.cache
            provider_id = getattr(self, "instance_id", self.domain)

            # create a cache key dynamically based on the (remaining) args/kwargs
            cache_key_parts = [func.__name__, *args]
            for key in sorted(kwargs.keys()):
                cache_key_parts.append(f"{key}{kwargs[key]}")
            cache_key = ".".join(map(str, cache_key_parts))
            # try to retrieve data from the cache
            cachedata = await cache.get(
                cache_key,
                provider=provider_id,
                checksum=cache_checksum,
                category=category,
                allow_bypass=allow_bypass,
            )
            if cachedata is not None:
                type_hints = get_type_hints(func)
                return cast("R", parse_value(func.__name__, cachedata, type_hints["return"]))
            # get data from method/provider
            result = await func(self, *args, **kwargs)
            # store result in cache (but don't await)
            self.mass.create_task(
                cache.set(
                    key=cache_key,
                    data=result,
                    expiration=expiration,
                    provider=provider_id,
                    category=category,
                    checksum=cache_checksum,
                    persistent=persistent,
                )
            )
            return result

        return wrapper

    return _decorator


class MemoryCache(MutableMapping[str, Any]):
    """Simple limited in-memory cache implementation."""

    def __init__(self, maxlen: int) -> None:
        """Initialize."""
        self._maxlen = maxlen
        self.d: OrderedDict[str, Any] = OrderedDict()

    @property
    def maxlen(self) -> int:
        """Return max length."""
        return self._maxlen

    def get(self, key: str, default: Any = None) -> Any:
        """Return item or default."""
        return self.d.get(key, default)

    def pop(self, key: str, default: Any = None) -> Any:
        """Pop item from collection."""
        return self.d.pop(key, default)

    def __getitem__(self, key: str) -> Any:
        """Get item."""
        self.d.move_to_end(key)
        return self.d[key]

    def __setitem__(self, key: str, value: Any) -> None:
        """Set item."""
        if key in self.d:
            self.d.move_to_end(key)
        elif len(self.d) == self.maxlen:
            self.d.popitem(last=False)
        self.d[key] = value

    def __delitem__(self, key: str) -> None:
        """Delete item."""
        del self.d[key]

    def __iter__(self) -> Iterator[str]:
        """Iterate items."""
        return self.d.__iter__()

    def __len__(self) -> int:
        """Return length."""
        return len(self.d)

    def clear(self) -> None:
        """Clear cache."""
        self.d.clear()
