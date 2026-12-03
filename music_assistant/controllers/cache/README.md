# Cache Controller

This package provides a centralized caching layer backed by SQLite. All data stored in the cache goes through JSON serialization, ensuring consistent behavior regardless of when or how the data is retrieved.

## Responsibilities

- Store and retrieve JSON-serializable data with key/provider/category namespacing.
- Enforce data integrity: everything is stored as JSON, and a value that cannot be serialized raises `TypeError` in `set()`. A `use_cache` method stores its result in a background task, so there the failure is logged and the caller still gets its result.
- Support expiration, checksums, and persistent entries that survive cache clears.
- Provide a `base_class` parameter on `get()` to automatically reconstruct model objects from cached dicts using `from_dict()`.
- Provide a `use_cache` decorator for transparently caching provider/controller method results with automatic serialization and deserialization based on type annotations.
- Run scheduled cleanup of expired entries.
- Detect and reset oversized cache databases on startup.

## Package Layout

- `controller.py`: main `CacheController` with get/set/delete/clear operations and database lifecycle.
- `constants.py`: shared constants (`DEFAULT_CACHE_EXPIRATION`, `MAX_CACHE_DB_SIZE_MB`, `SWR_FALLBACK_MAX_AGE`, `DB_SCHEMA_VERSION`) and the `BYPASS_CACHE` context variable.
- `helpers.py`: the `use_cache` decorator for provider/controller methods, and `forget_cached` to drop what it keeps of a method.

## Design Notes

- There is no in-memory cache layer. SQLite with WAL mode, mmap (30GB), a 64MB page cache, and `synchronous=normal` provides fast enough reads for all hot paths. This eliminates the inconsistency where an in-memory cache would return Python objects while the database returned deserialized dicts.
- All data passes through `json_dumps` on write and `json_loads` on read. A caller of `set()` passes plain data, so a model object goes in as `.to_dict()`. The result of a `use_cache` method may hold model objects, which are serialized for it (see `get_serializable_value` and `_json_default` in `music_assistant/helpers/json.py`). On the way out, the `base_class` parameter of `cache.get()` and of `use_cache` rebuilds the objects with `from_dict()`; a `use_cache` method without it is rebuilt from its return annotation.
- Cache entries are namespaced by `(category, provider, key)`. The `category` is an integer, `provider` and `key` are strings.
- Entries with `persistent=True` survive calls to `clear()` unless `include_persistent=True` is passed.
- The `BYPASS_CACHE` context variable, managed through `handle_refresh()`, forces cache misses for the duration of a context — useful for refresh operations.
- A daily cleanup task removes expired entries. Oversized databases (>2GB) are removed entirely on startup.
