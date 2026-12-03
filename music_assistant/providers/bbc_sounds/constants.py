"""Constants for BBC Sounds provider."""

from enum import StrEnum, auto


class Constants:
    """Constants used across the BBC Sounds provider."""

    # This is the image id that is shown when there's no track image
    BLANK_IMAGE_NAME: str = "p0bqcdzf"
    TRACK_DURATION_THRESHOLD: int = 300  # 5 minutes
    NOW_PLAYING_REFRESH_TIME: int = 3
    LISTEN_BACK_REFRESH_TIME: int = 3
    CONF_INTRO: str = "intro"
    DEFAULT_EXPIRATION = 60 * 60 * 24 * 30  # 30 days
    SHORT_EXPIRATION = 60 * 60 * 3  # 3 hours
    DYNAMIC_EXPIRATION = 60  # 1 minute
    ARTWORK_TIMEOUT = 15
