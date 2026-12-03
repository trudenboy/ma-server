"""Smart Fades Mixer - Mixes audio tracks using smart fades."""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncGenerator
from contextlib import aclosing, suppress
from typing import TYPE_CHECKING, cast

from music_assistant_models.enums import CrossfadeMode

from music_assistant.controllers.streams.audio_analysis import SMART_FADES_ANALYSIS_DOMAIN
from music_assistant.controllers.streams.smart_fades.fades import (
    SmartCrossFade,
    SmartFade,
    SmartFadeNotApplicable,
    StandardCrossFade,
    VoiceOverFade,
)
from music_assistant.helpers.audio import align_audio_to_frame_boundary, strip_silence
from music_assistant.models.smart_fades import (
    SmartFadesAnalysis,
    SmartFadesAnalysisFragment,
    SmartFadesMode,
)

if TYPE_CHECKING:
    from music_assistant_models.media_items import AudioFormat
    from music_assistant_models.streamdetails import StreamDetails

    from music_assistant.controllers.streams.controller import StreamsController

# marks the end of the mix stream on the pump queue (a chunk is always bytes)
_MIX_DONE = object()


class SmartFadesMixer:
    """Smart fades mixer class that mixes tracks based on analysis data."""

    def __init__(self, streams: StreamsController) -> None:
        """Initialize smart fades mixer."""
        self.streams = streams
        self.logger = streams.logger.getChild("smart_fades_mixer")

    async def build(
        self,
        fade_in_part: bytes | AsyncGenerator[bytes, None],
        fade_out_part: bytes,
        fade_in_streamdetails: StreamDetails,
        fade_out_streamdetails: StreamDetails,
        pcm_format: AudioFormat,
        standard_crossfade_duration: int = 10,
        mode: SmartFadesMode = SmartFadesMode.SMART_CROSSFADE,
    ) -> AsyncGenerator[bytes, None]:
        """
        Apply crossfade, yielding mixed PCM audio chunks as they become available.

        :param fade_in_part: Raw PCM bytes or async generator for the incoming track's head.
        :param fade_out_part: Raw PCM bytes for the outgoing track's tail.
        :param fade_in_streamdetails: Stream details for the incoming track.
        :param fade_out_streamdetails: Stream details for the outgoing track.
        :param pcm_format: Audio format of both input parts and the output.
        :param standard_crossfade_duration: Duration in seconds for standard crossfade fallback.
        :param mode: Smart fades mode to use.
        """
        if mode == SmartFadesMode.DISABLED:
            # No crossfade, just concatenate
            # Note that this should not happen since we check this before calling mix()
            # but just to be sure...
            fade_in_bytes = await self._ensure_bytes(fade_in_part)
            yield fade_out_part + fade_in_bytes
            return

        if mode == SmartFadesMode.STANDARD_CROSSFADE:
            # strip silence from end of outgoing track (common in song outros)
            fade_out_part = await strip_silence(
                fade_out_part,
                pcm_format=pcm_format,
            )
            # Ensure frame alignment after silence stripping
            fade_out_part = align_audio_to_frame_boundary(fade_out_part, pcm_format)
            # strip silence from begin of audio of fade_in_part
            fade_in_part = await strip_silence(
                fade_in_part,
                pcm_format=pcm_format,
                reverse=False,
            )
            # Ensure frame alignment after silence stripping
            fade_in_part = align_audio_to_frame_boundary(fade_in_part, pcm_format)
            smart_fade: SmartFade = StandardCrossFade(
                logger=self.logger,
                crossfade_duration=standard_crossfade_duration,
            )
            async for chunk in smart_fade.apply(
                fade_out_part,
                fade_in_part,
                pcm_format,
            ):
                yield chunk
            return

        # Attempt smart crossfade with analysis data
        fade_out_analysis: SmartFadesAnalysis | None
        if stored_analysis := await self.streams.mass.music.get_smart_fades_analysis(
            fade_out_streamdetails.item_id,
            fade_out_streamdetails.provider,
            priority=(SMART_FADES_ANALYSIS_DOMAIN,),
        )
        fade_in_analysis: (
            AudioAnalysisData | None
        ) = await self.streams.audio_analysis.get_audio_analysis(
            fade_in_streamdetails.item_id,
            fade_in_streamdetails.provider,
            SmartFadesAnalysisFragment.INTRO,
        ):
            fade_in_analysis = stored_analysis
        else:
            # analysis not cached, need full bytes for beat analysis
            fade_in_part = await self._ensure_bytes(fade_in_part)
            fade_in_analysis = await self.streams.mass.streams.smart_fades_analyzer.analyze(
                fade_in_streamdetails.item_id,
                fade_in_streamdetails.provider,
                SmartFadesAnalysisFragment.INTRO,
                fade_in_part,
                pcm_format,
            )
        if (
            fade_out_analysis
            and fade_in_analysis
            and fade_out_analysis.bpm
            and fade_in_analysis.bpm
            and fade_out_analysis.beats is not None
            and fade_in_analysis.beats is not None
        ):
            try:
                smart_fade = SmartCrossFade(
                    logger=self.logger,
                    fade_out_analysis=fade_out_analysis,
                    fade_in_analysis=fade_in_analysis,
                )
                got_chunks = False
                async for chunk in smart_fade.apply(
                    fade_out_part,
                    fade_in_part,
                    pcm_format,
                ):
                    got_chunks = True
                    yield chunk
                return
            except Exception as e:
                if got_chunks:
                    # partial output already yielded, can't fall back safely
                    raise
                self.logger.warning(
                    "Smart crossfade failed: %s, falling back to standard crossfade", e
                )

        # Always fallback to Standard Crossfade in case something goes wrong
        # StandardCrossFade needs full bytes for slicing
        fade_in_bytes = await self._ensure_bytes(fade_in_part)
        smart_fade = StandardCrossFade(
            logger=self.logger,
            crossfade_duration=standard_crossfade_duration,
        )
        async for chunk in smart_fade.apply(
            fade_out_part,
            fade_in_bytes,
            pcm_format,
        ):
            yield chunk

    @staticmethod
    async def _ensure_bytes(
        data: bytes | AsyncGenerator[bytes, None],
    ) -> bytes:
        """Consume an async generator into bytes, or return bytes as-is."""
        if isinstance(data, bytes):
            return data
        buf = bytearray()
        async for chunk in data:
            buf.extend(chunk)
        return bytes(buf)
