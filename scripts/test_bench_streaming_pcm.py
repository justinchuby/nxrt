"""Streaming PCM measurements over actual HTTP/1.1 wire framing."""

import http.client
import io
import unittest
from unittest.mock import Mock, patch

from bench_streaming_pcm import measure, measure_wav, paired, pcm_format

PCM = "audio/pcm;rate=4;channels=2;encoding=signed-int;bits=16"


def response(*chunks, length=None, status=200, mime=PCM):
    wire = f"HTTP/1.1 {status} Response\r\nContent-Type: {mime}\r\n".encode()
    if length is None:
        wire += b"Transfer-Encoding: chunked\r\n\r\n"
        for chunk in chunks:
            wire += f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n"
        wire += b"0\r\n\r\n"
    else:
        wire += f"Content-Length: {length}\r\n\r\n".encode() + b"".join(chunks)
    sock = Mock()
    sock.makefile.return_value = io.BytesIO(wire)
    result = http.client.HTTPResponse(sock)
    result.begin()
    return result


class StreamingMeasurement(unittest.TestCase):
    def test_fragmented_frames_and_multiple_stalls(self):
        # Frames arrive at 1, 1.75, 2 and 2.5 seconds. Playback stalls
        # for 0.5s before the second frame and 0.25s before the fourth.
        chunks = (b"a", b"bcd", b"efghi", b"jkl", b"mnop")
        clock = iter([0.1, 0.5, 1, 1.75, 2, 2.5, 2.75]).__next__
        with response(*chunks) as stream:
            stats = measure(stream, 0, 4, io.BytesIO(b"".join(chunks)), clock)
        self.assertEqual(stats["first_frame_s"], 1)
        self.assertEqual(stats["headers_s"], 0.1)
        self.assertEqual(stats["playback_stall_s"], 0.75)
        self.assertEqual(stats["max_frame_gap_s"], 0.75)
        self.assertEqual(stats["real_time_factor"], 2.75)
        self.assertTrue(stats["reference_checked"])

    def test_buffer_absorbs_gap_and_end_marker_does_not_count_as_stall(self):
        with response(bytes(16), bytes(4)) as stream:
            stats = measure(stream, 1, clock=iter([1, 1.25, 2, 5]).__next__)
        self.assertEqual(stats["audio_s"], 1.25)
        self.assertEqual(stats["playback_stall_s"], 0)
        self.assertEqual(stats["completion_s"], 4)

    def test_reject_short_or_mismatched_audio(self):
        for stream, message, frames, ref in [
            (response(status=400), "HTTP 400", None, None),
            (response(), "whole PCM frames", None, None),
            (response(bytes(5)), "whole PCM frames", None, None),
            (response(bytes(4), length=8), "truncated", None, None),
            (response(bytes(4)), "expected 2 PCM", 2, None),
            (response(bytes(4)), "differs", None, io.BytesIO(b"abcd")),
            (response(bytes(4)), "more audio", None, io.BytesIO(bytes(8))),
        ]:
            with (
                self.subTest(message=message),
                stream,
                self.assertRaisesRegex(ValueError, message),
            ):
                measure(stream, 0, frames, ref)

    def test_format_is_read_from_response(self):
        header = "audio/pcm;channels=1;rate=22050;bits=32;encoding=float"
        self.assertEqual(pcm_format(header), (22050, 1, 32))
        for invalid in [
            None,
            "audio/wav",
            "audio/pcm",
            PCM + ";rate=5",
            PCM.replace("=4", "=0"),
        ]:
            with self.subTest(header=invalid), self.assertRaises(ValueError):
                pcm_format(invalid)


class PairedMeasurement(unittest.TestCase):
    def test_both_submission_orders_and_actual_elapsed_time(self):
        for offset, pcm_start, wav_start, total in [
            (60, 4.125, 4, 2.125),
            (-60, 4, 4.375, 2.125),
            (0, 4, 4, 2),
        ]:
            with self.subTest(offset=offset):
                self.check_pair(offset, pcm_start, wav_start, total)

    def check_pair(self, offset, pcm_start, wav_start, total):
        def post(url, body, reader, barrier, delay):
            barrier.wait(timeout=2)
            if body == b"pcm":
                self.assertEqual(delay, max(offset, 0) / 1000)
                return pcm_start, {"completion_s": 2}
            self.assertEqual(delay, max(-offset, 0) / 1000)
            return wav_start, {"completion_s": 1.75}

        with patch("bench_streaming_pcm.post", post):
            stats = paired("url", b"pcm", None, b"wav", None, offset)
            self.assertEqual(stats["pair_completion_s"], total)
            self.assertEqual(stats["pcm_offset_s"], pcm_start - wav_start)
            self.assertEqual(stats["wav"]["completion_s"], 1.75)

    def test_wav_reference_across_read_boundaries(self):
        body = bytes(65537)
        with response(body, mime="audio/wav", length=len(body)) as stream:
            stats = measure_wav(stream, 0, io.BytesIO(body))
        self.assertEqual(stats["bytes"], len(body))
        self.assertTrue(stats["reference_checked"])

    def test_wav_failures_invalidate_pair(self):
        for stream, message in [
            (response(status=503), "HTTP 503"),
            (response(bytes(4)), "expected audio/wav"),
            (response(mime="audio/wav"), "empty"),
            (response(bytes(4), length=5, mime="audio/wav"), "truncated"),
            (response(b"oops", mime="audio/wav"), "differs"),
            (response(bytes(2), mime="audio/wav"), "more data"),
        ]:
            with (
                self.subTest(message=message),
                stream,
                self.assertRaisesRegex(ValueError, message),
            ):
                measure_wav(stream, 0, io.BytesIO(bytes(4)))
