#!/usr/bin/env python3
"""Measure streaming speech playback alone or alongside a buffered WAV request."""

import argparse
import http.client
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from email.message import Message
from pathlib import Path
from threading import Barrier
from urllib.parse import urlsplit


def pcm_format(content_type):
    header = Message()
    header["Content-Type"] = content_type or ""
    if header.get_content_type() != "audio/pcm":
        raise ValueError(
            f"expected audio/pcm with stream=true, received {content_type!r}"
        )
    params = header.get_params()[1:]
    fields = dict(params)
    try:
        rate, channels = int(fields["rate"]), int(fields["channels"])
        encoding, bits = fields["encoding"], int(fields["bits"])
        if len(params) != len(fields) or min(rate, channels) <= 0:
            raise ValueError
        if (encoding, bits) not in {("signed-int", 16), ("float", 32)}:
            raise ValueError
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(
            f"invalid PCM format {content_type!r}, expected positive rate and channels "
            "with signed-int/16 or float/32"
        ) from exc
    return rate, channels, bits


def measure(
    response, start, expected_frames=None, reference=None, clock=time.monotonic
):
    headers = clock() - start
    if response.status != 200:
        raise ValueError(f"speech HTTP {response.status}: {response.read(512)!r}")
    rate, channels, bits = pcm_format(response.getheader("Content-Type"))
    frame_bytes = channels * (bits // 8)
    received = frames = 0
    first = previous = None
    max_gap = stall = 0.0
    while True:
        # read1 returns available bytes without waiting for a full block.
        block = response.read1(64 * 1024)
        elapsed = clock() - start
        if not block:
            break
        if reference is not None and reference.read(len(block)) != block:
            raise ValueError(f"PCM differs from reference in block at byte {received}")
        received += len(block)
        complete = received // frame_bytes
        if complete == frames:
            continue
        if first is None:
            first = elapsed
        else:
            max_gap = max(max_gap, elapsed - previous)
            # Playback ends at first + prior audio duration + prior stalls.
            # Only a new maximum lateness increases total starvation.
            stall = max(stall, elapsed - first - frames / rate)
        previous = elapsed
        frames = complete
    if response.length:
        raise ValueError(f"truncated HTTP response, missing {response.length} bytes")
    if first is None or received % frame_bytes:
        raise ValueError(
            f"expected whole PCM frames of {frame_bytes} bytes, got {received} bytes"
        )
    if expected_frames is not None and expected_frames != frames:
        raise ValueError(f"expected {expected_frames} PCM frames, received {frames}")
    if reference is not None and reference.read(1):
        raise ValueError(f"reference contains more audio after {frames} PCM frames")
    duration = frames / rate
    return {
        "rate_hz": rate,
        "channels": channels,
        "bits": bits,
        "frames": frames,
        "audio_s": duration,
        "headers_s": headers,
        "first_frame_s": first,
        "completion_s": elapsed,
        "real_time_factor": elapsed / duration,
        "max_frame_gap_s": max_gap,
        "playback_stall_s": stall,
        "reference_checked": reference is not None,
    }


def measure_wav(response, start, reference):
    if response.status != 200:
        raise ValueError(f"WAV HTTP {response.status}: {response.read(512)!r}")
    mime = response.getheader("Content-Type", "")
    if mime.split(";")[0].strip().lower() != "audio/wav":
        raise ValueError(f"expected audio/wav, received {mime!r}")
    received = 0
    while block := response.read(64 * 1024):
        if reference is not None and reference.read(len(block)) != block:
            raise ValueError(f"WAV differs from reference in block at byte {received}")
        received += len(block)
    elapsed = time.monotonic() - start
    if response.length or not received:
        raise ValueError(f"empty or truncated WAV response after {received} bytes")
    if reference is not None and reference.read(1):
        raise ValueError(f"reference contains more data after {received} WAV bytes")
    return {
        "bytes": received,
        "completion_s": elapsed,
        "reference_checked": reference is not None,
    }


def post(url, body, read_response, barrier=None, delay=0):
    if barrier is not None:
        barrier.wait()
    client = (
        http.client.HTTPSConnection
        if url.scheme == "https"
        else http.client.HTTPConnection
    )
    connection = client(url.hostname, url.port, timeout=600)
    try:
        if delay:
            time.sleep(delay)
        start = time.monotonic()
        connection.request(
            "POST",
            url.path + ("?" + url.query if url.query else ""),
            body,
            {"Content-Type": "application/json"},
        )
        with connection.getresponse() as response:
            return start, read_response(response, start)
    finally:
        connection.close()


def paired(url, pcm_body, read_pcm, wav_body, read_wav, offset_ms):
    barrier = Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        wav = pool.submit(
            post, url, wav_body, read_wav, barrier, max(-offset_ms, 0) / 1000
        )
        pcm_start, pcm = post(
            url, pcm_body, read_pcm, barrier, max(offset_ms, 0) / 1000
        )
        wav_start, buffered = wav.result()
    end = max(pcm_start + pcm["completion_s"], wav_start + buffered["completion_s"])
    return {
        "pcm": pcm,
        "wav": buffered,
        "pcm_offset_s": pcm_start - wav_start,
        "pair_completion_s": end - min(pcm_start, wav_start),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "url", help="full HTTP(S) speech endpoint, supply request JSON on stdin"
    )
    parser.add_argument(
        "--expected-frames", type=int, help="expected sample frames per channel"
    )
    parser.add_argument(
        "--reference", type=Path, help="compare against raw interleaved PCM"
    )
    parser.add_argument(
        "--wav-request", type=Path, help="also send a buffered WAV request from JSON"
    )
    parser.add_argument("--wav-reference", type=Path, help="compare the full WAV file")
    parser.add_argument(
        "--pcm-offset-ms", type=int, help="positive starts PCM later, negative earlier"
    )
    args = parser.parse_args()
    if not args.wav_request and (args.wav_reference or args.pcm_offset_ms is not None):
        parser.error("--wav-reference and --pcm-offset-ms require --wav-request")
    url = urlsplit(args.url)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username
        or url.fragment
    ):
        parser.error("supply an HTTP(S) URL without credentials or fragment")
    payload = json.load(sys.stdin)
    if (
        not isinstance(payload, dict)
        or payload.get("stream") is not True
        or payload.get("response_format") != "pcm"
    ):
        parser.error(
            'request JSON must include "stream":true and "response_format":"pcm"'
        )
    body = json.dumps(payload).encode()
    with ExitStack() as files:
        ref = files.enter_context(args.reference.open("rb")) if args.reference else None

        def read_pcm(response, start):
            return measure(response, start, args.expected_frames, ref)

        if args.wav_request:
            wav = json.loads(args.wav_request.read_text(encoding="utf-8"))
            if (
                not isinstance(wav, dict)
                or wav.get("stream", False) is not False
                or wav.get("response_format") != "wav"
            ):
                parser.error(
                    '--wav-request must specify "response_format":"wav" without streaming'
                )
            wav_ref = (
                files.enter_context(args.wav_reference.open("rb"))
                if args.wav_reference
                else None
            )

            def read_wav(response, start):
                return measure_wav(response, start, wav_ref)

            result = paired(
                url,
                body,
                read_pcm,
                json.dumps(wav).encode(),
                read_wav,
                args.pcm_offset_ms or 0,
            )
        else:
            _, result = post(url, body, read_pcm)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, http.client.HTTPException) as exc:
        sys.exit(f"streaming PCM measurement failed: {exc}")
