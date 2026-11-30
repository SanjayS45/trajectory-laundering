"""Screen UMI audio for bottle-task candidates. Ambiguous narration stays in the inventory."""

import argparse
import csv
import re
import tempfile
import wave
from pathlib import Path

import numpy as np
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from mcap.reader import make_reader

from filter_recordings import discover


def microphone(path, wav_path, *, stop_after=None):
    packets = []
    with path.open("rb") as source:
        message_type = None
        for schema, _, message in make_reader(source, validate_crcs=True).iter_messages(
            topics=["/audio/mic"]
        ):
            if stop_after is not None and packets and (
                message.log_time - packets[0][0] >= stop_after * 1e9
            ):
                break
            if message_type is None:
                pool = descriptor_pool.DescriptorPool()
                for descriptor in descriptor_pb2.FileDescriptorSet.FromString(
                    schema.data
                ).file:
                    pool.Add(descriptor)
                message_type = message_factory.GetMessageClass(
                    pool.FindMessageTypeByName(schema.name)
                )
            audio = message_type.FromString(message.data)
            if (audio.format, audio.sample_rate, audio.number_of_channels) != (
                "pcm-s16",
                48000,
                1,
            ):
                raise ValueError("Unsupported microphone format")
            data = np.frombuffer(audio.data, dtype="<i2")
            if stop_after is not None:
                origin = packets[0][0] if packets else message.log_time
                remaining = round((stop_after - (message.log_time-origin)/1e9)*48000)
                data = data[:max(0, remaining)]
            packets.append((message.log_time, data))
    if not packets:
        return False
    origin = packets[0][0]
    positions = [round((stamp - origin) * 48000 / 1e9) for stamp, _ in packets]
    size = max(start + len(data) for start, (_, data) in zip(positions, packets))
    with wave.open(str(wav_path), "wb") as output:
        output.setparams((1, 2, 48000, 0, "NONE", ""))
        # Fill clock gaps with silence and trim overlapping packet prefixes.
        cursor = 0
        for start, (_, data) in zip(positions, packets):
            gap = start - cursor
            if gap > 0:
                if gap > 48000 * 60:
                    raise ValueError("Microphone clock gap exceeds one minute")
                output.writeframesraw(bytes(2 * gap))
            output.writeframesraw(data[max(0, -gap) :].tobytes())
            cursor = max(cursor, start + len(data))
        assert cursor == size
    return True


def task_hint(text):
    # A false negative should lead to footage review, never automatic rejection.
    bottle = re.search(r"\b(bottles?|aquafina)\b", text, re.I)
    cap = re.search(r"\b(caps?|lids?)\b", text, re.I)
    manipulation = re.search(
        r"\b(twist\w*|unscrew\w*|screw\w*|open\w*|clos(?:e|ing)\w*|pick\w*)\b",
        text,
        re.I,
    )
    if (bottle or cap) and manipulation:
        return "bottle_candidate"
    if re.search(r"\b(paper|sheets?|pages?)\b", text, re.I):
        return "other_task_candidate"
    return "unknown"


def screen(paths, model):
    phrases = []
    with tempfile.TemporaryDirectory() as temp:
        for p in paths:
            wav = Path(temp) / "chunk.wav"
            if microphone(p, wav):
                segments, _ = model.transcribe(
                    str(wav),
                    language="en",
                    beam_size=4,
                    condition_on_previous_text=False,
                )
                phrases.extend(s.text.strip() for s in segments)
    transcript = " ".join(phrases)
    return task_hint(transcript), transcript


def screen_opening_first(paths, model, seconds=8):
    """Use the spoken opening first, then listen until there is task evidence."""
    def recognize(wav):
        segments, _ = model.transcribe(str(wav), language="en", beam_size=1,
                                       vad_filter=True, condition_on_previous_text=False)
        return " ".join(seg.text.strip() for seg in segments)

    with tempfile.TemporaryDirectory() as temp:
        wav = Path(temp) / "audio.wav"
        if microphone(paths[0], wav, stop_after=seconds):
            opening = recognize(wav)
            hint = task_hint(opening)
            if hint != "unknown":
                return hint, opening, "opening_audio"
        # Re-read the first chunk so a sentence crossing the cut is still intact.
        phrases = []
        for p in paths:
            if microphone(p, wav):
                phrases.append(recognize(wav))
                transcript = " ".join(phrases).strip()
                hint = task_hint(transcript)
                if hint != "unknown":
                    return hint, transcript, "extended_audio"
        return "unknown", " ".join(phrases).strip(), "extended_audio"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument(
        "--model", required=True, type=Path, help="Local faster-whisper model directory"
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    from faster_whisper import WhisperModel

    sessions = discover(args.inputs)
    model = WhisperModel(
        str(args.model),
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
        local_files_only=True,
    )
    with args.out.open("x", newline="") as output:
        writer = csv.DictWriter(
            output, fieldnames=["session", "chunks", "task_hint", "narration", "error"]
        )
        writer.writeheader()
        for (device, session), chunks in sorted(sessions.items()):
            row = dict(session=f"{device}_{session}", chunks=len(chunks))
            try:
                if any(len(paths) != 1 for paths in chunks.values()):
                    raise ValueError("Multiple files identify the same chunk")
                row["task_hint"], row["narration"] = screen(
                    [chunks[c][0] for c in sorted(chunks)], model
                )
            except Exception as exc:
                row.update(task_hint="unknown", error=f"{type(exc).__name__}: {exc}")
            writer.writerow(row)
            output.flush()


if __name__ == "__main__":
    main()
