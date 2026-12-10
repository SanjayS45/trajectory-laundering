"""Recover the wrist images used in the UMI006 bottle comparisons from ordered MCAP chunks."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import av
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from mcap.reader import make_reader
from PIL import Image

FIRST_POSE_NS = 1795288293070772240
HERE = Path(__file__).resolve().parent
TOPICS = {f"/{hand}/camera/video": hand for hand in ("left", "right")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chunks", type=Path, nargs="+", help="MCAP files in recording order")
    parser.add_argument("--setdown", action="store_true", help="Export the 26–35 s set-down view at source resolution")
    parser.add_argument("--out", type=Path, help="Override the frame cache directory")
    args = parser.parse_args()
    start, end = (26, 35) if args.setdown else (5, 32)
    out = args.out or (HERE.parent / "setdown-review" if args.setdown else HERE)
    out.mkdir(parents=True, exist_ok=True)
    pool = descriptor_pool.DescriptorPool()
    types = {}
    decoders = {}
    index = {hand: {} for hand in TOPICS.values()}

    def save_frames(hand, frames):
        for frame in frames:
            timestamp = frame.pts
            if timestamp is None or not start <= (timestamp - FIRST_POSE_NS) / 1e9 <= end:
                continue
            name = f"{hand}-{timestamp}.jpg"
            image = frame.to_image()
            if not args.setdown:
                image = image.resize((640, 480), Image.Resampling.LANCZOS)
            image.save(out / name, quality=94 if args.setdown else 87)
            index[hand][timestamp] = name

    for path in args.chunks:
        with path.open("rb") as stream:
            for schema, channel, message in make_reader(stream).iter_messages(
                topics=list(TOPICS), log_time_order=False
            ):
                hand = TOPICS[channel.topic]
                if schema.name not in types:
                    for desc in descriptor_pb2.FileDescriptorSet.FromString(schema.data).file:
                        try:
                            pool.FindFileByName(desc.name)
                        except KeyError:
                            pool.Add(desc)
                    types[schema.name] = message_factory.GetMessageClass(pool.FindMessageTypeByName(schema.name))
                if hand not in decoders:
                    decoder = av.CodecContext.create("hevc", "r")
                    decoder.thread_count = 2
                    decoders[hand] = decoder
                packet = av.Packet(types[schema.name].FromString(message.data).data)
                packet.pts = message.log_time
                packet.time_base = Fraction(1, 10**9)
                try:
                    frames = decoders[hand].decode(packet)
                except av.error.InvalidDataError:
                    continue
                save_frames(hand, frames)
    for hand, decoder in decoders.items():
        save_frames(hand, decoder.decode(None))
    frames = {hand: sorted(values.items()) for hand, values in index.items()}
    for hand, values in frames.items():
        if not values or values[0][0] > FIRST_POSE_NS + (start + 0.1) * 1e9 or values[-1][0] < FIRST_POSE_NS + (end - 0.1) * 1e9:
            parser.error(f"{hand} wrist footage does not span {start}–{end} s; check the session and chunk order")
    (out / "frames.json").write_text(json.dumps(frames))
    print(f"Wrote {len(frames['left'])} left and {len(frames['right'])} right frames in {out}")


if __name__ == "__main__":
    main()
