"""Generate deterministic multi-room sample danmaku data."""

from pathlib import Path
import random

import pandas as pd


OUTPUT_FILE = Path(__file__).parent / "sample_danmaku.csv"
TOTAL_CHUNKS = 60
CHUNK_SECONDS = 10
ROOMS = ("room_A", "room_B", "room_C")


def format_time(total_seconds: int) -> str:
    """Convert seconds to a HH:MM:SS timestamp."""
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def generate_comment_count(
    chunk_id: int, room_id: str, randomizer: random.Random
) -> int:
    """Create normal traffic, synchronized highlights and single-room noise."""
    if 12 <= chunk_id <= 15:
        ranges = {
            "room_A": (58, 72),
            "room_B": (52, 68),
            "room_C": (48, 64),
        }
        return randomizer.randint(*ranges[room_id])

    if 35 <= chunk_id <= 38:
        ranges = {
            "room_A": (64, 80),
            "room_B": (56, 74),
            "room_C": (52, 70),
        }
        return randomizer.randint(*ranges[room_id])

    # These isolated spikes test that min_active_rooms prevents false positives.
    if room_id == "room_A" and 23 <= chunk_id <= 24:
        return randomizer.randint(62, 76)
    if room_id == "room_C" and chunk_id == 49:
        return randomizer.randint(64, 78)

    room_baselines = {
        "room_A": (4, 11),
        "room_B": (3, 9),
        "room_C": (2, 8),
    }
    return randomizer.randint(*room_baselines[room_id])


def generate_sample_data() -> pd.DataFrame:
    """Build 60 ten-second chunks for each of three simulated rooms."""
    randomizer = random.Random(28473)
    rows = []

    for chunk_id in range(TOTAL_CHUNKS):
        start_seconds = chunk_id * CHUNK_SECONDS
        end_seconds = start_seconds + CHUNK_SECONDS
        for room_id in ROOMS:
            rows.append(
                {
                    "chunk_id": chunk_id,
                    "start_time": format_time(start_seconds),
                    "end_time": format_time(end_seconds),
                    "room_id": room_id,
                    "comment_count": generate_comment_count(
                        chunk_id, room_id, randomizer
                    ),
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    data = generate_sample_data()
    data.to_csv(OUTPUT_FILE, index=False)
    print(
        f"Generated {len(data)} rows for {len(ROOMS)} rooms "
        f"({TOTAL_CHUNKS} chunks): {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()
