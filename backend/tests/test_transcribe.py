from app.rag.chunking import parse_transcript
from app.rag.transcribe import Segment, format_ts, segments_to_transcript, speaker_label


def test_format_ts():
    assert format_ts(0) == "00:00:00"
    assert format_ts(70.9) == "00:01:10"
    assert format_ts(3725) == "01:02:05"


def test_speaker_label():
    assert speaker_label("A") == "Speaker A"
    assert speaker_label("") == "Speaker"
    assert speaker_label("Alice") == "Alice"


def test_consecutive_segments_by_same_speaker_are_merged():
    segments = [
        Segment(70.0, "A", "Today we discuss fraud."),
        Segment(75.0, "A", "It is a big topic."),
        Segment(90.0, "B", "Kafka helps a lot."),
        Segment(120.0, "A", "What about false positives?"),
    ]

    text = segments_to_transcript(segments)

    assert text == (
        "00:01:10 - Speaker A:\nToday we discuss fraud. It is a big topic.\n\n"
        "00:01:30 - Speaker B:\nKafka helps a lot.\n\n"
        "00:02:00 - Speaker A:\nWhat about false positives?\n"
    )


def test_output_is_parseable_by_the_ingester():
    text = segments_to_transcript([Segment(5, "A", "Hello."), Segment(9, "B", "Hi there.")])

    _, turns = parse_transcript(text)

    assert [(t.ts, t.speaker, t.text) for t in turns] == [
        ("00:00:05", "Speaker A", "Hello."),
        ("00:00:09", "Speaker B", "Hi there."),
    ]
