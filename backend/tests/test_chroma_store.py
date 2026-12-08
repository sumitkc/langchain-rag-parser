import pytest

from app.rag import chroma_store


@pytest.fixture
def store(make_store):
    return make_store()


def write(tmp_path, name, line, turns=1):
    path = tmp_path / name
    path.write_text(
        "\n".join(f"00:0{i}:00 - Guest:\n{line} (point {i})\n" for i in range(1, turns + 1)),
        encoding="utf-8",
    )
    return path


def test_ingest_is_idempotent_and_updates_changed_files(store, tmp_path):
    f = write(tmp_path, "01_kafka.txt", "Kafka streams events.")

    assert chroma_store.ingest_file(store, f) == "added"
    assert chroma_store.ingest_file(store, f) == "skipped"
    write(tmp_path, "01_kafka.txt", "Kafka streams events, now with more detail.")
    assert chroma_store.ingest_file(store, f) == "updated"

    assert len(chroma_store.list_episodes(store)) == 1
    assert len(store.get()["ids"]) == chroma_store.list_episodes(store)[0]["chunks"]


def test_search_ranks_matching_episode_first(store, tmp_path):
    for name, line in [
        ("01_a.txt", "Kafka powers our event pipeline."),
        ("02_b.txt", "Cloud cost savings through rightsizing."),
    ]:
        chroma_store.ingest_file(store, write(tmp_path, name, line))

    hits = chroma_store.search(store, "What was discussed about Kafka?", top_k=2)

    assert hits[0].episode_title == "A"
    assert "Kafka" in hits[0].text


def test_search_caps_chunks_per_episode(store, tmp_path):
    long_ep = tmp_path / "01_long.txt"
    long_ep.write_text(
        "\n".join(
            f"00:{i:02d}:00 - Guest:\n" + ("Kafka kafka kafka topic partition broker. " * 40) + "\n"
            for i in range(1, 9)
        ),
        encoding="utf-8",
    )
    chroma_store.ingest_file(store, long_ep)
    chroma_store.ingest_file(store, write(tmp_path, "02_short.txt", "Kafka in brief."))

    hits = chroma_store.search(store, "kafka", top_k=10, per_episode=2)

    counts = {}
    for h in hits:
        counts[h.episode_title] = counts.get(h.episode_title, 0) + 1
    assert max(counts.values()) <= 2 and "Short" in counts


def test_search_on_empty_store_returns_nothing(store):
    assert chroma_store.search(store, "anything") == []


def test_bm25_finds_exact_keyword_that_vectors_miss(store, tmp_path):
    # "zebra" is not one of the fake embedding topics, so the vector side cannot tell the episodes apart
    chroma_store.ingest_file(store, write(tmp_path, "01_a.txt", "The zebra migration was discussed."))
    chroma_store.ingest_file(store, write(tmp_path, "02_b.txt", "Cloud cost savings through rightsizing."))

    keyword = chroma_store._keyword_search(store, "zebra", 5)
    hits = chroma_store.search(store, "zebra", top_k=1)

    assert [d.metadata["episode_title"] for d in keyword] == ["A"]
    assert hits[0].episode_title == "A"


def test_bm25_index_refreshes_after_new_ingest(store, tmp_path):
    chroma_store.ingest_file(store, write(tmp_path, "01_a.txt", "Kafka powers pipelines."))
    assert chroma_store._keyword_search(store, "zebra", 5) == []

    chroma_store.ingest_file(store, write(tmp_path, "02_b.txt", "A zebra appeared."))

    assert [d.metadata["episode_title"] for d in chroma_store._keyword_search(store, "zebra", 5)] == ["B"]


def test_rrf_rewards_chunks_ranked_high_in_both_lists():
    from langchain_core.documents import Document

    def doc(i):
        return Document(page_content=str(i), metadata={"source_path": "x", "chunk_index": i})

    fused = chroma_store.reciprocal_rank_fusion([[doc(1), doc(2), doc(3)], [doc(3), doc(1), doc(4)]])

    assert [d.metadata["chunk_index"] for d, _ in fused][:2] == [1, 3]
    assert len(fused) == 4


def test_on_chunks_is_called_before_storing(store, tmp_path):
    f = write(tmp_path, "01_kafka.txt", "Kafka streams events.", turns=2)
    seen = []

    def on_chunks(path, docs):
        seen.append((path.name, len(docs), len(store.get()["ids"])))  # nothing stored yet

    chroma_store.ingest_file(store, f, on_chunks=on_chunks)

    assert seen == [("01_kafka.txt", 1, 0)]
    assert len(store.get()["ids"]) == 1
    seen.clear()
    chroma_store.ingest_file(store, f, on_chunks=on_chunks)  # unchanged: skipped, no chunking
    assert seen == []


def test_build_documents_does_not_touch_the_store(tmp_path):
    digest, docs = chroma_store.build_documents(write(tmp_path, "01_a.txt", "Kafka rocks.", turns=2))

    assert len(digest) == 64
    assert docs[0].metadata["episode_title"] == "A"
    assert docs[0].metadata["chunk_index"] == 0


def test_changing_chunk_settings_triggers_reingest(store, tmp_path, monkeypatch):
    from dataclasses import replace

    f = write(tmp_path, "01_kafka.txt", "Kafka streams events.", turns=3)
    monkeypatch.setattr(chroma_store, "settings", replace(chroma_store.settings, chunk_strategy="tokens"))
    assert chroma_store.ingest_file(store, f) == "added"
    assert chroma_store.ingest_file(store, f) == "skipped"

    monkeypatch.setattr(chroma_store, "settings", replace(chroma_store.settings, chunk_max_tokens=10))
    assert chroma_store.ingest_file(store, f) == "updated"
    assert chroma_store.list_episodes(store)[0]["chunks"] > 1

    monkeypatch.setattr(chroma_store, "settings", replace(chroma_store.settings, chunk_strategy="question"))
    assert chroma_store.ingest_file(store, f) == "updated"  # switching strategy re-chunks too


def test_question_strategy_makes_one_chunk_per_question(store, tmp_path):
    f = tmp_path / "01_qa.txt"
    turns = [
        ("00:00:00", "Host", "What about Kafka?"),
        ("00:00:05", "Guest", "It streams events."),
        ("00:00:09", "Guest", "And it scales."),
        ("00:00:15", "Host", "And cloud cost?"),
        ("00:00:18", "Guest", "Rightsize first."),
    ]
    f.write_text("\n\n".join(f"{ts} - {sp}:\n{text}" for ts, sp, text in turns), encoding="utf-8")

    chroma_store.ingest_file(store, f)

    assert chroma_store.list_episodes(store)[0]["chunks"] == 2
