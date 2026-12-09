import pytest

try:
    import pymupdf as fitz
except ImportError:
    import fitz

import brain


def write(data_dir, name, text):
    (data_dir / name).write_text(text, encoding="utf-8")


def make_pdf(path, pages):
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


def test_empty_data_folder(vault):
    stats = vault.sync()
    assert (stats.added, stats.removed, stats.total) == (0, 0, 0)
    assert vault.retrieve("anything") == []


def test_sync_adds_then_is_idempotent(vault, data_dir):
    write(data_dir, "notes.txt", "- the bike lock code is 4512\n- the gym locker is 77\n")
    first = vault.sync()
    assert (first.added, first.removed, first.total) == (2, 0, 2)
    second = vault.sync()
    assert (second.added, second.removed, second.total) == (0, 0, 2)


def test_editing_a_note_replaces_only_that_chunk(vault, data_dir):
    write(data_dir, "notes.txt", "- the bike lock code is 4512\n- the gym locker is 77\n")
    vault.sync()
    write(data_dir, "notes.txt", "- the bike lock code is 9999\n- the gym locker is 77\n")
    stats = vault.sync()
    assert (stats.added, stats.removed, stats.total) == (1, 1, 2)
    docs = vault.collection.get()["documents"]
    assert "- the bike lock code is 9999" in docs
    assert "- the bike lock code is 4512" not in docs


def test_deleting_a_file_removes_its_chunks(vault, data_dir):
    write(data_dir, "a.txt", "- note from file a\n")
    write(data_dir, "b.txt", "- note from file b\n")
    vault.sync()
    (data_dir / "a.txt").unlink()
    stats = vault.sync()
    assert stats.removed == 1
    assert vault.chunk_counts() == {"b.txt": 1}


def test_same_text_in_two_files_is_kept_per_file(vault, data_dir):
    write(data_dir, "a.txt", "- shared note text\n")
    write(data_dir, "b.txt", "- shared note text\n")
    vault.sync()
    assert vault.chunk_counts() == {"a.txt": 1, "b.txt": 1}


def test_unsupported_files_are_ignored(vault, data_dir):
    write(data_dir, "notes.md", "# not indexed\n")
    assert vault.sync().total == 0


def test_empty_file_is_reported_unreadable(vault, data_dir):
    write(data_dir, "empty.txt", "\n\n")
    stats = vault.sync()
    assert stats.unreadable == ["empty.txt"]
    assert vault.unreadable == ["empty.txt"]


def test_pdf_text_is_indexed_and_pages_are_not_fused(vault, data_dir):
    make_pdf(data_dir / "doc.pdf", ["Quarterly report for the garden club meeting end", "start of page two"])
    vault.sync()
    [text] = vault.collection.get()["documents"]
    assert "end start" in text  # words at a page break stay separate
    assert "endstart" not in text


def test_pdf_without_text_is_reported_unreadable(vault, data_dir):
    make_pdf(data_dir / "scan.pdf", [""])
    assert vault.sync().unreadable == ["scan.pdf"]


def test_corrupt_pdf_is_reported_unreadable(vault, data_dir):
    (data_dir / "broken.pdf").write_bytes(b"not a pdf")
    assert vault.sync().unreadable == ["broken.pdf"]


def test_index_persists_across_instances(vault, data_dir, tmp_path):
    from conftest import FakeEmbedding

    write(data_dir, "notes.txt", "- persistent note\n")
    vault.sync()
    again = brain.MindVault(models=["llama3.1"], data_dir=str(data_dir), persist_dir=str(tmp_path / "db"),
                            embed_model=FakeEmbedding(), log=lambda m: None)
    assert again.sync().added == 0
    assert again.collection.count() == 1


@pytest.mark.parametrize("name", ["NOTES.TXT", "Doc.Txt"])
def test_extension_check_is_case_insensitive(vault, data_dir, name):
    write(data_dir, name, "- some note\n")
    assert vault.sync().added == 1
