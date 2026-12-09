import brain
from brain import chunk_text, split_notes, CHUNK_WORDS, CHUNK_OVERLAP


def words(n, start=0):
    return " ".join(f"w{i}" for i in range(start, start + n))


# === chunk_text ===
def test_chunk_text_short_text_is_one_chunk():
    assert chunk_text(words(50)) == [words(50)]


def test_chunk_text_respects_size_and_overlap():
    chunks = chunk_text(words(400))
    assert [len(c.split()) for c in chunks] == [CHUNK_WORDS, CHUNK_WORDS, 400 - 2 * (CHUNK_WORDS - CHUNK_OVERLAP)]
    # each chunk starts CHUNK_OVERLAP words before the previous one ended
    assert chunks[1].split()[0] == f"w{CHUNK_WORDS - CHUNK_OVERLAP}"


def test_chunk_text_has_no_redundant_tail_chunk():
    # 180 words fit exactly in one chunk; no trailing overlap-only chunk
    assert len(chunk_text(words(CHUNK_WORDS))) == 1


def test_chunk_text_drops_tiny_fragments():
    assert chunk_text("too short") == []


# === split_notes ===
def test_headings_prefix_chunks_and_are_not_chunks_themselves():
    chunks = split_notes("# Travel\nPassport expires in March 2027.\n")
    assert chunks == ["Travel: Passport expires in March 2027."]


def test_only_nearest_heading_is_used():
    text = "# Recipes\n## Pasta\nCook it for nine minutes.\n"
    assert split_notes(text) == ["Pasta: Cook it for nine minutes."]


def test_heading_of_same_level_replaces_previous():
    text = "# A\nFirst note.\n# B\nSecond note.\n"
    assert split_notes(text) == ["A: First note.", "B: Second note."]


def test_colon_label_acts_as_heading():
    text = "Ingredients:\n- 200g spaghetti\n- 2 cloves garlic\n"
    assert split_notes(text) == ["Ingredients: - 200g spaghetti", "Ingredients: - 2 cloves garlic"]


def test_long_line_ending_in_colon_is_not_a_heading():
    text = "Here is everything I learned about cooking pasta today:\n- salt the water\n"
    chunks = split_notes(text)
    assert chunks[0] == "Here is everything I learned about cooking pasta today:"
    assert chunks[1] == "- salt the water"


def test_list_items_stay_separate():
    text = "- one item\n* two item\n1. three item\n2) four item\n"
    assert split_notes(text) == ["- one item", "* two item", "1. three item", "2) four item"]


def test_hard_wrapped_prose_is_joined():
    text = "Boil water and cook the pasta\nuntil al dente.\nSave a cup of water.\n"
    assert split_notes(text) == ["Boil water and cook the pasta until al dente.", "Save a cup of water."]


def test_blank_line_ends_a_paragraph():
    assert split_notes("no punctuation here\n\nnext note\n") == ["no punctuation here", "next note"]


def test_heading_only_file_keeps_heading():
    assert split_notes("# Just a title\n") == ["Just a title"]


def test_empty_text_has_no_chunks():
    assert split_notes("") == []
    assert split_notes("\n  \n\n") == []


def test_long_paragraph_is_chunked_within_budget_including_prefix():
    chunks = split_notes("# Big\n" + words(500) + ".")
    assert len(chunks) > 1
    assert all(c.startswith("Big: ") for c in chunks)
    assert all(len(c.split()) <= CHUNK_WORDS for c in chunks)


def test_load_txt_reads_file(tmp_path):
    p = tmp_path / "n.txt"
    p.write_text("# H\nA note.\n", encoding="utf-8")
    assert brain.load_txt(str(p)) == ["H: A note."]
