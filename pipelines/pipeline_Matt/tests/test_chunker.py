from src.chunker import chunk_text, MIN_CHUNK_LEN, MAX_CHUNK_LEN, normalize_pdf_text


def test_splits_on_double_newline():
    text = (
        "The Mandi community observes rainfall patterns through bird behaviour.\n\n"
        "Garo farmers assess soil moisture before the planting season begins."
    )
    chunks = chunk_text(text)
    assert len(chunks) == 2


def test_skips_chunks_below_min_length():
    short = "Too short."
    assert len(short) < MIN_CHUNK_LEN
    long_para = "Mandi elders pass down knowledge about soil and seasonal rain patterns each year."
    text = f"{short}\n\n{long_para}"
    chunks = chunk_text(text)
    assert len(chunks) == 1
    assert "Mandi" in chunks[0]["text"]


def test_preserves_original_chunk_index():
    text = (
        "First paragraph is long enough to be included in the output results.\n\n"
        "OK\n\n"
        "Third paragraph is also long enough to be included in the output."
    )
    chunks = chunk_text(text)
    indices = [c["chunk_index"] for c in chunks]
    assert 0 in indices
    assert 2 in indices
    assert 1 not in indices


def test_strips_whitespace_from_text():
    text = "  Mandi farmers observe soil before each planting season.  \n\n  Garo families store seed.  "
    chunks = chunk_text(text)
    for c in chunks:
        assert c["text"] == c["text"].strip()


def test_empty_input_returns_empty():
    assert chunk_text("") == []


def test_single_paragraph():
    text = "Mandi farmers read soil colour and earthworm presence before selecting a field for jhum."
    chunks = chunk_text(text)
    assert len(chunks) == 1
    assert chunks[0]["chunk_index"] == 0


# ---------------------------------------------------------------------------
# New: char_count and chunk_type
# ---------------------------------------------------------------------------

def test_chunk_has_char_count():
    text = "Mandi farmers read soil colour and earthworm presence before selecting a field for jhum."
    chunks = chunk_text(text)
    assert len(chunks) == 1
    assert chunks[0]["char_count"] == len(chunks[0]["text"])


def test_chunk_type_is_paragraph_for_sentence():
    text = "Garo elders observe the flowering of wild plants to predict the onset of rain each season."
    chunks = chunk_text(text)
    assert len(chunks) == 1
    assert chunks[0]["chunk_type"] == "paragraph"


def test_heading_detected_for_short_titlecase_no_punctuation():
    # Short, single-line, no trailing sentence punctuation
    text = "Traditional Farming Practices of the Mandi Community in Bangladesh"
    chunks = chunk_text(text)
    assert len(chunks) == 1
    assert chunks[0]["chunk_type"] == "heading"


def test_sentence_ending_with_period_is_paragraph_not_heading():
    text = "Mandi farmers plant seeds after the first monsoon rains arrive each year."
    chunks = chunk_text(text)
    assert len(chunks) == 1
    assert chunks[0]["chunk_type"] == "paragraph"


def test_multiline_text_is_not_heading():
    text = "Garo farmers observe rainfall patterns\nand plant crops accordingly each season."
    chunks = chunk_text(text)
    assert len(chunks) == 1
    assert chunks[0]["chunk_type"] == "paragraph"


# ---------------------------------------------------------------------------
# New: pdf_mode
# ---------------------------------------------------------------------------

def test_pdf_mode_joins_single_newlines_within_paragraph():
    # PDF-extracted text uses single \n as visual line breaks
    text = "Mandi farmers observe rainfall\npatterns each season before\nplanting begins."
    chunks = chunk_text(text, pdf_mode=True)
    assert len(chunks) == 1
    assert "\n" not in chunks[0]["text"]


def test_pdf_mode_preserves_double_newline_paragraph_breaks():
    text = (
        "Garo farmers adapt to seasonal flooding by moving crops.\n\n"
        "Mandi elders predict rain using plant behaviour indicators."
    )
    chunks = chunk_text(text, pdf_mode=True)
    assert len(chunks) == 2


def test_pdf_mode_false_preserves_single_newlines():
    # Without pdf_mode, single newlines are kept as-is (not joined)
    text = "Mandi farmers observe rainfall\npatterns before planting begins each year."
    chunks = chunk_text(text, pdf_mode=False)
    assert len(chunks) == 1
    assert "\n" in chunks[0]["text"]


def test_normalize_pdf_text_joins_single_newlines():
    raw = "line one\nline two\nline three"
    result = normalize_pdf_text(raw)
    assert "\n" not in result
    assert "line one line two line three" == result


def test_normalize_pdf_text_preserves_double_newlines_as_separator():
    raw = "paragraph one\n\nparagraph two"
    result = normalize_pdf_text(raw)
    assert "\n\n" in result


def test_normalize_pdf_text_creates_paragraph_break_at_sentence_boundary():
    # Single newline after sentence-ending period + capital start → paragraph break
    text = "Mandi farmers observe rainfall patterns.\nGaro elders adapt farming practices."
    result = normalize_pdf_text(text)
    assert "\n\n" in result


def test_normalize_pdf_text_does_not_break_mid_sentence():
    # Single newline NOT after sentence-ending punctuation → collapsed to space
    text = "Mandi farmers observe rainfall\npatterns before planting begins."
    result = normalize_pdf_text(text)
    assert "\n\n" not in result
    assert "\n" not in result


# ---------------------------------------------------------------------------
# Long chunk splitting
# ---------------------------------------------------------------------------

def test_long_pdf_chunk_is_split():
    # 18 sentences × ~76 chars ≈ 1370 chars — well over MAX_CHUNK_LEN
    sentence = "Mandi farmers observe soil colour before planting crops in seasonal rainfall. "
    long_para = (sentence * 18).rstrip()
    assert len(long_para) > MAX_CHUNK_LEN, "Test input must exceed MAX_CHUNK_LEN"
    chunks = chunk_text(long_para, pdf_mode=True)
    assert len(chunks) > 1, f"Expected multiple chunks for long text, got {len(chunks)}"


def test_long_chunk_parts_are_within_size_limit():
    sentence = "Mandi farmers observe soil colour before planting crops in seasonal rainfall. "
    long_para = (sentence * 18).rstrip()
    chunks = chunk_text(long_para, pdf_mode=True)
    for c in chunks:
        # Allow one sentence overshoot on the boundary
        assert c["char_count"] <= MAX_CHUNK_LEN + len(sentence), \
            f"Chunk too large: {c['char_count']} chars"


def test_short_chunk_is_not_split():
    text = "Mandi farmers read soil colour and earthworm presence before selecting a field."
    chunks = chunk_text(text)
    assert len(chunks) == 1
    assert chunks[0]["char_count"] <= MAX_CHUNK_LEN
