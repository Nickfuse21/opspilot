import pytest

from opspilot.rag.retrieve import IndexMissing, count_passages, retrieve


def test_deleted_document_is_no_longer_found(kb, index):
    (kb / "refunds.md").write_text("Refunds take five days.")
    (kb / "old_offer.md").write_text("Use coupon SPRING for half price.")
    index()
    assert "old_offer.md" in {p.source for p in retrieve("coupon SPRING")}

    (kb / "old_offer.md").unlink()
    assert index() == 1
    assert {p.source for p in retrieve("coupon SPRING")} == {"refunds.md"}


def test_shortened_document_leaves_no_old_tail(kb, index):
    paragraphs = [
        f"Rule {n}. " + "Orders are checked twice before they leave. " * 8 for n in range(4)
    ]
    (kb / "rules.md").write_text("\n\n".join(paragraphs))
    assert index() > 1
    (kb / "rules.md").write_text("Rule 0. Orders are checked once.")
    assert index() == 1
    assert [p.text for p in retrieve("orders checked")] == ["Rule 0. Orders are checked once."]


def test_reindexing_does_not_duplicate(kb, index):
    (kb / "a.md").write_text("Refunds take five days.")
    assert index() == index() == 1


def test_no_index_and_empty_index_are_explained(kb, index):
    with pytest.raises(IndexMissing, match="opspilot ingest"):
        retrieve("anything")
    (kb / "a.md").write_text("Refunds take five days.")
    index()
    (kb / "a.md").unlink()
    assert index() == 0 == count_passages()
    with pytest.raises(IndexMissing, match="empty"):
        retrieve("anything")
