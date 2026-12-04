from scripts.check_docs import missing_links


def test_local_links_and_fenced_code(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (tmp_path / "README.md").write_text(
        "[guide](docs/guide.md)\n[external](https://example.com)\n"
        "```markdown\n[example](missing.md)\n```\n", encoding="utf-8"
    )
    guide = docs / "guide.md"
    guide.write_text("[home](../README.md#overview)\n", encoding="utf-8")
    assert missing_links(tmp_path) == []
    guide.write_text("[missing](missing.md)\n[escape](../../outside.md)\n", encoding="utf-8")
    assert len(missing_links(tmp_path)) == 2
