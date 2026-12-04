"""Check repository-local Markdown link targets without external network access."""
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\]\(([^\s)]+)\)")


def missing_links(root):
    documents = [root / "README.md", *sorted((root / "docs").rglob("*.md"))]
    errors = []
    for document in documents:
        fenced = False
        for line_number, line in enumerate(document.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("```"):
                fenced = not fenced
                continue
            if fenced:
                continue
            for match in LINK.finditer(line):
                target = match.group(1)
                parsed = urlsplit(target)
                if parsed.scheme or parsed.netloc or not parsed.path:
                    continue
                destination = (document.parent / unquote(parsed.path)).resolve()
                if not destination.is_relative_to(root.resolve()) or not destination.exists():
                    errors.append(f"{document.relative_to(root)}:{line_number}: {target}")
    return errors


def main():
    errors = missing_links(ROOT)
    if errors:
        raise SystemExit("Broken local documentation links:\n" + "\n".join(errors))
    print("Documentation file links passed")


if __name__ == "__main__":
    main()
