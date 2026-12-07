"""Check the public reading path without importing an experiment."""
from pathlib import Path
import re
import unittest
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


class DocumentLinks(unittest.TestCase):
    def test_readme_and_guides_have_real_local_targets(self):
        documents = [ROOT / "README.md", ROOT / "THIRD_PARTY_NOTICES.md"]
        documents += list((ROOT / "docs").glob("*.md"))
        for document in documents:
            for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", document.read_text()):
                if "://" in target or target.startswith("#"):
                    continue
                target = unquote(target.split("#", 1)[0])
                with self.subTest(document=document.name, target=target):
                    self.assertTrue((document.parent / target).exists())


if __name__ == "__main__":
    unittest.main()
