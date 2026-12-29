"""Check link detection without building the crates."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_readmes import check_links


class ReadmeTests(unittest.TestCase):
    def test_packaged_links(self):
        for link in (
            "[Guide](docs/guide.md)",
            "![Logo](./logo.png)",
            "[Guide]: ../docs/guide.md",
            '<img src="logo.png">',
            "<a href='/LICENSE'>License</a>",
        ):
            with self.subTest(link=link), self.assertRaisesRegex(ValueError, "relative"):
                check_links("sample", link)
        check_links(
            "sample", "[API](https://docs.rs/miwake/)\n![Logo](https://example.org/logo.png)"
        )
