# Copyright 2026 TorchGraphics Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Repository compliance gate: zero binaries, zero forbidden strings, full Apache-2.0 headers."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Forbidden legacy/internal/paper/GPL markers (assembled to avoid self-matching literals).
FORBIDDEN_PATTERNS = [
    re.compile("ascend" + "sim", re.I),
    re.compile("proxy2" + "real", re.I),
    re.compile("steward_" + "npu", re.I),
    re.compile("g0082" + "6954", re.I),
    re.compile("torch" + "gl", re.I),
    re.compile("robot" + "dlss", re.I),
    re.compile("demo" + "foundry", re.I),
    re.compile(r"\bicml\b", re.I),
    re.compile("GNU GENERAL PUBLIC " + "LICENSE", re.I),
    re.compile("/data/" + "home/"),
    re.compile("/opt/" + "ascend" + "sim"),
    re.compile(r"\b192\.168\.\d+\.\d+\b"),
    re.compile(r"\b10\.\d+\.\d+\.\d+\b"),
]

HEADER_EXTS = {".py", ".cpp", ".h", ".sh"}
DOC_MEDIA_EXTS = {".gif", ".png", ".jpg", ".jpeg", ".webp", ".svg"}


class ComplianceGateTest(unittest.TestCase):
    def _is_doc_media(self, rel: Path) -> bool:
        return len(rel.parts) >= 2 and rel.parts[0] == "assets" and rel.suffix.lower() in DOC_MEDIA_EXTS

    def _iter_repo_files(self):
        for p in sorted(REPO_ROOT.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(REPO_ROOT)
            if any(part in ("__pycache__", ".git", ".pytest_cache", "build_ascend") for part in rel.parts):
                continue
            yield p, rel

    def test_zero_binary_or_gpl_vendored_files(self) -> None:
        binaries = []
        for p, rel in self._iter_repo_files():
            self.assertNotIn("makeself", rel.as_posix().lower(), f"Forbidden vendored packaging tool: {rel}")
            if self._is_doc_media(rel):
                continue
            data = p.read_bytes()
            if b"\x00" in data[:4096]:
                binaries.append(rel.as_posix())
        self.assertEqual(binaries, [], f"Unexpected binary files in repo: {binaries}")

    def test_zero_forbidden_strings(self) -> None:
        hits = []
        for p, rel in self._iter_repo_files():
            if rel.as_posix() == "tests/test_compliance.py" or self._is_doc_media(rel):
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            for pat in FORBIDDEN_PATTERNS:
                m = pat.search(text)
                if m:
                    hits.append((rel.as_posix(), m.group(0)))
        self.assertEqual(hits, [], f"Forbidden strings found: {hits[:20]}")

    def test_all_source_files_have_apache_header_and_valid_syntax(self) -> None:
        missing_headers = []
        trailing_ws = []
        for p, rel in self._iter_repo_files():
            if self._is_doc_media(rel):
                continue
            text = p.read_text(encoding="utf-8")
            if p.suffix in HEADER_EXTS or p.name == "CMakeLists.txt":
                head = "\n".join(text.splitlines()[:25])
                if "Licensed under the Apache License, Version 2.0" not in head:
                    missing_headers.append(rel.as_posix())
            if p.suffix == ".py":
                ast.parse(text, filename=rel.as_posix())
            for lineno, line in enumerate(text.splitlines(), 1):
                if line.endswith((" ", "\t")):
                    trailing_ws.append(f"{rel.as_posix()}:{lineno}")
                    break
        self.assertEqual(missing_headers, [], f"Missing Apache-2.0 header: {missing_headers[:20]}")
        self.assertEqual(trailing_ws, [], f"Trailing whitespace in: {trailing_ws[:20]}")


if __name__ == "__main__":
    unittest.main()
