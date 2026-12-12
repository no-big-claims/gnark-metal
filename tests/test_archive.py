"""Release archives must be reproducible and independent of the build account."""

import os
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging"))
from export_bn254_metal import write_archive


class ArchiveTests(unittest.TestCase):
    def test_nested_members_have_neutral_headers_and_keep_executable_mode(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "gnark-local").mkdir()
            nested = root / "gnark-crypto-local" / ("a" * 110)
            nested.mkdir(parents=True)
            tool = nested / "tool"
            tool.write_bytes(b"fixture")
            tool.chmod(0o755)
            first = root / "first.tar.gz"
            second = root / "second.tar.gz"
            write_archive(first, root)
            os.utime(tool, (12345, 12345))
            write_archive(second, root)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with tarfile.open(first) as archive:
                self.assertEqual(len(archive.getmembers()), 4)
                for member in archive:
                    self.assertEqual(
                        (
                            member.uid,
                            member.gid,
                            member.uname,
                            member.gname,
                            member.mtime,
                        ),
                        (0, 0, "", "", 0),
                    )
                    self.assertLessEqual(set(member.pax_headers), {"path"})
                entry = archive.getmember(f"gnark-crypto-metal/{nested.name}/tool")
                self.assertEqual(entry.mode, 0o755)
                self.assertEqual(archive.extractfile(entry).read(), b"fixture")
