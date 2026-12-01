from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import hashlib
import json
import unittest

from dms import __version__
from dms.services import SessionSummary, create_diagnostic_report
from scripts.prepare_public_release import create
from scripts.create_release_manifest import create as manifest


class PublicReleaseTests(unittest.TestCase):
    def test_public_bundle_preserves_installer_and_excludes_internal_forms(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            exe = root / f"GachonDMS-Setup-{__version__}.exe"
            exe.write_bytes(b"MZtest-installer")
            (root / "RESULT_FORM.txt").write_text("private tester")
            result = create(exe, root / "public")
            with ZipFile(root / "public" / result["archive"]) as archive:
                self.assertEqual(sorted(archive.namelist()), sorted(result["files"]))
                self.assertEqual(archive.read(exe.name), exe.read_bytes())
                sums = archive.read("SHA256SUMS.txt").decode()
                self.assertEqual(sums, f"{hashlib.sha256(exe.read_bytes()).hexdigest()}  {exe.name}\n")
                self.assertNotIn(str(root), sums)

    def test_bundle_rejects_output_with_private_files(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            exe = root / f"GachonDMS-Setup-{__version__}.exe"
            exe.write_bytes(b"MZtest")
            out = root / "public"; out.mkdir()
            (out / "RESULT_FORM.txt").write_text("private")
            with self.assertRaisesRegex(ValueError, "allowlist"):
                create(exe, out)

    def test_version_agrees_in_runtime_diagnostics_manifest_and_installer(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(SessionSummary("id", "now").app_version, __version__)
        self.assertIn(f'version = "{__version__}"', (root / "pyproject.toml").read_text())
        self.assertIn(f'#define MyAppVersion "{__version__}"', (root / "packaging/installer.iss").read_text(encoding="utf-8"))
        with TemporaryDirectory() as temp:
            path = Path(temp)
            self.assertEqual(manifest(path)["version"], __version__)
            report = create_diagnostic_report(path / "diagnostics.json", [], [])
            self.assertEqual(json.loads(report.read_text())["app_version"], __version__)


if __name__ == "__main__":
    unittest.main()
