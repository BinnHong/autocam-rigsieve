"""Exercise checkpoint and local source checks without loading a model."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from smoke_lord import DINOV2_REPO, local_backbone, verified_checkpoint


class LoaderTest(unittest.TestCase):
    def test_verify_before_reading_and_rewind(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture"
            contents = b"test" * 300_000
            path.write_bytes(contents)
            digest = hashlib.sha256(contents).hexdigest()
            with verified_checkpoint(path, digest) as source:
                self.assertEqual(source.tell(), 0)
                self.assertEqual(source.read(), contents)
            self.assertTrue(source.closed)
            path.write_bytes(contents[:-1])
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                with verified_checkpoint(path, digest):
                    self.fail("A truncated checkpoint reached the loader")

    @patch("torch.hub.load")
    def test_backbone_never_falls_back_to_a_remote(self, load):
        with TemporaryDirectory() as tmp, patch.dict("os.environ", TORCH_HOME=tmp):
            with self.assertRaises(FileNotFoundError):
                local_backbone("dinov2_vits14")
            load.assert_not_called()
            root = Path(tmp) / "hub" / DINOV2_REPO.replace("/", "_").replace(":", "_")
            root.mkdir(parents=True)
            (root / "hubconf.py").touch()
            local_backbone("dinov2_vits14")
            load.assert_called_once_with(str(root), "dinov2_vits14", source="local", pretrained=False)


if __name__ == "__main__":
    unittest.main()
