"""The library's behaviour beyond the vectors: tags following a model, owners and versions, store digests."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import tenstag  # noqa: E402
from test_vectors import Folder  # noqa: E402


def write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


class Tagging(Folder):
    def library(self, root: Path, owner: str = "test", version: int = 1) -> tenstag.Library:
        env = tenstag.Environment({
            "HOME": str(root / "home"),
            "HF_HUB_CACHE": str(root / "hub"),
            "TENSTAG_CONFIG": str(root / "config.toml"),
            "TENSTAG_PATH": str(root / "models"),
            "TENSTAG_CACHE_DIR": str(root / "cache"),
        })
        (root / "config.toml").write_text("", encoding="utf-8")
        return tenstag.Library(tenstag.Locations.load(env), owner=owner, version=version)

    def test_a_projector_is_an_entry_stored_with_its_model_and_a_program_decides(self):
        root = self.folder()
        write(root / "models/vision/V-Q8_0.gguf", b"a model")
        write(root / "models/vision/mmproj-V-F16.gguf", b"a projector")
        lib = self.library(root)
        self.assertEqual([e.id for e in lib.entries()], ["vision/V-Q8_0", "vision/mmproj-V-F16"], "LST-024")
        with self.assertRaises(tenstag.Ambiguous):
            lib.resolve("vision")
        model = lib.resolve("vision/V-Q8_0")
        [projector] = lib.stored_with(model)
        self.assertEqual(projector.id, "vision/mmproj-V-F16")
        self.assertIsNone(projector.role, "a folder of your own keeps no record of what a file is for")

        # The program reads the file, tags what it found, and works with models only.
        lib.tag(projector, "projector=clip")
        self.assertFalse(lib.tags(model).has("projector"))
        tagged = {e.id for e in lib.tagged("projector")}
        lib.only(lambda e: e.id not in tagged)
        self.assertEqual(lib.resolve("vision").id, "vision/V-Q8_0")

    def test_tags_follow_a_model_wherever_it_goes(self):
        root = self.folder()
        write(root / "models/a-Q8_0.gguf", b"model a")
        write(root / "models/b-Q4_0.gguf", b"model b, larger")
        write(root / "models/tiny/config.json", b"{}")
        write(root / "models/tiny/model.safetensors", b"weights")
        write(root / "models/tiny/README.md", b"a card")
        lib = self.library(root)
        a = lib.resolve("a-Q8_0")
        lib.tag(a, "chat")
        lib.tag(a, "lang=en, fr")
        with self.assertRaises(tenstag.TagError):
            lib.tag(a, "two words")
        with self.assertRaises(tenstag.TagError):
            lib.untag(a, "lang=en")
        tags = lib.tags(a)
        self.assertEqual(tags.value("lang"), "en, fr")
        self.assertIn("fr", tags.value_set("lang"))
        ids = lambda found: [e.id for e in found]  # noqa: E731
        self.assertEqual(ids(lib.tagged("lang")), ["a-Q8_0"])
        self.assertEqual(ids(lib.tagged("lang=en, fr")), ["a-Q8_0"])
        self.assertEqual(lib.tagged("lang=en"), [], "a value matches exactly")
        self.assertEqual(ids(lib.tagged_with("lang", "en")), ["a-Q8_0"])
        self.assertEqual(ids(lib.search("chat")), ["a-Q8_0"])
        self.assertEqual(lib.resolve("chat").id, "a-Q8_0", "a search reads the tags")
        lib.tag(a, "lang=de")
        self.assertEqual(lib.tagged_with("lang", "en"), [])

        # Moved and renamed: the same model, the same tags, in another library.
        (root / "models/moved").mkdir()
        os.rename(root / "models/a-Q8_0.gguf", root / "models/moved/renamed.gguf")
        other = self.library(root)
        moved = other.resolve("renamed")
        self.assertEqual(other.tags(moved).value("lang"), "de")
        self.assertEqual(ids(other.tagged("chat")), ["moved/renamed"])

        # A model folder: its model card is not part of it.
        tiny = other.resolve("tiny")
        before = other.identity(tiny)
        (root / "models/tiny/README.md").write_bytes(b"a longer card")
        self.assertEqual(other.identity(tiny), before)
        other.untag(moved, "chat")
        other.untag(moved, "lang")
        self.assertTrue(other.tags(moved).is_empty())
        self.assertEqual(other.tagged("lang"), [])

        # Changed contents: a new identity, the old one and its tags remembered.
        b = other.resolve("b-Q4_0")
        other.tag(b, "kept")
        time.sleep(0.01)
        b.path.write_bytes(b"model b, edited")
        self.assertTrue(other.tags(b).is_empty())
        previous = other.previous(b)
        self.assertIsNotNone(previous)
        self.assertTrue(previous[1].has("kept"))
        self.assertIsNone(other.sha256(b), "a plain file's name says nothing")
        sha = other.verify(b)
        self.assertEqual(other.sha256(b), sha)
        self.assertEqual(sha, hashlib.sha256(b"model b, edited").hexdigest())

    def test_programs_write_only_their_own_tags_and_a_new_version_starts_afresh(self):
        root = self.folder()
        write(root / "models/m-Q8_0.gguf", b"a model")
        chatrun = self.library(root, "com.example.chatrun", 1)
        imagenode = self.library(root, "example/imagenode", 1)
        m = chatrun.resolve("m-Q8_0")
        chatrun.tag(m, "arch=qwen3")
        imagenode.tag(m, "arch=unet")
        imagenode.tag(m, "needs=t5xxl,clip-l")
        tags = chatrun.tags(m)
        self.assertEqual(tags.value("arch"), "qwen3")
        self.assertEqual(tags.of("example/imagenode").value("arch"), "unet")
        self.assertEqual([o for o, _ in tags.owners()], ["com.example.chatrun", "example/imagenode"])
        ids = lambda found: [e.id for e in found]  # noqa: E731
        self.assertEqual(ids(chatrun.tagged("arch=qwen3")), ["m-Q8_0"])
        self.assertEqual(chatrun.tagged("arch=unet"), [])
        self.assertEqual(ids(chatrun.tagged_by("example/imagenode", "arch=unet")), ["m-Q8_0"])
        self.assertEqual(ids(chatrun.tagged_where(lambda t: "t5xxl" in t.of("example/imagenode").value_set("needs"))),
                         ["m-Q8_0"])
        self.assertEqual(ids(chatrun.search("unet")), ["m-Q8_0"])

        chatrun.untag_all(m)
        self.assertFalse(chatrun.tags(m).mine())
        self.assertEqual(imagenode.tags(m).value("arch"), "unet")

        imagenode.set_owner("example/imagenode", 2)
        tags = imagenode.tags(m)
        self.assertFalse(tags.has("arch"), "written at another version")
        self.assertEqual(tags.of("example/imagenode").version, 1)
        imagenode.tag(m, "family=flux1")
        self.assertEqual(imagenode.tags(m).mine().items(), [("family", "flux1")])

        reader = tenstag.Library(chatrun.locations)
        self.assertEqual(reader.tags(m).of("example/imagenode").value("family"), "flux1")
        with self.assertRaises(tenstag.TagError):
            reader.tag(m, "x")
        with self.assertRaises(tenstag.TagError):
            reader.tagged("x")
        with self.assertRaises(tenstag.TagError):
            reader.set_owner("Chat Run", 1)

    def test_a_hugging_face_blob_gives_its_sha256_and_files_are_what_rust_writes(self):
        if sys.platform == "win32":
            self.skipTest("links")
        root = self.folder()
        data = b"a model held in LFS"
        hex_ = hashlib.sha256(data).hexdigest()
        repo = root / "hub/models--org--m-GGUF"
        commit = "e" * 40
        write(repo / "blobs" / hex_, data)
        write(repo / "refs/main", commit.encode())
        (repo / "snapshots" / commit).mkdir(parents=True)
        os.symlink(f"../../blobs/{hex_}", repo / "snapshots" / commit / "m-Q8_0.gguf")
        lib = self.library(root)
        entry = lib.resolve("org/m-GGUF:Q8_0")
        self.assertEqual(lib.sha256(entry), hex_)
        lib.tag(entry, "arch=qwen3")
        identity = lib.identity(entry)
        file = json.loads((root / "cache/tags/tfp1" / f"{identity[5:]}.json").read_text())
        self.assertEqual(file["format"], "tenstag-tags/2")
        self.assertEqual(file["tags"], {"test": {"version": 1, "tags": {"arch": "qwen3"}}})
        self.assertEqual((file["sha256"], file["sha256_from"]), (hex_, "store"))
        self.assertEqual(lib.verify(entry), hex_)
        file = json.loads((root / "cache/tags/tfp1" / f"{identity[5:]}.json").read_text())
        self.assertEqual(file["sha256_from"], "read")
        cache = json.loads((root / "cache/fingerprints.json").read_text())
        self.assertEqual(cache["format"], "tenstag-fingerprints/1")
        self.assertEqual(cache["files"][0]["identity"], identity)

    def test_a_program_chooses_its_models_by_its_own_rule(self):
        root = self.folder()
        write(root / "models/qwen3-0.6b-Q8_0.gguf", b"12345")
        write(root / "models/comfy/text_encoders/qwen-image-encoder.safetensors", bytes(1 << 20))
        lib = self.library(root)
        with self.assertRaises(tenstag.Ambiguous):
            lib.resolve("qwen")
        lib.only(lambda e: e.format is tenstag.Format.GGUF)
        self.assertEqual(lib.resolve("qwen").id, "qwen3-0.6b-Q8_0")
        lib.only(None)
        self.assertEqual(len(lib.entries()), 2)



class ChangingTheConfiguration(Folder):
    def test_a_program_adds_and_removes_a_folder_and_turns_the_defaults_off(self):
        root = self.folder()
        env = tenstag.Environment({"HOME": str(root / "home"), "XDG_CONFIG_HOME": str(root / "conf"),
                                   "TENSTAG_CACHE_DIR": str(root / "cache")})
        locations = tenstag.Locations.load(env)
        self.assertIsNone(locations.config_file)
        self.assertEqual(locations.config_path(), root / "conf/tenstag/config.toml")
        defaults = locations.default_locations()
        self.assertEqual([l.path for l in defaults], [l.path for l in locations.read])

        added, where = locations.add_to_config(tenstag.Location.folder(root / "models", depth=3), "goldnode/tensrun")
        self.assertTrue(added)
        self.assertRegex(where.added, r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        added, again = locations.add_to_config(tenstag.Location.folder(str(root / "models") + "/"))
        self.assertFalse(added)
        self.assertEqual(again.added_by, "goldnode/tensrun")
        self.assertTrue(locations.set_defaults(False))
        self.assertFalse(locations.set_defaults(False))

        reloaded = tenstag.Locations.load(env)
        self.assertEqual(len(reloaded.read), 1)
        first = reloaded.read[0]
        self.assertEqual((first.path, first.depth, first.added_by, first.source),
                         (root / "models", 3, "goldnode/tensrun", tenstag.Source.CONFIG))
        self.assertEqual(len(reloaded.default_locations()), len(defaults), "listed even when off")

        removed = reloaded.remove_from_config(root / "models")
        self.assertEqual(removed.added_by, "goldnode/tensrun")
        self.assertIsNone(reloaded.remove_from_config(root / "models"))
        self.assertEqual((root / "conf/tenstag/config.toml").read_text(), "defaults = false\n")
        with self.assertRaises(tenstag.ConfigError):
            reloaded.add_to_config(tenstag.Location.folder("relative"))


if __name__ == "__main__":
    unittest.main()
