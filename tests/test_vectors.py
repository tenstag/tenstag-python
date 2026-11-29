"""The tenstag specification's test vectors, run against this implementation.

tests/vectors/ are copies of the specification's specs/test-vectors/ at the commit spec-pin.toml names: the
fingerprint (fingerprint.json), tags (tags.json), tag files (tag-store.json), store digests (store-digests.json), and
the hand-written cases of the configuration, listing and names documents. tenstag-rust runs the same files.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import tenstag  # noqa: E402
from tenstag import _fingerprint, _tags  # noqa: E402

VECTORS = Path(__file__).resolve().parent / "vectors"


def vectors(name: str):
    return json.loads((VECTORS / name).read_text(encoding="utf-8"))


def content(seed: int, size: int) -> bytes:
    """A generated test file's bytes: tenstag tools/reference.py `content`."""
    out = bytearray()
    i = 0
    while len(out) < size:
        out += hashlib.sha256(seed.to_bytes(8, "little") + i.to_bytes(8, "little")).digest()
        i += 1
    return bytes(out[:size])


class Folder(unittest.TestCase):
    def folder(self) -> Path:
        path = Path(tempfile.mkdtemp(prefix="tenstag-test-"))
        self.addCleanup(shutil.rmtree, path, True)
        return Path(os.path.realpath(path))


def at(text: str, root: Path) -> str:
    return text.replace("{root}", str(root))


def build(files, root: Path) -> bool:
    """A case's files under `root`; False when one needs what this system lacks (a link off Unix)."""
    for file in files:
        path = root / file["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if "size" in file:
            path.write_bytes(bytes(file["size"]))
        elif "text" in file:
            path.write_text(at(file["text"], root), encoding="utf-8")
        elif "json" in file:
            path.write_text(at(json.dumps(file["json"]), root), encoding="utf-8")
        elif "link" in file:
            if sys.platform == "win32":
                return False
            os.symlink(file["link"], path)
    return True


def rel(path: Path, root: Path) -> str:
    try:
        return "/".join(Path(path).relative_to(root).parts)
    except ValueError:
        return str(path)


class Fingerprint(Folder):
    def test_splitmix64_is_the_published_generator(self):
        v = vectors("fingerprint.json")["splitmix64"]
        rng = _fingerprint._splitmix64(v["seed"])
        self.assertEqual([str(next(rng)) for _ in v["first"]], v["first"])

    def test_every_file_vector_gives_its_identity(self):
        folder = self.folder()
        for v in vectors("fingerprint.json")["files"]:
            with self.subTest(v["name"]):
                data = bytearray(content(v["seed"], v["size"]))
                if "edit" in v:
                    data[v["edit"]["offset"]] = v["edit"]["byte"]
                path = folder / "file"
                path.write_bytes(data)
                self.assertEqual(tenstag.fingerprint_file(path), v["identity"])
                if "samples" in v:
                    offsets = _fingerprint.sample_offsets(v["size"])
                    self.assertEqual(offsets[:4], v["samples"]["first"])
                    self.assertEqual(offsets[-4:], v["samples"]["last"])

    def test_sets_and_members(self):
        v = vectors("fingerprint.json")
        for case in v["sets"]:
            self.assertEqual(_fingerprint.set_identity(case["members"]), case["identity"], case["why"])
        for case in v["members"]:
            self.assertEqual(_fingerprint.is_member(case["name"]), case["member"], case["name"])

    def test_store_digests(self):
        root = self.folder()
        for case in vectors("store-digests.json")["paths"]:
            with self.subTest(case["why"]):
                path = root / case["path"].lstrip("/")
                for beside in case["beside"]:
                    (path.parent.parent / beside).mkdir(parents=True, exist_ok=True)
                self.assertEqual(_fingerprint.store_sha256(str(path)), case["sha256"])


class TagVectors(Folder):
    def test_tags_parse(self):
        for case in vectors("tags.json")["parse"]:
            with self.subTest(case["text"]):
                if "error" in case:
                    with self.assertRaises(tenstag.TagError):
                        tenstag.parse_tag(case["text"])
                else:
                    self.assertEqual(tenstag.parse_tag(case["text"]), (case["key"], case["value"]))

    def test_owner_names_and_versions(self):
        v = vectors("tags.json")
        for case in v["owners"]:
            self.assertEqual(tenstag.is_owner(case["name"]), case["owner"], case["name"])
        for case in v["versions"]:
            tags = tenstag.Tags({"me": tenstag.OwnerTags(case["written"], {"k": None})}, ("me", case["reading"]))
            self.assertEqual(tags.has("k"), case["sees"], case)
            self.assertTrue(tags.of("me").has("k"))

    def test_value_sets_and_replacing(self):
        v = vectors("tags.json")
        for case in v["value_set"]:
            got = sorted(tenstag.value_set(case["value"])) if case["value"] is not None else []
            self.assertEqual(got, case["set"], case["value"])
        tags = tenstag.OwnerTags()
        for step in v["replace"]:
            _tags.apply(tags, step["set"])
            self.assertEqual(dict(tags.items()), step["tags"], step["set"])

    def test_tag_files_are_read_as_the_specification_says(self):
        store = _tags.Store(self.folder())
        store.folder.mkdir(parents=True)
        for case in vectors("tag-store.json")["files"]:
            with self.subTest(case["why"]):
                path = store.folder / f"{case['name']}.json"
                path.write_text(case["text"], encoding="utf-8")
                kind, owners, _ = store._read(path, case["name"])
                got = ({o: {"version": t.version, "tags": dict(t.items())} for o, t in owners.items()}
                       if kind == "good" else None)
                self.assertEqual(got, case["tags"])


class Configuration(Folder):
    def test_configuration_cases(self):
        for case in vectors("configuration.json")["cases"]:
            platform = case["platform"]
            if (platform == "linux" and not sys.platform.startswith("linux")) or (
                    platform == "unix" and sys.platform == "win32"):
                continue
            with self.subTest(case["why"]):
                root = self.folder()
                if not build(case["files"], root):
                    continue
                env = tenstag.Environment({k: at(v, root) for k, v in case["env"].items()})
                if case.get("error"):
                    with self.assertRaises(tenstag.ConfigError):
                        tenstag.Locations.load(env)
                    continue
                locations = tenstag.Locations.load(env)
                got = []
                for location, want in zip(locations.read, case["read"] + [None] * len(locations.read)):
                    row = {"path": str(location.path), "kind": location.kind.value, "depth": location.depth}
                    for key in ("min_size", "added_by", "added"):
                        if want is not None and key in want:
                            row[key] = getattr(location, key)
                    got.append(row)
                want = [json.loads(at(json.dumps(r), root)) for r in case["read"]]
                self.assertEqual(got, want)
                if "names" in case:
                    self.assertEqual(locations.names, case["names"])
                if "cache" in case:
                    self.assertEqual(str(locations.cache), at(case["cache"], root))


class ConfigWriting(Folder):
    def test_config_writing_cases(self):
        from tenstag import _config_write

        data = vectors("config-writing.json")
        for case in data["cases"]:
            if case["platform"] == "unix" and sys.platform == "win32":
                continue
            with self.subTest(case["why"]):
                root = self.folder()
                toml_root = str(root).replace("\\", "\\\\").replace('"', '\\"')
                text = lambda t: None if t is None else t.replace("{root}", toml_root)  # noqa: E731
                file = root / case["file"]
                if case["before"] is not None:
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_bytes(text(case["before"]).encode("utf-8"))
                env = tenstag.Environment({k: at(v, root) for k, v in case["env"].items()})
                change = json.loads(at(json.dumps(case["change"]), root))

                def run():
                    if "add" in change:
                        a = change["add"]
                        location = tenstag.Location.new(a["path"], tenstag.Kind(a.get("kind", "directory")),
                                                        depth=a.get("depth"), min_size=a.get("min_size"))
                        added, where = _config_write.add(env, location, a.get("added_by"), now=data["now"])
                        return {"added" if added else "listed": row(where)}
                    if "remove" in change:
                        removed = _config_write.remove(env, change["remove"])
                        return {"removed": None if removed is None else row(removed)}
                    _config_write.set_defaults(env, change["defaults"])
                    return {}

                def row(location):
                    out = {"path": str(location.path), "kind": location.kind.value, "depth": location.depth,
                           "added_by": location.added_by, "added": location.added}
                    if location.min_size != tenstag.DEFAULT_MIN_SIZE:
                        out["min_size"] = location.min_size
                    return out

                if case.get("error"):
                    with self.assertRaises(tenstag.ConfigError):
                        run()
                    after = text(case["before"])
                else:
                    self.assertEqual(run(), json.loads(at(json.dumps(case["result"]), root)))
                    after = text(case["after"])
                self.assertEqual(file.read_text(encoding="utf-8") if file.exists() else None, after)
                self.assertEqual([p.name for p in file.parent.glob("*.tmp-*")] if file.parent.exists() else [], [])


class Listing(Folder):
    def test_listing_and_names_cases(self):
        for case in vectors("listing.json")["cases"]:
            with self.subTest(case["why"]):
                root = self.folder()
                if not build(case["files"], root):
                    continue
                locations = tenstag.Locations.bare(tenstag.Environment({"TENSTAG_CACHE_DIR": str(root / ".cache")}))
                for l in case["locations"]:
                    locations.add(tenstag.Location.new(root / l["path"], tenstag.Kind(l["kind"]),
                                                       depth=l.get("depth"), min_size=l.get("min_size")))
                locations.names = dict(case.get("names", {}))
                library = tenstag.Library(locations)
                got = []
                for e in library.entries():
                    row = {"id": e.id, "format": e.format.value, "quant": e.quant, "bytes": e.bytes,
                           "path": rel(e.path, root), "files": [rel(f, root) for f in e.files()]}
                    if e.hub is not None:
                        row["hub"] = {"repo": e.hub.repo, "commit": e.hub.commit, "refs": list(e.hub.refs),
                                      "file": e.hub.file}
                    if e.parts:
                        row["parts"] = [rel(p, root) for p in e.parts]
                    if e.note:
                        row["note"] = e.note
                    if e.role is not None:
                        row["role"] = e.role.value
                    if e.stored_with:
                        row["stored_with"] = list(e.stored_with)
                    got.append(row)
                want = [json.loads(at(json.dumps(e), root)) for e in case["entries"]]
                for g, w in zip(got, want):
                    self.assertEqual(g, w)
                self.assertEqual([g["id"] for g in got], [w["id"] for w in want])
                for r in case["resolve"]:
                    name = at(r["name"], root)
                    if "error" in r:
                        error = tenstag.NotFound if r["error"] == "not found" else tenstag.Ambiguous
                        with self.assertRaises(error, msg=name):
                            library.resolve(name)
                    else:
                        entry = library.resolve(name)
                        self.assertEqual(entry.id, at(r["id"], root), name)
                        if "format" in r:
                            self.assertEqual(entry.format.value, r["format"], name)

    def test_repository_names(self):
        for case in vectors("names.json")["names"]:
            got = tenstag.HubRef.parse(case["name"])
            if case["repo"] is None:
                self.assertIsNone(got, case["name"])
            else:
                self.assertEqual((got.repo, got.quant, got.revision), (case["repo"], case["quant"], case["revision"]),
                                 case["name"])


if __name__ == "__main__":
    unittest.main()
