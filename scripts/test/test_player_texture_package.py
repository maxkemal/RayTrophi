import hashlib
from pathlib import Path
import json
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from player_texture_package import HEADER, MAGIC, VARIANT, parse_rtdds, validate_player_package
from test_texture_cache_audit import make_dds


def make_rtdds(width=1, height=1, texture_type=3, dxgi=80, channel=1):
    dds = make_dds(width, height, dxgi)
    body = HEADER.pack(MAGIC, width, height, 0, 1)
    body += VARIANT.pack(texture_type, dxgi, channel, len(dds)) + dds
    return body + hashlib.sha256(body).digest()


def write_project(folder, records, extra=None):
    project = Path(folder) / "Player.rtp"
    project.write_text('{"player_texture_package":1}', encoding="utf-8")
    blob = bytearray()
    textures = []
    for name, record in records:
        offset = len(blob)
        blob.extend(record)
        _, width, height, _, _ = HEADER.unpack_from(record)
        textures.append({"mode": "embed", "format": ".rtdds", "offset": offset,
                         "width": width, "height": height,
                         "size": len(record), "original_name": name})
    if extra:
        textures.extend(extra)
    Path(str(project) + ".bin").write_bytes(blob)
    Path(str(project) + ".shared").write_text(
        json.dumps({"textures": textures}), encoding="utf-8")
    return project


class TestPlayerTexturePackage(unittest.TestCase):
    def test_overwrite_contract(self):
        src = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source/src"
        export = (src / "Api/RtApiPlayerProject.cpp").read_text(encoding="utf-8")
        self.assertIn('previous.value("player_texture_package", 0) != 1', export)
        self.assertIn("fs::equivalent(source, target)", export)
        self.assertIn("!owned.count(relative)", export)
        self.assertIn("fs::last_write_time(path) != timestamp", export)
        self.assertLess(export.index("moveFile(it->target, it->backup)"),
                        export.index("moveFile(item.pending, item.target)"))
        self.assertIn("moveFile(item.backup, item.target)", export)
        self.assertLess(export.index("PlayerTextureBin::validate("), export.index("files.publish()"))
        self.assertIn('optionalBool(params, "overwrite", false)',
                      (src / "Api/RtIpc.cpp").read_text(encoding="utf-8"))
        self.assertIn('py::arg("overwrite") = false',
                      (src / "Api/RtPython.cpp").read_text(encoding="utf-8"))
        menu = (src / "UI/PlayerProjectSaveMenu.h").read_text(encoding="utf-8")
        self.assertIn("SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR", menu)

    def test_shelter_must_keep_packed_rgb(self):
        with tempfile.TemporaryDirectory() as folder:
            project = write_project(folder, [("field.png", make_rtdds()),
                                             ("stone.png", make_rtdds())])
            root = json.loads(project.read_bytes())
            root["world"] = {"atmosphere": {"clouds": {"shelter_material_id": 7}}}
            project.write_text(json.dumps(root), encoding="utf-8")
            path = Path(str(project) + ".shared")
            shared = json.loads(path.read_bytes())
            shared["materials"] = {"materials": [
                {"id": 7, "roughnessProperty": {"texture": "field.png"},
                 "roughnessTexChannel": 1}]}
            path.write_text(json.dumps(shared), encoding="utf-8")
            report = validate_player_package(project)
            self.assertFalse(report["valid"])
            self.assertIn("lossless RGB", report["errors"][0]["error"])

    def test_color_and_opacity_share_one_record(self):
        color = bytearray(make_dds(7, 5, 83))
        color[84:88] = b"DX10"
        color[128:128] = struct.pack("<5I", 99, 3, 0, 1, 0)
        alpha = make_dds(7, 5, 80)
        body = HEADER.pack(MAGIC, 7, 5, 1, 2)
        body += VARIANT.pack(1, 99, 0, len(color)) + color
        body += VARIANT.pack(8, 80, 3, len(alpha)) + alpha
        record = body + hashlib.sha256(body).digest()
        parsed = parse_rtdds(record)
        self.assertEqual([v["channel"] for v in parsed["variants"]], [0, 3])
        self.assertEqual([v["mips"] for v in parsed["variants"]], [3, 3])
        with tempfile.TemporaryDirectory() as folder:
            project = write_project(folder, [("leaf.png", record)])
            self.assertTrue(validate_player_package(project)["valid"])
            with Path(str(project) + ".bin").open("ab") as stream:
                stream.write(b"stale-source-data")
            self.assertFalse(validate_player_package(project)["valid"])

    def test_production_registration(self):
        import xml.etree.ElementTree as ET
        root = Path(__file__).resolve().parents[2] / "RayTrophiStudio"
        for product in ("Player", "Studio"):
            tree = ET.parse(root / f"RayTrophi{product}.vcxproj")
            sources = [node.get("Include", "").replace(chr(92), "/").split("/")[-1]
                       for node in tree.findall(".//{*}ClCompile")]
            self.assertEqual(sources.count("PlayerTextureBin.cpp"), 1)
            self.assertEqual(sources.count("RtApiPlayerProject.cpp"), int(product == "Studio"))
        src = root / "source/src"
        self.assertIn('root["player_texture_package"].error()',
                      (src / "Core/ProjectManager.cpp").read_text(encoding="utf-8"))
        self.assertIn("PlayerTextureBin::resolve", (src / "Utils/TextureCompressionCache.cpp")
                      .read_text(encoding="utf-8"))
        self.assertIn("PlayerTextureBin::decode", (src / "Core/FastEmbeddedTextureCache.cpp")
                      .read_text(encoding="utf-8"))
        for name in ("RtIpc.cpp", "RtPython.cpp"):
            self.assertIn("rtapi::savePlayerProject(", (src / "Api" / name).read_text(encoding="utf-8"))

    def test_valid_record_and_full_mips(self):
        record = make_rtdds(7, 5, 3, 80)
        parsed = parse_rtdds(record)
        self.assertEqual(parsed["variants"][0]["mips"], 3)
        with tempfile.TemporaryDirectory() as folder:
            report = validate_player_package(write_project(folder, [("rough.png", record)]))
            self.assertTrue(report["valid"])
            self.assertEqual(report["rtdds_entries"], 1)

    def test_digest_and_range_are_rejected(self):
        record = bytearray(make_rtdds())
        record[-1] ^= 1
        with tempfile.TemporaryDirectory() as folder:
            project = write_project(folder, [("bad.png", bytes(record))])
            report = validate_player_package(project)
            self.assertFalse(report["valid"])
            self.assertIn("SHA-256", report["errors"][0]["error"])
            project = write_project(folder, [("bad.png", make_rtdds())])
            shared = json.loads(Path(str(project) + ".shared").read_text())
            shared["textures"][0]["size"] += 3
            Path(str(project) + ".shared").write_text(json.dumps(shared))
            self.assertFalse(validate_player_package(project)["valid"])

    def test_role_format_and_duplicate_range_rules(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = make_rtdds(texture_type=2, dxgi=80, channel=0)
            report = validate_player_package(write_project(folder, [("normal.png", bad)]))
            self.assertFalse(report["valid"])
            first = make_rtdds()
            project = write_project(folder, [("same.png", first)])
            shared = json.loads(Path(str(project) + ".shared").read_text())
            shared["textures"].append(dict(shared["textures"][0], original_name="alias.png"))
            Path(str(project) + ".shared").write_text(json.dumps(shared))
            report = validate_player_package(project)
            self.assertTrue(report["valid"])
            self.assertEqual(report["deduplicated_intervals"], 1)
            shared["textures"][1]["offset"] = 0
            shared["textures"][1]["size"] = len(first) - 1
            Path(str(project) + ".shared").write_text(json.dumps(shared))
            self.assertFalse(validate_player_package(project)["valid"])

    def test_non_rtdds_entries_remain_source_formats(self):
        with tempfile.TemporaryDirectory() as folder:
            body = make_rtdds()
            project = write_project(folder, [("rough.png", body)], [
                {"mode": "embed", "format": ".png", "original_name": "source.png",
                 "offset": len(body), "size": 4},
            ])
            with Path(str(project) + ".bin").open("ab") as stream:
                stream.write(b"\x89PNG")
            report = validate_player_package(project)
            self.assertTrue(report["valid"])
            self.assertEqual(report["rtdds_entries"], 1)
            manifest = Path(str(project) + ".shared")
            manifest.write_text(manifest.read_text().replace("source.png", "rough.png"))
            self.assertFalse(validate_player_package(project)["valid"])

    def test_custom_channel_and_missing_marker(self):
        with self.assertRaisesRegex(ValueError, "channel"):
            parse_rtdds(make_rtdds(channel=0))
        with tempfile.TemporaryDirectory() as folder:
            project = write_project(folder, [("test", make_rtdds())])
            project.write_text("{}")
            with self.assertRaisesRegex(ValueError, "not a version"):
                validate_player_package(project)


if __name__ == "__main__":
    unittest.main()
