import xml.etree.ElementTree as ElementTree

from nrseabee.seg_post_processing import load_code_to_color, SEGMENTATION_STYLE_PATH


def test_missing_class_definition_file_skips_colors(tmp_path):
    assert load_code_to_color(None) is None
    assert load_code_to_color(tmp_path / "missing.csv") is None


def test_class_definition_file_gives_code_to_rgb(tmp_path):
    csv_path = tmp_path / "classes.csv"
    csv_path.write_text("code,colour\n1,#ff0000\n2,#00ff00\n")
    assert load_code_to_color(csv_path) == {1: (255, 0, 0), 2: (0, 255, 0)}


def test_segmentation_style_uses_annotation_v1_2_mapping():
    renderer = ElementTree.parse(SEGMENTATION_STYLE_PATH).find("./pipe/rasterrenderer")
    assert renderer.attrib["type"] == "paletted"
    entries = {
        int(entry.attrib["value"]): entry.attrib
        for entry in renderer.findall("./colorPalette/paletteEntry")
    }
    assert entries[11]["label"] == "ANGIO"
    assert entries[11]["color"] == "#a7fd67"
    assert entries[14]["label"] == "DEEP"
    assert entries[14]["color"] == "#14436a"
    assert entries[111010]["label"] == "ZOSMA"
    assert entries[0]["alpha"] == "0"
    assert entries[101011]["label"] == "ASCNO"
    assert entries[101011]["color"] == "#eed859"
    assert 99 not in entries
