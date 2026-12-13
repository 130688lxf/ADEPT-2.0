from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "assets" / "images"
ILLUSTRATIONS = ROOT / "assets" / "illustrations"


def png_dimensions(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


def test_only_user_supplied_photographs_are_bundled():
    expected = {"user_purple_nacre_shell.png", "user_mussel_pearl_composite.png"}
    assert expected.issubset({p.name for p in IMAGES.iterdir() if p.is_file()})
    assert png_dimensions(IMAGES / "user_purple_nacre_shell.png") == (795, 571)
    assert png_dimensions(IMAGES / "user_mussel_pearl_composite.png") == (432, 384)
    forbidden = {"adept_hero.webp", "genomic_network.webp", "hyriopsis_purple_nacre_shell.webp", "pearl_insertion_detail.webp"}
    assert not (forbidden & {p.name for p in IMAGES.iterdir()})
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "!assets/images/user_purple_nacre_shell.png" in gitignore
    assert "!assets/images/user_mussel_pearl_composite.png" in gitignore


def test_original_vector_illustrations_are_available():
    required = {"rice.svg", "pig.svg", "cattle.svg", "dna.svg", "upload.svg", "report.svg"}
    assert required.issubset({p.name for p in ILLUSTRATIONS.iterdir()})
    for name in required:
        content = (ILLUSTRATIONS / name).read_text(encoding="utf-8")
        assert "<svg" in content and "viewBox=" in content


def test_app_uses_contained_user_images_and_guided_tabs():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'image_data_uri("user_purple_nacre_shell.png")' in app
    assert "object-fit:contain" in app
    assert "01 · Phenotype" in app and "04 · Validate data" in app
    assert "01 · Upload & configure" in app and "02 · Results & merge" in app
    assert "on_click=set_page" in app
    assert "def genotype_input_exists" in app
