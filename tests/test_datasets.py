import shutil
from pathlib import Path

from data.datasets import (BHSIG_BENGALI, BHSIG_HINDI, CEDAR, GENUINE, OPPOSITE_HAND, SIMPLE, SKILLED, UTSIG,
                           discover, parse_path)


def test_parsers_on_real_file_names():
    r = parse_path(Path("/x/CEDAR/full_org/original_12_3.png"))
    assert (r.dataset, r.person_id, r.kind, r.index) == (CEDAR, "cedar_012", GENUINE, 3)
    r = parse_path(Path("/x/full_forg/forgeries_7_24.png"))
    assert (r.person_id, r.kind) == ("cedar_007", SKILLED)
    r = parse_path(Path("/x/BHSig260-Bengali/1/B-S-1-G-01.tif"))
    assert (r.dataset, r.person_id, r.kind, r.index) == (BHSIG_BENGALI, "bhsig_b_001", GENUINE, 1)
    r = parse_path(Path("/x/BHSig260-Hindi/160/H-S-160-F-30.tif"))
    assert (r.dataset, r.person_id, r.kind) == (BHSIG_HINDI, "bhsig_h_160", SKILLED)
    r = parse_path(Path("/x/utsig/Forgery/Opposite Hand/9/2.tif"))
    assert (r.dataset, r.person_id, r.kind) == (UTSIG, "utsig_009", OPPOSITE_HAND)
    r = parse_path(Path("/kaggle/input/utsig/SigResize/Forgery/Simple/115/36.tif"))
    assert (r.person_id, r.kind, r.index) == ("utsig_115", SIMPLE, 36)
    r = parse_path(Path("/data/SigResize/Forgery/Skilled/3/6.tif"))
    assert (r.person_id, r.kind) == ("utsig_003", SKILLED)
    r = parse_path(Path("/data/SigResize/Genuine/61/13.tif"))
    assert (r.person_id, r.kind) == ("utsig_061", GENUINE)
    assert parse_path(Path("/x/notes.txt")) is None
    assert parse_path(Path("/x/random/photo.png")) is None


def test_discover_finds_all_and_ignores_other_files(fake_root):
    records, unrecognised = discover([fake_root])
    datasets = {r.dataset for r in records}
    assert datasets == {CEDAR, BHSIG_HINDI, BHSIG_BENGALI, UTSIG}
    # 6 persons x (6 genuine + 4 forged) per dataset, + 6 simple + 6 opposite-hand for UTSig
    assert len(records) == 4 * 6 * 10 + 12
    assert unrecognised == []  # README.txt is not an image, so not even listed


def test_nested_duplicate_copy_is_dropped(fake_root, tmp_path):
    root = tmp_path / "dup"
    shutil.copytree(fake_root / "cedar", root / "CEDAR")
    shutil.copytree(fake_root / "cedar", root / "CEDAR" / "CEDAR")  # Kaggle-style nested copy
    records, _ = discover([root])
    assert len(records) == 6 * 10
    assert len({r.key for r in records}) == len(records)


def test_discover_is_deterministic(fake_root):
    a, _ = discover([fake_root])
    b, _ = discover([fake_root])
    assert a == b


def test_misnamed_bhsig_file_uses_folder_and_is_reported(fake_root, tmp_path):
    from data.datasets import discover_with_report

    root = tmp_path / "bh"
    shutil.copytree(fake_root / "bhsig" / "Hindi", root)
    # person 2's genuine file wrongly named as person 3 (as in the real BHSig Hindi folder 123)
    src = root / "002" / "H-S-2-G-01.tif"
    src.rename(root / "002" / "H-S-3-G-01.tif")
    # keep the folder number as a plain integer, like the real dataset
    for d in root.iterdir():
        d.rename(root / str(int(d.name)))
    records, _, report = discover_with_report([root])
    assert len(report["relabelled"]) == 1
    assert report["conflicts"] == []
    ids = {r.key for r in records}
    assert "bhsig_h_002/genuine/001" in ids and "bhsig_h_003/genuine/001" in ids
