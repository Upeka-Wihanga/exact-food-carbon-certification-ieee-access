"""Check the pinned Windows dependency archives and extract them into a new folder."""

import argparse
from pathlib import Path
from hashlib import file_digest
from zipfile import ZipFile


DEPENDENCIES = {
    "bound.zip": "8c60b9c8793d5ed349bbecaa08b34d1630933fc28af1dec8e0ccc17f7be57a65",
    "java-xadd.zip": "d4c381ae6d8b23b7212dd834962f53f810ec389bf559cd574fbc717667fc63bb",
    "jdk.zip": "364901796b376c427b4a0ff1caebc7ed37c0b055d6a1846b2e2258fc3b166683",
    "kotlin.zip": "eb7b68e01029fa67bc8d060ee54c12018f2c60ddc438cf21db14517229aa693b",
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, help="Folder containing the four archives in the replay guide")
    parser.add_argument("output", type=Path, help="New prerequisite directory")
    args = parser.parse_args()
    for name, checksum in DEPENDENCIES.items():
        with (args.archives / name).open("rb") as handle:
            if file_digest(handle, "sha256").hexdigest() != checksum:
                raise ValueError(f"Dependency checksum differs: {name}")
    args.output.mkdir()
    for name in DEPENDENCIES:
        with ZipFile(args.archives / name) as archive:
            archive.extractall(args.output)
