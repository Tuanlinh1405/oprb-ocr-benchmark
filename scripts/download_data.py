"""Download the public OPRB archives at the revision used in the report."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

REVISION = "c7ab9fdf2bf33f297bba62e4842d3e5094d11ec2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archives", nargs="*", metavar="ARCHIVE",
        help="Archive kinds to download. The default is gt and annots.",
    )
    args = parser.parse_args()
    kinds = args.archives or ("gt", "annots")
    if set(kinds) - {"gt", "annots", "img", "img_gt"}:
        parser.error("Choose from gt, annots, img, and img_gt.")
    for region in ("text", "nontext"):
        for kind in kinds:
            path = Path("test") / region / f"{kind}.tar.gz"
            hf_hub_download(
                "kpurkayastha/OPRB", path.as_posix(), repo_type="dataset",
                revision=REVISION, local_dir="data/OPRB",
            )


if __name__ == "__main__":
    main()
