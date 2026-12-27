"""Read-only status inspection for a Colab terminal or private local directory."""

import argparse
from pathlib import Path

from .pipeline import PRIVATE, WORK
from .recovery import status


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["status"])
    cli.add_argument("roots", nargs="*", type=Path)
    args = cli.parse_args()
    for root in args.roots or [WORK, PRIVATE]:
        for row in status(root):
            i = row["identity"]
            print(
                root.name,
                i.get("precision", "fp32"),
                i["scope"],
                i.get("repeat"),
                i["backbone"],
                i["strategy"],
                row["status"],
                "source",
                row["source_updates"],
                "target",
                row["target_epochs"],
                "durable",
                row["durable"],
            )


if __name__ == "__main__":
    main()
