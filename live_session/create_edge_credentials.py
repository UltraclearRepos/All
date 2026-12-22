"""Create a new edge credentials file using a token read from standard input."""

import argparse
import json
import os
import re
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device_id")
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", args.device_id):
        parser.error("device ID must contain only letters, digits, dot, underscore or hyphen")
    token = sys.stdin.read()
    if not token:
        parser.error("no token was provided on standard input")
    args.file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        fd = os.open(args.file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        parser.error("credentials file already exists; refusing to overwrite it")
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        json.dump({args.device_id: token}, file)
        file.write("\n")
    print(f"Created credentials file for {args.device_id}: {args.file}")


if __name__ == "__main__":
    main()
