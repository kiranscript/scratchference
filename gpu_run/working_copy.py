"""Pack the working copy for upload: what git sees in the repo, as it is on disk now, uncommitted changes included.

That leaves out `.git`, everything git ignores (so `.venv` and earlier runs' results), anything outside the repo, and
files that look like credentials.
"""

import fnmatch
import io
import subprocess
import tarfile
from pathlib import Path

# The archive's member naming the run it was packed for.
RUN_ID_NAME = "RUN_ID"
PRIVATE_DIRECTORIES = {".git", ".venv", ".kaggle"}
CREDENTIAL_NAMES = (".env", ".env.*", "kaggle.json", "credentials.json", "access_token", "*.pem", "*.key")
# The repo is source and small fixtures. Far more than that is a file that shouldn't be uploaded.
MAX_BYTES = 50_000_000


def working_copy_files(root: Path) -> list[str]:
    """The files to upload, as paths relative to the repo's `root`."""
    listed = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split("\0")
    return sorted(name for name in set(listed) if name and _uploadable(root, Path(name)))


def pack(root: Path, destination: Path, run_id: str) -> list[str]:
    """Write the working copy to a `.tar.gz` at `destination`, and return the files in it."""
    names = working_copy_files(root)
    sizes = {name: (root / name).stat().st_size for name in names}
    if sum(sizes.values()) > MAX_BYTES:
        largest = max(sizes, key=sizes.get)
        raise ValueError(
            f"the working copy is {sum(sizes.values()) / 1e6:.0f} MB, too large to be only the source: the largest "
            f"file is {largest}. Remove it or add it to .gitignore."
        )
    with tarfile.open(destination, "w:gz") as tar:
        for name in names:
            tar.add(root / name, name, recursive=False)
        member = tarfile.TarInfo(RUN_ID_NAME)
        member.size = len(run_id.encode())
        tar.addfile(member, io.BytesIO(run_id.encode()))
    return names


def _uploadable(root: Path, name: Path) -> bool:
    path = root / name
    # A deleted file is still listed. A link could lead anywhere, and so could a file under a linked directory.
    if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        return False
    if PRIVATE_DIRECTORIES.intersection(name.parts):
        return False
    return not any(fnmatch.fnmatch(name.name, pattern) for pattern in CREDENTIAL_NAMES)
