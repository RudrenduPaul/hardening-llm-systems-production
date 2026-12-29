"""ch04_prompt_hash_gate.py — Listing 4.9: Prompt-hash gate for DSPy/AdalFlow prompts."""

import hashlib
import hmac
import sys
from pathlib import Path


COMPILED_PROMPT_PATH = Path("prompts/system_prompt.json")
APPROVED_HASH_PATH = Path(".prompt-hashes/system_prompt.sha256")


def compute_sha256(path: Path) -> str:
    """Return the lowercase hex SHA-256 digest of the file at path."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_prompt_hash(
    prompt_path: Path = COMPILED_PROMPT_PATH,
    approved_hash_path: Path = APPROVED_HASH_PATH,
) -> int:
    """Check the compiled prompt against the approved hash. Returns an exit code."""
    if not prompt_path.exists():
        print(f"ERROR: compiled prompt not found at {prompt_path}", file=sys.stderr)
        return 1

    current_hash = compute_sha256(prompt_path)

    if not approved_hash_path.exists():
        # First run: write the approved hash and instruct the team to commit it.
        approved_hash_path.parent.mkdir(parents=True, exist_ok=True)
        approved_hash_path.write_text(current_hash + "\n", encoding="utf-8")
        print(f"INFO: No approved hash found. Wrote initial hash to {approved_hash_path}.",
              file=sys.stderr)
        return 1

    approved_hash = approved_hash_path.read_text(encoding="utf-8").strip().lower()
    if not hmac.compare_digest(current_hash, approved_hash):
        print(
            "ERROR: Prompt-compilation drift detected!\n"
            f"  Approved: {approved_hash[:12]}...\n"
            f"  Current:  {current_hash[:12]}...\n"
            f"  File:     {prompt_path}\n"
            "Open a PR for security review, then update "
            f"{approved_hash_path} once approved.",
            file=sys.stderr,
        )
        return 1

    print(f"OK: Compiled prompt hash matches approved baseline ({current_hash[:12]}...).")
    return 0


if __name__ == "__main__":
    sys.exit(verify_prompt_hash())
