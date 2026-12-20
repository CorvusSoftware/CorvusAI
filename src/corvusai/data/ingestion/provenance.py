"""Content fingerprints for source and normalized text integrity."""

from hashlib import sha256


def content_sha256(content: bytes) -> str:
    return sha256(content).hexdigest()


def is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )
