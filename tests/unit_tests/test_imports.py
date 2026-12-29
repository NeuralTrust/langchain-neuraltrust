from __future__ import annotations

from typing import get_args

from langchain_neuraltrust import TrustGuardMiddleware
from langchain_neuraltrust import __all__ as exported

EXPECTED_ALL = [
    "TrustGuardAuthError",
    "TrustGuardBlockedError",
    "TrustGuardEntitlementError",
    "TrustGuardError",
    "TrustGuardMiddleware",
    "TrustGuardRequestError",
    "TrustGuardTransformError",
    "TrustGuardUnknownVerdictError",
    "TrustGuardUnreachableError",
    "TrustGuardVerdict",
    "__version__",
]


def test_all_exports_match() -> None:
    assert sorted(exported) == sorted(EXPECTED_ALL)


def test_version_matches_metadata() -> None:
    from importlib.metadata import version

    from langchain_neuraltrust import __version__

    assert __version__ == version("langchain-neuraltrust")


def test_public_names_are_importable() -> None:
    import langchain_neuraltrust as pkg

    for name in EXPECTED_ALL:
        assert hasattr(pkg, name)


def test_middleware_passes_two_type_arguments() -> None:
    # LangChain 1.0 to 1.2.8 rejects a third one, and the package fails to import.
    (base,) = TrustGuardMiddleware.__orig_bases__  # type: ignore[attr-defined]
    assert len(get_args(base)) == 2
