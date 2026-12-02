"""Upload a release archive to Zenodo as a new record, or as a new version of an existing one.

Configuration comes from environment variables, set by .github/workflows/zenodo.yml:

    ZENODO_TOKEN          personal access token (scopes: deposit:write, deposit:actions)
    ZENODO_SANDBOX        "true" to use sandbox.zenodo.org instead of zenodo.org
    ZENODO_DEPOSITION_ID  id of any earlier version of the record; empty creates a new record
    ZENODO_PUBLISH        "true" to publish; otherwise the draft is left on Zenodo for review
    ACCESS_RIGHT          open | embargoed | restricted | closed
    EMBARGO_DATE          YYYY-MM-DD, required when ACCESS_RIGHT is embargoed
    ACCESS_CONDITIONS     text shown to requesters, required when ACCESS_RIGHT is restricted
    VERSION               version string, e.g. the git tag
    ARCHIVE               path of the file to upload
    METADATA              path of the base metadata JSON (.zenodo.json)
"""

import json
import os
import sys
from pathlib import Path

import requests

ACCESS_RIGHTS = {"open", "embargoed", "restricted", "closed"}


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def flag(name: str) -> bool:
    return env(name).lower() in {"true", "1", "yes"}


def check(response: requests.Response) -> dict:
    if not response.ok:
        sys.exit(f"Zenodo API error {response.status_code} on {response.request.method} "
                 f"{response.url}:\n{response.text}")
    return response.json() if response.content else {}


def build_metadata() -> dict:
    metadata = json.loads(Path(env("METADATA", ".zenodo.json")).read_text())
    access_right = env("ACCESS_RIGHT", "closed")
    if access_right not in ACCESS_RIGHTS:
        sys.exit(f"ACCESS_RIGHT must be one of {sorted(ACCESS_RIGHTS)}, got {access_right!r}")
    metadata["access_right"] = access_right
    metadata["version"] = env("VERSION")

    if access_right == "embargoed":
        if not env("EMBARGO_DATE"):
            sys.exit("EMBARGO_DATE (YYYY-MM-DD) is required for an embargoed record")
        metadata["embargo_date"] = env("EMBARGO_DATE")
    if access_right == "restricted":
        if not env("ACCESS_CONDITIONS"):
            sys.exit("ACCESS_CONDITIONS is required for a restricted record")
        metadata["access_conditions"] = env("ACCESS_CONDITIONS")
    if access_right in {"restricted", "closed"}:
        # Zenodo only accepts a license on open and embargoed records.
        metadata.pop("license", None)
    return metadata


def main() -> None:
    base = "https://sandbox.zenodo.org/api" if flag("ZENODO_SANDBOX") else "https://zenodo.org/api"
    print(f"Using {base} (ZENODO_SANDBOX={env('ZENODO_SANDBOX')!r})")
    if not env("ZENODO_TOKEN"):
        sys.exit("ZENODO_TOKEN is not set")
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {env('ZENODO_TOKEN')}"

    metadata = build_metadata()
    archive = Path(env("ARCHIVE"))

    previous = env("ZENODO_DEPOSITION_ID")
    if previous:
        # A new version starts as a draft holding the previous version's files; drop them.
        result = check(session.post(f"{base}/deposit/depositions/{previous}/actions/newversion"))
        draft = check(session.get(result["links"]["latest_draft"]))
        for old_file in draft.get("files", []):
            check(session.delete(old_file["links"]["self"]))
        print(f"Created new version draft {draft['id']} of record {previous}")
    else:
        draft = check(session.post(f"{base}/deposit/depositions", json={}))
        print(f"Created new record draft {draft['id']}")

    with archive.open("rb") as handle:
        check(session.put(f"{draft['links']['bucket']}/{archive.name}", data=handle))
    print(f"Uploaded {archive.name} ({archive.stat().st_size} bytes)")

    check(session.put(draft["links"]["self"], json={"metadata": metadata}))
    print(f"Set metadata: access_right={metadata['access_right']}, version={metadata['version']}")

    if flag("ZENODO_PUBLISH"):
        published = check(session.post(draft["links"]["publish"]))
        print(f"Published: {published['links']['html']}  DOI: {published.get('doi')}")
        print(f"Set the ZENODO_DEPOSITION_ID variable to {published['id']} (if not set) "
              "so the next release becomes a new version of this record.")
    else:
        print(f"Draft left unpublished for review: {draft['links']['html']}")


if __name__ == "__main__":
    main()
