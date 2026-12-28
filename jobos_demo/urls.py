"""Milestone 3: conservative URL canonicalization for dedupe.

Only strips characters/params that are safe by construction: scheme/host
casing, a bare fragment, and a small explicit set of known tracking params
(plus the `utm_` family). Never touches unrecognized query params -- some
ATS/application URLs use query params as the real job identifier (e.g.
Greenhouse `gh_jid`), and blindly stripping them would silently merge
distinct application targets.
"""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_LINKEDIN_JOB_PATH_RE = re.compile(r"^/jobs/view/(?:[^/]*-)?(\d+)/?$")

#: Interchangeable Greenhouse board hosts -- same board, same job ids.
#: JobNet serves one board on two hosts: the site (`www.`) and the application
#: host (`app1.`) its own alert emails link to. One board, one `positionid`.
_JOBNET_HOST_ALIASES = {"app1.jobnet.co.il", "www.jobnet.co.il", "jobnet.co.il"}

_GREENHOUSE_HOST_ALIASES = {
    "boards.greenhouse.io",
    "job-boards.greenhouse.io",
    "job-boards.eu.greenhouse.io",
    "boards.eu.greenhouse.io",
}

_TRACKING_PARAM_NAMES = {
    "refid",
    "trackingid",
    "ebp",
    "lipi",
    "originaltype",
    "originalsubdomain",
    "sharemedium",
    "lever-source",
    "lever-origin",
    "trkinfo",
    "gh_src",
    "source",
    "ref",
    "referrer",
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "igshid",
    "li_source",
    "trk",
    # Known cache-buster, telemetry, and application-mode switches.
    "t",
    "gtm_latency",
    "autosendcv",
}


def _is_tracking_param(key: str) -> bool:
    lowered = key.casefold()
    return lowered.startswith("utm_") or lowered in _TRACKING_PARAM_NAMES


def canonicalize_job_url(url: str) -> str:
    """Milestone 2.5 URL identity for cross-source dedupe.

    Builds on `canonicalize_url` (which never touches unrecognized params) and
    additionally normalizes shapes that only ever differ cosmetically across
    sources: a trailing slash, a default port, and LinkedIn's per-impression
    tracking query string on `/jobs/view/<id>` links. Job-identifying params
    (Greenhouse `gh_jid`, Ashby `ashby_jid`, AllJobs `JobID`, ...) survive.
    """
    if not url or not url.strip():
        return ""
    base = canonicalize_url(url)
    parts = urlsplit(base)

    netloc = parts.netloc
    if netloc.endswith(":80") and parts.scheme == "http":
        netloc = netloc[:-3]
    elif netloc.endswith(":443") and parts.scheme == "https":
        netloc = netloc[:-4]

    path = parts.path
    query = parts.query

    # Greenhouse serves the SAME board on several hosts (`boards.`, the newer
    # `job-boards.`, and the EU `job-boards.eu.`). They are one application
    # target with one id, so the host is folded to a single canonical form --
    # otherwise the identical vacancy shows up two or three times purely
    # because different sources link to different hosts.
    if netloc in _GREENHOUSE_HOST_ALIASES:
        netloc = "boards.greenhouse.io"
    elif netloc in _JOBNET_HOST_ALIASES:
        netloc = "www.jobnet.co.il"

    if netloc == "linkedin.com" or netloc.endswith(".linkedin.com"):
        match = _LINKEDIN_JOB_PATH_RE.match(path)
        if match:
            return urlunsplit(
                (parts.scheme, netloc, f"/jobs/view/{match.group(1)}", "", "")
            )

    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/") or "/"

    return urlunsplit((parts.scheme, netloc, path, query, ""))


def canonicalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()

    kept_params = list(
        dict.fromkeys(  # dedupe exact (key, value) repeats, never differing values
            (k, v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if not _is_tracking_param(k)
        )
    )
    kept_params.sort(key=lambda kv: (kv[0], kv[1]))
    query = urlencode(kept_params, doseq=True)

    # Fragments carry no application-target identity for the ATSes we support
    # (Greenhouse/Lever/Ashby/manual); dropped unconditionally for stability.
    return urlunsplit((scheme, netloc, parts.path, query, ""))
