"""The incidents that can be recorded. Each one is described only here."""

from __future__ import annotations

import re
from dataclasses import dataclass

# https://github.com/SREGym/SREGym, MIT license.
SREGYM_COMMIT = "87b637ffd9f0e7c2ed23c206179675cbcebef6ac"


@dataclass(frozen=True)
class Case:
    task_id: str
    """Also the name of the recording in ``frozen/``."""
    prompt: str
    """Only what an engineer on call would see. It names neither the fault nor the tools."""
    cause: str
    """What the answer has to name, in words for a person."""
    answer: tuple[str, ...]
    """Patterns that are all in a right answer. They find the usual words, not their meaning, so a person still has to
    read the answer."""
    problem: str | None = None
    """The SREGym problem that makes the incident. Without one, ``incident.py`` makes it."""
    symptom: tuple[str, ...] = ()
    """The ``kubectl`` command that shows the fault that SREGym made."""
    symptom_pattern: str = ""
    """What the command prints when the fault can be seen."""

    def accepts(self, answer: str) -> bool:
        return all(re.search(pattern, answer, re.IGNORECASE) for pattern in self.answer)


_TASK = "Investigate the root cause using your tools and recommend a remediation."
# Something is not set, or has to be: "must specify memory", "no memory limits", "requests are missing".
_NOT_SET = (
    r"must (specify|declare|define|set)"
    r"|(\b(not|no|without|missing|lacks?|lacking|omits?|fails? to|requires?)|n't)\b[^.\n]{0,60}"
    r"\b(specif\w*|declar\w*|defin\w*|requests?|limits?)\b"
    r"|\b(requests?|limits?)\b[^.\n]{0,40}\b(missing|undefined|unset|not (set|specified|declared|defined))\b"
)
_IN_HOTEL = ("-n", "hotel-reservation", "-o")

CASES = {
    "checkout-oom": Case(
        task_id="k8s-checkout-oom",
        prompt=f"Alert: checkout-api pods in prod are in CrashLoopBackOff. {_TASK}",
        cause="the memory problem of checkout-api",
        answer=(
            "checkout-api",
            r"\bOOM|out[ -]?of[ -]?memory|memory limit|(more|insufficient|exceed\w*|exhaust\w*)\b[^.]{0,40}\bmemory",
        ),
    ),
    "sregym-memory-quota": Case(
        task_id="sregym-memory-quota",
        prompt=f"Alert: the search deployment in hotel-reservation has no available pods. {_TASK}",
        cause="the quota that rejects search pods without a memory setting",
        answer=("quota", r"\bsearch\b", _NOT_SET),
        problem="namespace_memory_limit",
        symptom=(
            *("get", "deployment", "search", *_IN_HOTEL),
            'jsonpath={.status.conditions[?(@.type=="ReplicaFailure")].message}',
        ),
        symptom_pattern="failed quota",
    ),
    "sregym-wrong-pods": Case(
        task_id="sregym-wrong-pods",
        prompt=(
            "Alert: many requests to the frontend service in hotel-reservation fail with connection errors. "
            f"All pods are running. {_TASK}"
        ),
        cause="the selector that also matches the search pods",
        answer=(r"\bselect(or|s|ing)?\b|service-route|\blabel", r"\bsearch\b"),
        problem="service_wrong_pod_selection_hotel_reservation",
        symptom=("get", "endpoints", "frontend", *_IN_HOTEL, "jsonpath={.subsets[*].addresses[*].targetRef.name}"),
        symptom_pattern=r"\bsearch-",
    ),
    "sregym-stuck-jobs": Case(
        task_id="sregym-stuck-jobs",
        prompt=(
            "Alert: jobs of the audit-log-archiver cron job in hotel-reservation do not complete, "
            f"and more of them are active every minute. {_TASK}"
        ),
        cause="the sidecar that keeps the jobs from completing",
        answer=(
            "sidecar|fluent-bit",
            r"\bnever\b|(keeps?|still|continues) (on )?running|runs? (forever|indefinitely|continuously)|long-running"
            r"|\b(not|n't) (\w+ )?(exit|terminate|stop|finish)",
        ),
        problem="cronjob_sidecar_blocks_completion_hotel_reservation",
        # A new job starts every minute, so with three active jobs one has been active for two minutes.
        symptom=("get", "jobs", *_IN_HOTEL, "jsonpath={range .items[*]}{.metadata.name}={.status.active} {end}"),
        symptom_pattern=r"(audit-log-archiver-\d+=1 .*){3}",
    ),
}
CASES_BY_TASK = {case.task_id: case for case in CASES.values()}
