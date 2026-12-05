"""Finite-sample validation states for TrustNet rule exchange.

This module is deliberately independent of mining and persistence.  It turns
receiver-local counts into one of the four normative states and aggregates only
decisive states when assessing a source.  Callers must supply every threshold
and minimum; the implementation contains no experimentally unverified defaults.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from numbers import Integral
from statistics import NormalDist, median
from typing import Iterable, Mapping


class RuleState(str, Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    DEFERRED = "deferred"
    INCOMPATIBLE = "incompatible"


class SourceState(str, Enum):
    FLAGGED = "flagged"
    UNDEFINED = "undefined"


@dataclass(frozen=True)
class SpecificityCounts:
    """Programs on which a rule did not fire, and all checked programs."""

    successes: int
    total: int

    def __post_init__(self):
        if (isinstance(self.successes, bool) or isinstance(self.total, bool)
                or not isinstance(self.successes, Integral)
                or not isinstance(self.total, Integral)):
            raise TypeError("specificity counts must be integers")
        if self.total < 0 or self.successes < 0 or self.successes > self.total:
            raise ValueError("specificity counts require 0 <= successes <= total")


@dataclass(frozen=True)
class WilsonInterval:
    lower: float
    upper: float


@dataclass(frozen=True)
class RuleDecision:
    state: RuleState
    benign: WilsonInterval | None
    other_malware: WilsonInterval | None
    reason: str


@dataclass(frozen=True)
class ReceiverRuleCounts:
    accepted: int = 0
    rejected: int = 0
    deferred: int = 0
    incompatible: int = 0

    def __post_init__(self):
        values = (self.accepted, self.rejected, self.deferred, self.incompatible)
        if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 0
               for v in values):
            raise ValueError("receiver rule-state counts must be non-negative integers")

    @property
    def evaluated(self) -> int:
        return self.accepted + self.rejected


@dataclass(frozen=True)
class SourceAssessment:
    state: SourceState
    eligible_receivers: int
    median_rejection_fraction: float | None


def wilson_one_sided(counts: SpecificityCounts, *, alpha: float) -> WilsonInterval:
    """Return one-sided Wilson lower and upper bounds for a binomial rate."""
    if not 0.0 < alpha < 0.5:
        raise ValueError("alpha must be strictly between 0 and 0.5")
    if counts.total <= 0:
        raise ValueError("Wilson bounds are undefined when total is zero")

    n = float(counts.total)
    p = counts.successes / n
    z = NormalDist().inv_cdf(1.0 - alpha)
    root = (p * (1.0 - p) / n + z * z / (4.0 * n * n)) ** 0.5
    denominator = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    lower = (centre - z * root) / denominator
    upper = (centre + z * root) / denominator
    return WilsonInterval(lower=max(0.0, lower), upper=min(1.0, upper))


def validate_policy(
    *,
    kappa_b_min: float,
    kappa_m_min: float,
    delta_kappa: float,
    alpha_kappa: float,
    min_benign: int,
    min_other_malware: int,
    min_evaluated_rules: int | None = None,
    min_receivers: int | None = None,
) -> None:
    """Reject an incomplete or mathematically invalid predeclared policy."""
    if (isinstance(min_benign, bool) or not isinstance(min_benign, Integral)
            or isinstance(min_other_malware, bool)
            or not isinstance(min_other_malware, Integral)
            or min_benign <= 0 or min_other_malware <= 0):
        raise ValueError("negative-class minima must be positive")
    if not 0.0 < alpha_kappa < 0.5:
        raise ValueError("alpha_kappa must be strictly between 0 and 0.5")
    if not 0.0 <= delta_kappa <= 1.0:
        raise ValueError("delta_kappa must be in [0, 1]")
    target_b = kappa_b_min - delta_kappa
    target_m = kappa_m_min - delta_kappa
    if not 0.0 <= target_b <= 1.0 or not 0.0 <= target_m <= 1.0:
        raise ValueError("effective specificity levels must be in [0, 1]")
    if (min_evaluated_rules is not None
            and (isinstance(min_evaluated_rules, bool)
                 or not isinstance(min_evaluated_rules, Integral)
                 or min_evaluated_rules <= 0)):
        raise ValueError("min_evaluated_rules must be positive")
    if (min_receivers is not None
            and (isinstance(min_receivers, bool)
                 or not isinstance(min_receivers, Integral)
                 or min_receivers <= 0)):
        raise ValueError("min_receivers must be positive")


def evaluate_rule(
    benign: SpecificityCounts,
    other_malware: SpecificityCounts,
    *,
    compatible: bool,
    kappa_b_min: float,
    kappa_m_min: float,
    delta_kappa: float,
    alpha_kappa: float,
    min_benign: int,
    min_other_malware: int,
) -> RuleDecision:
    """Apply compatibility, sample-size, and Wilson-bound decisions in order."""
    validate_policy(
        kappa_b_min=kappa_b_min,
        kappa_m_min=kappa_m_min,
        delta_kappa=delta_kappa,
        alpha_kappa=alpha_kappa,
        min_benign=min_benign,
        min_other_malware=min_other_malware,
    )
    target_b = kappa_b_min - delta_kappa
    target_m = kappa_m_min - delta_kappa

    if not compatible:
        return RuleDecision(RuleState.INCOMPATIBLE, None, None,
                            "encoding or rule semantics are incompatible")
    if benign.total < min_benign or other_malware.total < min_other_malware:
        return RuleDecision(RuleState.DEFERRED, None, None,
                            "receiver-local negative-class minimum is not met")

    interval_b = wilson_one_sided(benign, alpha=alpha_kappa)
    interval_m = wilson_one_sided(other_malware, alpha=alpha_kappa)
    if interval_b.lower >= target_b and interval_m.lower >= target_m:
        return RuleDecision(RuleState.ACCEPTED, interval_b, interval_m,
                            "both lower bounds meet their specificity levels")
    if interval_b.upper < target_b or interval_m.upper < target_m:
        return RuleDecision(RuleState.REJECTED, interval_b, interval_m,
                            "at least one upper bound is below its specificity level")
    return RuleDecision(RuleState.DEFERRED, interval_b, interval_m,
                        "at least one confidence interval crosses its level")


def count_rule_states(states: Iterable[RuleState]) -> ReceiverRuleCounts:
    counts = {state: 0 for state in RuleState}
    for state in states:
        counts[RuleState(state)] += 1
    return ReceiverRuleCounts(
        accepted=counts[RuleState.ACCEPTED],
        rejected=counts[RuleState.REJECTED],
        deferred=counts[RuleState.DEFERRED],
        incompatible=counts[RuleState.INCOMPATIBLE],
    )


def assess_source(
    receivers: Mapping[object, ReceiverRuleCounts],
    *,
    min_evaluated_rules: int,
    min_receivers: int,
) -> SourceAssessment:
    """Flag a source only when both normative minima and median >= 1/2 hold.

    A non-flagged source is deliberately ``UNDEFINED`` rather than trusted.
    Deferred, incompatible, and absent rules never enter a denominator.
    """
    if (isinstance(min_evaluated_rules, bool)
            or not isinstance(min_evaluated_rules, Integral)
            or isinstance(min_receivers, bool)
            or not isinstance(min_receivers, Integral)
            or min_evaluated_rules <= 0 or min_receivers <= 0):
        raise ValueError("source-assessment minima must be positive")
    fractions = [
        counts.rejected / counts.evaluated
        for counts in receivers.values()
        if counts.evaluated >= min_evaluated_rules
    ]
    if len(fractions) < min_receivers:
        return SourceAssessment(SourceState.UNDEFINED, len(fractions), None)
    med = float(median(fractions))
    state = SourceState.FLAGGED if med >= 0.5 else SourceState.UNDEFINED
    return SourceAssessment(state, len(fractions), med)
