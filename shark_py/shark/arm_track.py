"""Causal fusion of delayed absolute yaw and relative endpoint changes, per arm."""
from dataclasses import dataclass
import math
import numpy as np


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


@dataclass(frozen=True)
class Change:
    start: float
    end: float
    available: float
    degrees: float
    variance: float
    identity: tuple
    family: tuple
    endpoint: int


class ArmTrack:
    """Track local angular increments. A measured change has no absolute intercept."""
    display_gap_control = False
    history_s = 600.0
    process_variance = 0.70 ** 2  # existing AHR propagation, deg^2/s

    def __init__(self):
        self.reset(None, -math.inf)

    def reset(self, epoch, since):
        self.epoch = epoch
        self.since = since
        self.anchor = None
        self.edges = {}
        self.gap = None
        self.seq = -1
        self.last_available = -math.inf
        self.last_result = None

    def observe(self, record, now):
        start, end = float(record["start_s"]), float(record["end_s"])
        pending = float(record["available_s"])
        val, var = float(record["signed_required_delta_deg"]), float(record["variance_deg2"])
        identity = tuple(record["unique_id"])
        if tuple(record["epoch"]) != self.epoch:
            return "epoch"
        if not all(map(math.isfinite,(start,end,pending,val,var,now))) or var <= 0 or abs(val) >= 180:
            return "invalid"
        if not (self.since <= start < end <= pending + 1e-6 and pending <= now + 1e-6):
            return "time"
        if end < now - self.history_s or end-start > self.history_s:
            return "stale"
        if identity in self.edges:
            return "duplicate"
        quality=record.get("quality",{})
        family=(record.get("source",""), quality["source_block"]) if "source_block" in quality else identity
        endpoint=int(quality.get("target_block",-1))
        previous=sorted((e for e in self.edges.values() if e.family==family),key=lambda e:e.end)
        replacement=quality.get("replaces_target_block")
        if previous and end<=previous[-1].end:
            return "obsolete_family"
        if replacement is not None and (not previous or previous[-1].endpoint!=replacement):
            return "orphan_replacement"
        self.edges[identity] = Change(start,end,pending,val,var,identity,family,endpoint)
        self.last_available = max(self.last_available,pending)
        self.edges = {k:e for k,e in self.edges.items() if e.end >= now-2*self.history_s}
        return "accepted"

    def absolute(self, epoch, seq, effective, now, yaw, sigma):
        if epoch != self.epoch or not all(map(math.isfinite,(effective,now,yaw,sigma))) or not 0 < sigma <= 10.00001:
            return "invalid"
        if effective < self.since or effective > now+1.e-6 or now-effective>self.history_s:
            return "time"
        if self.anchor is not None and (seq<=self.seq or effective<self.anchor[0]):
            return "obsolete"
        self.anchor=(effective,wrap(yaw),sigma*sigma)
        self.seq=seq
        self.gap=None
        return "accepted"

    def start_gap(self, now, applied):
        if self.gap is None and self.anchor is not None and math.isfinite(applied):
            # This pose is just a presentation origin. It never enters the sensor model.
            at,level,_=self.anchor
            carried,_var,_support=self.increment(at,now)
            self.gap=(now,wrap(applied),wrap(level+carried))

    def increment(self, origin, end):
        """Conditional mean/variance of the change after origin, using interval overlaps.

        Brownian increments on disjoint intervals are independent. Shared history
        contributes covariance proportional to its duration. A witness crossing an
        anchor constrains both sides, with uncertainty retained on the unknown split.
        """
        duration=max(0.0,end-origin)
        prior=self.process_variance*duration
        # A family contributes exactly one active constraint. A retained older endpoint
        # can subtract the common donor when a new absolute anchor falls between visits.
        families={}
        for edge in self.edges.values():
            families.setdefault(edge.family,[]).append(edge)
        edges=[]
        anchor_origin=self.anchor[0] if self.anchor is not None else origin
        for values in families.values():
            latest=max(values,key=lambda e:e.end)
            older=[e for e in values if e.end<=anchor_origin and e.end<latest.end]
            if older and anchor_origin<latest.end:
                old=max(older,key=lambda e:e.end)
                latest=Change(old.end,latest.end,latest.available,wrap(latest.degrees-old.degrees),
                              latest.variance+old.variance,latest.identity,latest.family,latest.endpoint)
            edges.append(latest)
        if not edges or not duration:
            return 0.0,prior,False
        start=np.array([e.start for e in edges]); finish=np.array([e.end for e in edges])
        covariance=self.process_variance*np.maximum(0.,np.minimum(finish,end)-np.maximum(start,origin))
        if not np.any(covariance>0):
            return 0.,prior,False
        shared=np.maximum(0.,np.minimum(finish[:,None],finish)-np.maximum(start[:,None],start))
        matrix=self.process_variance*shared
        matrix.flat[::len(edges)+1]+=np.array([e.variance for e in edges])
        weights=np.linalg.solve(matrix,covariance)
        val=float(weights@np.array([e.degrees for e in edges]))
        var=max(0.,prior-float(weights@covariance))
        return val,var,True

    def estimate(self, now, native_arm):
        if self.anchor is None:
            return None
        t0,level,anchor_var=self.anchor
        if now<t0 or now-t0>self.history_s:
            return None
        if not native_arm and self.gap is None:
            return None
        full_change,full_var,full_support=self.increment(t0,now)
        projected_level=wrap(level+full_change)
        if native_arm:
            if not full_support or full_var>100.:
                return None
            return dict(target=projected_level,change=full_change,increment_variance=full_var,
                        absolute_variance=anchor_var+full_var,origin=t0,anchor_time=t0,anchor_yaw=level,
                        full_state=projected_level,post_anchor_change=full_change,post_gap_change=None,
                        unfinished_at_entry=None,mode="absolute_plus_change")
        if self.last_available<=self.gap[0] or now-self.last_available>11.5:
            return None
        gap_time,display,entry_level=self.gap
        gap_change,gap_var,supported=self.increment(gap_time,now)
        if not supported or gap_var>100. or not full_support:
            return None
        at_gap,_var,_inform=self.increment(t0,gap_time)
        conservative=wrap(display+gap_change)
        target=conservative if self.display_gap_control else projected_level
        variance=gap_var if self.display_gap_control else full_var
        return dict(target=target,change=gap_change,increment_variance=variance,
                    absolute_variance=anchor_var+full_var,origin=gap_time if self.display_gap_control else t0,
                    anchor_time=t0,anchor_yaw=level,full_state=projected_level,
                    post_anchor_change=full_change,post_gap_change=gap_change,
                    unfinished_at_entry=wrap(entry_level-display),retro_pre_gap_revision=wrap(level+at_gap-entry_level),
                    display_origin_target=conservative,
                    mode="relative_gap_display" if self.display_gap_control else "relative_gap_full")
