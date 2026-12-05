"""Exposure-only alternative: retain old donor blocks as a single replaceable observation."""
from shark_py.shark.relative_observations import RelativeArmObservations
class SharedDonorObservations(RelativeArmObservations):
    def __init__(self,*args):
        super().__init__(*args)
        self.donor_heads=[{},{}]

    def invalidate_side(self,side,at_s):
        super().invalidate_side(side,at_s)
        self.donor_heads[side].clear()

    def choose(self,current,side):
        # No later match can select a donor evicted from this arm's feature bank.
        reachable = {block["block"] for block in self.bank[side]}
        for expired in self.donor_heads[side].keys() - reachable:
            del self.donor_heads[side][expired]
        result,reason=super().choose(current,side)
        if result is None and self.donor_heads[side]:
            # Only re-open a true old donor; a previous target remains excluded.
            borrowed=set(self.donor_heads[side]) & self.used[side]
            self.used[side].difference_update(borrowed)
            try:result,reason=super().choose(current,side)
            finally:self.used[side].update(borrowed)
        if result is not None:
            b=result['quality']['source_block']
            previous=self.donor_heads[side].get(b)
            result['quality']['replaces_target_block']=previous
            result['quality']['shared_donor']=previous is not None
            self.donor_heads[side][b]=current['block']
        return result,reason
