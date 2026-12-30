"""Paired delay and loss schedules for the H1 encoder experiments."""

import numpy as np

from wholebodyx import BufferedJointEncoderFilter


MAX_DELAY = 10
LOSS_BLOCKS = (0, 20, 80, 160)


def packet_schedule(steps, seed):
    """Delay by 0..10 ticks, drop 10% independently and synchronize tick zero."""
    rng = np.random.default_rng(seed)
    lag = rng.integers(0, MAX_DELAY+1, size=steps)
    lag[rng.random(steps) < .1] = -1
    lag[0] = 0
    return lag


def fixed_loss_schedule(steps, seed, block):
    """Drop exactly 10% of angle samples, scattered or in equal-length runs."""
    if type(block) is not int or block not in LOSS_BLOCKS:
        raise ValueError(f"loss block must be one of {LOSS_BLOCKS}")
    if steps <= 0 or steps % 1600:
        raise ValueError("fixed loss requires complete 1600-step cycles")
    rng = np.random.default_rng(seed)
    lag = rng.integers(0, MAX_DELAY+1, size=steps)
    lag[0] = 0
    if block == 0:
        lag[rng.choice(np.arange(1, steps), steps//10, replace=False)] = -1
    else:
        # Leave space after each run so successive blocks cannot coalesce.
        period = 10*block
        starts = np.arange(0, steps, period) + rng.integers(
            1, period-block-MAX_DELAY, size=steps//period
        )
        for start in starts:
            lag[start:start+block] = -1
    return lag


class PacketStream:
    """Deliver angle packets to the filter, optionally discarding older arrivals."""

    def __init__(self, schedule, *, discard_old, **noise):
        self.schedule = schedule
        self.discard_old = discard_old
        self.filter = BufferedJointEncoderFilter(max_delay_steps=MAX_DELAY, **noise)
        self.step = 0
        self.latest = -1
        self.pending = {}
        self.discarded = 0
        self.received = 0

    def update(self, state):
        k = self.step
        delay = int(self.schedule[k])
        if delay > 0:
            self.pending.setdefault(k+delay, []).append((k, state.stamp, state.q[7:]))
        packets = self.pending.pop(k, ())
        self.received += len(packets) + int(delay == 0)
        # Process same-tick arrivals oldest first. Only exclude packets
        # older than one already accepted on a previous control tick.
        delayed = []
        for index, stamp, angles in packets:
            if self.discard_old and index < self.latest:
                self.discarded += 1
            else:
                delayed.append((stamp, angles))
                self.latest = max(self.latest, index)
        if delay == 0:
            self.latest = k
        self.step += 1
        return self.filter.update(state, position_available=delay == 0, delayed_positions=delayed)
