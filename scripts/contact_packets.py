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


def fixed_loss_schedule(steps, seed, block, *, start_step=None):
    """Drop exactly 10% of angle samples, scattered or in equal-length runs."""
    if type(block) is not int or block not in LOSS_BLOCKS:
        raise ValueError(f"loss block must be one of {LOSS_BLOCKS}")
    if steps <= 0 or steps % 1600:
        raise ValueError("fixed loss requires complete 1600-step cycles")
    rng = np.random.default_rng(seed)
    lag = rng.integers(0, MAX_DELAY+1, size=steps)
    lag[0] = 0
    if start_step is not None:
        if block != 160 or type(start_step) is not int or not 1 <= start_step <= 1600-block:
            raise ValueError("start_step requires a 160-step loss inside each cycle after tick zero")
        lag.reshape(-1, 1600)[:, start_step:start_step+block] = -1
    elif block == 0:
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

    @property
    def age_steps(self):
        """Ticks since sampling the freshest available angle packet."""
        return self.step-1-self.latest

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


class AgeReserve:
    """Ramp the planning cone reserve during missing angles, then release gradually.

    Call once per control tick after reading the PacketStream. Only the
    freshest received timestamp matters, never the future loss schedule.
    Hold the nominal reserve through start_age, then rise to the ceiling
    over ramp_steps. Defaults at 200 Hz allow 50 ms and rise over 100 ms.
    """

    def __init__(self, stream, *, ceiling=.06, start_age=MAX_DELAY, ramp_steps=20):
        if type(start_age) is not int or start_age < 0:
            raise ValueError("start_age must be a nonnegative tick count")
        if type(ramp_steps) is not int or ramp_steps <= 0:
            raise ValueError("ramp_steps must be a positive tick count")
        self.start_age = start_age
        self.ramp_steps = ramp_steps
        if not .045 <= ceiling <= .75:
            raise ValueError("ceiling must be between the nominal reserve and 0.75")
        self.stream = stream
        self.extra = ceiling-.045
        self.level = 0
        self.peak_reserve = .045
        self.active_ticks = 0

    def __call__(self):
        age = self.stream.age_steps
        # A fresh arrival can lower the level by at most one tick.
        self.level = max(self.level-1, min(self.ramp_steps, age-self.start_age), 0)
        self.active_ticks += int(self.level > 0)
        reserve = .045 + self.extra*(self.level/self.ramp_steps)
        self.peak_reserve = max(self.peak_reserve, reserve)
        return reserve


class AgeTrackingRate:
    """Adjust only the soft CoM response when the newest angle is stale.

    At 200 Hz, decrease each nominal rate by 4/s over 200 ms after the
    usual 50 ms delay, and restore it over 400 ms once packets return.
    A late packet older than the freshest sample cannot change its timestamp.
    """

    def __init__(self, stream, nominal=48.):
        self.stream = stream
        self.level = 0
        self.active_ticks = 0
        rates = np.asarray(nominal)
        if (rates.shape not in ((), (3,)) or rates.dtype.kind not in "iuf"
                or not np.isfinite(rates).all() or np.any(rates <= 4.)):
            raise ValueError("nominal must be a finite scalar or XYZ rates above 4")
        self.nominal = float(rates) if not rates.ndim else rates.astype(float)
        self.minimum = np.asarray(self.nominal).tolist()

    def __call__(self):
        increment = 2 if self.stream.age_steps > MAX_DELAY else -1
        self.level = min(80, max(0, self.level+increment))
        rate = self.nominal-4.*(self.level/80)
        if isinstance(rate, np.ndarray):
            self.minimum = np.minimum(self.minimum, rate).tolist()
        else:
            self.minimum = min(self.minimum, rate)
        self.active_ticks += int(self.level > 0)
        return rate
