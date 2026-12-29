#pragma once

#include <algorithm>
#include <cmath>

namespace wholebodyx::detail {

inline double braking_speed(double distance, double acceleration, double dt) {
  if (acceleration * dt == 0) return 0;
  // Evaluate in extended precision so finite double inputs do not overflow
  // while finding the number of positive, slew-limited braking intervals.
  const long double travel = std::max(0.0, distance);
  const long double change = static_cast<long double>(acceleration) * dt;
  const long double root = std::sqrt(2.L * travel / acceleration) / dt;
  const long double count = std::max(1.L, std::ceil(std::hypot(.5L, root) - .5L));
  const long double speed = (travel / count) / dt + .5L * (count - 1) * change;
  return static_cast<double>(std::min(speed, travel / dt));
}
}  // namespace wholebodyx::detail
