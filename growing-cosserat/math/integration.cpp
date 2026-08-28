#include <growing-cosserat/math/integration.hpp>

#include <cmath>
#include <cstdint>
#include <format>
#include <utility>

#include <cosserat/utils/assertions.hpp>

namespace growing_cosserat::math {

using cosserat::utils::nice_assert;

double integrate_trapezoid(
    const ScalarFunction& integrand,
    const double lower_bound,
    const double upper_bound,
    const std::int64_t interval_count
)
{
    nice_assert(
        static_cast<bool>(integrand),
        "integrate_trapezoid: the integrand must not be an empty std::function."
    );
    nice_assert(
        std::isfinite(lower_bound),
        std::format("integrate_trapezoid: the lower bound must be finite, got {}.", lower_bound)
    );
    nice_assert(
        std::isfinite(upper_bound),
        std::format("integrate_trapezoid: the upper bound must be finite, got {}.", upper_bound)
    );
    nice_assert(
        interval_count > 0,
        std::format("integrate_trapezoid: the interval count must be positive, got {}.", interval_count)
    );

    // Orient the interval, remembering the sign so that reversed bounds negate.
    double orientation = 1.0;
    double start = lower_bound;
    double stop = upper_bound;

    if (stop < start)
    {
        std::swap(start, stop);
        orientation = -1.0;
    }

    // A degenerate interval has zero measure; bail out before dividing.
    if (start == stop) return 0.0;

    const double width = (stop - start) / static_cast<double>(interval_count);

    // Catches both overflow of (stop - start) for enormous bounds and underflow
    // of the width for an absurd interval count.
    nice_assert(
        std::isfinite(width) and width > 0.0,
        std::format("integrate_trapezoid: the subinterval width is not usable, got {}.", width)
    );

    // The endpoints carry half weight in the composite rule.
    double sum = 0.5 * (integrand(start) + integrand(stop));
    double compensation = 0.0;

    for (std::int64_t index = 1; index < interval_count; ++index)
    {
        const double point = start + (static_cast<double>(index) * width);
        const double value = integrand(point);

        // Kahan summation: keep the low-order bits that `sum + value` drops.
        const double adjusted = value - compensation;
        const double running = sum + adjusted;
        compensation = (running - sum) - adjusted;
        sum = running;
    }

    return orientation * sum * width;
}

} // namespace growing_cosserat::math
