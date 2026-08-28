#pragma once

#include <cstdint>
#include <functional>

/**
 * @file integration.hpp
 * @brief Numerical quadrature for scalar functions of one real variable.
 */

namespace growing_cosserat::math{

/**
 * @brief The integrand shape supported by this module: a scalar function of one
 *        real variable.
 */
using ScalarFunction = std::function<double(double)>;

/**
 * @brief A reasonable general purpose subdivision count for
 *        @ref integrate_trapezoid.
 *
 * Large enough that smooth integrands land close to machine precision, small
 * enough that the integrand is not sampled gratuitously. Provided as a named
 * value for callers that have no particular accuracy requirement in mind;
 * @ref integrate_trapezoid takes no default argument and must always be given a
 * count explicitly.
 */
inline constexpr std::int64_t default_interval_count = 4096;

/**
 * @brief Approximates a definite integral using the composite trapezoid rule.
 *
 * The interval is divided into @p interval_count uniform subintervals and the
 * integrand is approximated by a straight line across each one. Sample points
 * are computed as @c lower_bound @c + @c index @c * @c width rather than
 * accumulated, and the interior samples are summed with Kahan compensation, so
 * rounding error does not creep upward as @p interval_count grows.
 *
 * The rule is exact, up to rounding, for constant and linear integrands. For a
 * twice-differentiable integrand the error is @f$O(h^2)@f$, so doubling
 * @p interval_count reduces the error by roughly a factor of four.
 *
 * Reversed bounds are honoured rather than rejected: integrating from a larger
 * to a smaller bound returns the negated result, following the usual convention
 * that a definite integral is oriented. Degenerate bounds (@p lower_bound equal
 * to @p upper_bound) return exactly zero.
 *
 * @param integrand      The function to integrate. Must be non-empty, and must
 *                       be well defined across the whole closed interval,
 *                       including both endpoints. Integrands with an endpoint
 *                       singularity (@f$1/\sqrt{x}@f$ at zero, say) are not a
 *                       good fit for this routine.
 * @param lower_bound    The lower limit of integration. Must be finite.
 * @param upper_bound    The upper limit of integration. Must be finite.
 * @param interval_count The number of uniform subintervals. Must be strictly
 *                       positive. The integrand is sampled
 *                       @p interval_count @c + @c 1 times. See
 *                       @ref default_interval_count for a sensible starting
 *                       value.
 *
 * @return The approximate value of the integral. No guarantee is made that the
 *         result is finite: an integrand that returns infinities or NaNs, or one
 *         that overflows during accumulation, will propagate that into the
 *         result. Callers that care should check the return value themselves.
 *
 * @note The preconditions above are enforced with @c nice_assert, so they are
 *       checked in debug builds only and compile away under @c NDEBUG.
 *
 * @par Example
 * @code
 * namespace math = growing_cosserat::math;
 *
 * const double area = math::integrate_trapezoid(
 *     [](const double x) { return std::sin(x); },
 *     0.0,
 *     std::numbers::pi,
 *     math::default_interval_count
 * );
 * // area is approximately 2.0
 * @endcode
 */
[[nodiscard]] double integrate_trapezoid(
    const ScalarFunction& integrand,
    double lower_bound,
    double upper_bound,
    std::int64_t interval_count
);

} // namespace growing_cosserat::math
