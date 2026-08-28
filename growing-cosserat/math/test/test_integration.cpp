#include <growing-cosserat/math/integration.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>

namespace
{

using growing_cosserat::math::default_interval_count;
using growing_cosserat::math::integrate_trapezoid;
using growing_cosserat::math::ScalarFunction;

constexpr double tight_tolerance = 1e-12;

// ---------------------------------------------------------------------------
// Cases the rule should reproduce exactly, up to floating point rounding.
// ---------------------------------------------------------------------------

TEST(TrapezoidIntegration, ConstantIntegrandIsExact)
{
    const auto constant = [](const double) { return 3.5; };

    EXPECT_NEAR(integrate_trapezoid(constant, 0.0, 2.0, default_interval_count), 7.0, tight_tolerance);
    EXPECT_NEAR(integrate_trapezoid(constant, -4.0, -1.0, default_interval_count), 10.5, tight_tolerance);
}

TEST(TrapezoidIntegration, LinearIntegrandIsExactEvenWithOneInterval)
{
    // The trapezoid rule interpolates linearly, so a line is integrated exactly
    // no matter how coarse the subdivision.
    const auto line = [](const double x) { return (2.0 * x) + 3.0; };

    EXPECT_NEAR(integrate_trapezoid(line, 0.0, 4.0, 1), 28.0, tight_tolerance);
    EXPECT_NEAR(integrate_trapezoid(line, 0.0, 4.0, 7), 28.0, 1e-10);
    EXPECT_NEAR(integrate_trapezoid(line, 0.0, 4.0, 10000), 28.0, 1e-9);
}

TEST(TrapezoidIntegration, ZeroWidthIntervalIsZero)
{
    const auto anything = [](const double x) { return std::exp(x); };

    EXPECT_DOUBLE_EQ(integrate_trapezoid(anything, 2.0, 2.0, default_interval_count), 0.0);
    EXPECT_DOUBLE_EQ(integrate_trapezoid(anything, -7.25, -7.25, 1), 0.0);
}

TEST(TrapezoidIntegration, SingleIntervalMatchesTheTextbookFormula)
{
    // One interval is just (b - a) * (f(a) + f(b)) / 2.
    const auto square = [](const double x) { return x * x; };

    EXPECT_NEAR(integrate_trapezoid(square, 0.0, 1.0, 1), 0.5, tight_tolerance);
    EXPECT_NEAR(integrate_trapezoid(square, 1.0, 3.0, 1), 10.0, tight_tolerance);
}

// ---------------------------------------------------------------------------
// Smooth non-linear integrands, checked against closed-form answers.
// ---------------------------------------------------------------------------

TEST(TrapezoidIntegration, PolynomialConvergesToTheAnalyticValue)
{
    const auto square = [](const double x) { return x * x; };

    EXPECT_NEAR(integrate_trapezoid(square, 0.0, 1.0, 100000), 1.0 / 3.0, 1e-9);
}

TEST(TrapezoidIntegration, SineOverHalfPeriodIsTwo)
{
    const auto sine = [](const double x) { return std::sin(x); };

    EXPECT_NEAR(integrate_trapezoid(sine, 0.0, std::numbers::pi, 100000), 2.0, 1e-9);
}

TEST(TrapezoidIntegration, ExponentialMatchesEMinusOne)
{
    const auto exponential = [](const double x) { return std::exp(x); };

    EXPECT_NEAR(integrate_trapezoid(exponential, 0.0, 1.0, 100000), std::numbers::e - 1.0, 1e-9);
}

TEST(TrapezoidIntegration, OddIntegrandOverSymmetricIntervalVanishes)
{
    const auto odd = [](const double x) { return (x * x * x) - x; };

    EXPECT_NEAR(integrate_trapezoid(odd, -2.0, 2.0, 1001), 0.0, 1e-9);
}

// ---------------------------------------------------------------------------
// Orientation and additivity.
// ---------------------------------------------------------------------------

TEST(TrapezoidIntegration, ReversedBoundsNegateTheResult)
{
    const auto square = [](const double x) { return x * x; };

    const double forward = integrate_trapezoid(square, 1.0, 4.0, 2048);
    const double backward = integrate_trapezoid(square, 4.0, 1.0, 2048);

    EXPECT_NEAR(backward, -forward, tight_tolerance);
    EXPECT_GT(forward, 0.0);
}

TEST(TrapezoidIntegration, SplittingTheIntervalGivesTheSameTotal)
{
    const auto integrand = [](const double x) { return std::cos(x) + (0.5 * x); };

    const double whole = integrate_trapezoid(integrand, 0.0, 2.0, 200000);
    const double left = integrate_trapezoid(integrand, 0.0, 0.75, 75000);
    const double right = integrate_trapezoid(integrand, 0.75, 2.0, 125000);

    EXPECT_NEAR(left + right, whole, 1e-8);
}

TEST(TrapezoidIntegration, HandlesNegativeAndStraddlingBounds)
{
    const auto square = [](const double x) { return x * x; };

    EXPECT_NEAR(integrate_trapezoid(square, -3.0, -1.0, 100000), 26.0 / 3.0, 1e-8);
    EXPECT_NEAR(integrate_trapezoid(square, -1.0, 2.0, 100000), 3.0, 1e-8);
}

// ---------------------------------------------------------------------------
// Behavioural properties of the implementation itself.
// ---------------------------------------------------------------------------

TEST(TrapezoidIntegration, ErrorShrinksQuadraticallyWithIntervalCount)
{
    const auto square = [](const double x) { return x * x; };
    const double exact = 1.0 / 3.0;

    const double coarse_error = std::abs(integrate_trapezoid(square, 0.0, 1.0, 100) - exact);
    const double fine_error = std::abs(integrate_trapezoid(square, 0.0, 1.0, 200) - exact);

    ASSERT_GT(fine_error, 0.0);

    // O(h^2) means halving h should shrink the error by about four.
    EXPECT_NEAR(coarse_error / fine_error, 4.0, 0.25);
}

TEST(TrapezoidIntegration, SamplesTheIntegrandExactlyIntervalCountPlusOneTimes)
{
    std::int64_t call_count = 0;
    const ScalarFunction counting = [&call_count](const double x)
    {
        ++call_count;
        return x;
    };

    static_cast<void>(integrate_trapezoid(counting, 0.0, 1.0, 16));

    EXPECT_EQ(call_count, 17);
}

TEST(TrapezoidIntegration, NeverSamplesOutsideTheClosedInterval)
{
    double lowest_seen = std::numeric_limits<double>::infinity();
    double highest_seen = -std::numeric_limits<double>::infinity();

    const ScalarFunction watcher = [&lowest_seen, &highest_seen](const double x)
    {
        lowest_seen = std::min(lowest_seen, x);
        highest_seen = std::max(highest_seen, x);
        return 1.0;
    };

    static_cast<void>(integrate_trapezoid(watcher, -1.5, 2.5, 999));

    EXPECT_DOUBLE_EQ(lowest_seen, -1.5);
    EXPECT_DOUBLE_EQ(highest_seen, 2.5);
}

TEST(TrapezoidIntegration, StaysAccurateOverAVeryWideInterval)
{
    const auto line = [](const double x) { return x; };

    // Exact answer is 5e11; a naive accumulation of the sample points would
    // drift noticeably here.
    EXPECT_NEAR(integrate_trapezoid(line, 0.0, 1.0e6, 1000000), 5.0e11, 1.0e-1);
}

TEST(TrapezoidIntegration, AcceptsAStdFunctionBuiltFromAFreeFunction)
{
    const ScalarFunction wrapped{static_cast<double (*)(double)>(&std::sqrt)};

    EXPECT_NEAR(integrate_trapezoid(wrapped, 0.0, 4.0, 200000), 16.0 / 3.0, 1e-5);
}

TEST(TrapezoidIntegration, PropagatesNonFiniteSamplesRatherThanCheckingThem)
{
    // The routine does not police the integrand; a singular sample flows
    // straight through to the caller, who is expected to check.
    const auto singular = [](const double x) { return 1.0 / x; };

    EXPECT_FALSE(std::isfinite(integrate_trapezoid(singular, 0.0, 1.0, 64)));
}

// ---------------------------------------------------------------------------
// Preconditions. These only fire in debug builds, since nice_assert compiles
// away under NDEBUG.
// ---------------------------------------------------------------------------

#ifndef NDEBUG

TEST(TrapezoidIntegrationDeathTest, RejectsAnEmptyIntegrand)
{
    const ScalarFunction empty{};

    EXPECT_DEATH(
        static_cast<void>(integrate_trapezoid(empty, 0.0, 1.0, default_interval_count)),
        "Assertion Failed"
    );
}

TEST(TrapezoidIntegrationDeathTest, RejectsANonPositiveIntervalCount)
{
    const auto square = [](const double x) { return x * x; };

    EXPECT_DEATH(
        static_cast<void>(integrate_trapezoid(square, 0.0, 1.0, 0)),
        "Assertion Failed"
    );
    EXPECT_DEATH(
        static_cast<void>(integrate_trapezoid(square, 0.0, 1.0, -8)),
        "Assertion Failed"
    );
}

TEST(TrapezoidIntegrationDeathTest, RejectsNonFiniteBounds)
{
    const auto square = [](const double x) { return x * x; };
    constexpr double infinity = std::numeric_limits<double>::infinity();
    const double not_a_number = std::numeric_limits<double>::quiet_NaN();

    EXPECT_DEATH(
        static_cast<void>(integrate_trapezoid(square, -infinity, 1.0, default_interval_count)),
        "Assertion Failed"
    );
    EXPECT_DEATH(
        static_cast<void>(integrate_trapezoid(square, 0.0, infinity, default_interval_count)),
        "Assertion Failed"
    );
    EXPECT_DEATH(
        static_cast<void>(integrate_trapezoid(square, 0.0, not_a_number, default_interval_count)),
        "Assertion Failed"
    );
}

TEST(TrapezoidIntegrationDeathTest, RejectsAnUnusableSubintervalWidth)
{
    const auto square = [](const double x) { return x * x; };
    constexpr double huge = std::numeric_limits<double>::max();

    // (stop - start) overflows to infinity here.
    EXPECT_DEATH(
        static_cast<void>(integrate_trapezoid(square, -huge, huge, default_interval_count)),
        "Assertion Failed"
    );
}

#endif // NDEBUG

} // namespace
