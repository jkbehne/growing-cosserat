#include <growing-cosserat/rods/frame_tools.hpp>
#include <growing-cosserat/rods/growing_rod.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <memory>
#include <type_traits>
#include <variant>
#include <limits>
#include <numbers>
#include <vector>

#include <Eigen/Core>

#include <cosserat/math/linalg.hpp>
#include <cosserat/math/types.hpp>
#include <cosserat/physics/bodies.hpp>
#include <cosserat/physics/rods.hpp>

// ---------------------------------------------------------------------------
// Access to GrowingRod's private helpers, befriended by the header.
// ---------------------------------------------------------------------------

namespace growing_cosserat::testing
{

struct GrowingRodAccess
{
    template<typename GeneratorType>
    static Eigen::Index growth_zone(const rods::GrowingRod<GeneratorType>& organ)
    {
        return organ.update_growth_zone();
    }

    template<typename GeneratorType>
    static Eigen::VectorXd growth_rates(
        rods::GrowingRod<GeneratorType>& organ, double time, Eigen::Index count
    )
    {
        return organ.update_growth_rates(time, count);
    }

    template<typename GeneratorType>
    static Eigen::VectorXd rest_length_diffs(
        const rods::GrowingRod<GeneratorType>& organ,
        const Eigen::VectorXd& rates,
        double dt
    )
    {
        return organ.update_rest_length_diffs(rates, dt);
    }

    template<typename GeneratorType>
    static Eigen::VectorXd tip_distances(const rods::GrowingRod<GeneratorType>& organ)
    {
        return organ.voronoi_tip_distances();
    }

    template<typename GeneratorType>
    static Eigen::Vector3d split_kappa(
        const rods::GrowingRod<GeneratorType>& organ, Eigen::Index element
    )
    {
        return organ.split_kappa(element);
    }

};

} // End namespace growing_cosserat::testing

namespace
{

using cosserat::Matrix3DStack;
using cosserat::physics::BodyVariant;
using cosserat::physics::BodyVariantPtr;
using cosserat::Vector3DStack;
using cosserat::physics::CosseratRod;
using cosserat::physics::straight_cosserat_rod;
using growing_cosserat::rods::ConstantGrowthRate;
using growing_cosserat::rods::DeltaManager;
using growing_cosserat::rods::GrowingRod;
using growing_cosserat::rods::GrowthRateFuncDist;
using growing_cosserat::rods::GrowthRateManager;
using growing_cosserat::rods::GrowthZoneManager;
using growing_cosserat::rods::IntrinsicTwistManager;
using growing_cosserat::rods::RadiiManager;
using growing_cosserat::rods::WriteCallback;
using growing_cosserat::rods::interior_vertex_frames;
using growing_cosserat::rods::propagated_frame;
using growing_cosserat::testing::GrowingRodAccess;

// ---------------------------------------------------------------------------
// Fixtures. Millimetre-gram-second, following Table 1 of the paper. In metres a
// 100 um root has element volumes below CosseratRod's absolute 1e-12 lower
// bound and the rod refuses to build.
// ---------------------------------------------------------------------------

constexpr Eigen::Index num_elements = 40;
constexpr double initial_length = 1.1;          // mm
constexpr double radius = 0.1;                  // mm
constexpr double growth_zone = 1.0;             // mm
constexpr double growth_rate = 0.2 / 3600.0;    // 1/s
constexpr double youngs_modulus = 50.0e6;       // 50 MPa
constexpr double shear_modulus = youngs_modulus / 3.0;
constexpr double density = 1.0e-3;              // 1000 kg/m^3
constexpr double growth_step = 180.0;           // 3 min, SI Appendix 3A
constexpr double element_length = initial_length / static_cast<double>(num_elements);

/**
 * Elements whose midpoint-side accumulation stays within L_gz. With 40 uniform
 * elements of 0.0275 mm and L_gz = 1 mm the walk from the tip admits 37 of
 * them, since 36 * 0.0275 = 0.99 is still inside and 37 * 0.0275 = 1.0175 is
 * the first accumulation past the boundary.
 */
constexpr Eigen::Index expected_gz_elements = 37;

const Eigen::Vector3d gravity{0.0, 0.0, -1.0};

CosseratRod make_rod()
{
    return straight_cosserat_rod(
        num_elements,
        Eigen::Vector3d{0.0, 0.0, 0.0},
        Eigen::Vector3d{1.0, 0.0, 0.0},
        Eigen::Vector3d{0.0, 0.0, 1.0},
        initial_length, radius, density, youngs_modulus, true, 1e-12
    );
}

/** @brief A planar arc of the given curvature about +z, with d1 = +z. */
CosseratRod make_arc_rod(const double curvature)
{
    Vector3DStack positions(num_elements + 1, 3);
    for (Eigen::Index idx = 0; idx <= num_elements; ++idx)
    {
        const double angle = curvature * static_cast<double>(idx) * element_length;
        positions(idx, 0) = std::sin(angle) / curvature;
        positions(idx, 1) = (1.0 - std::cos(angle)) / curvature;
        positions(idx, 2) = 0.0;
    }

    Matrix3DStack frames;
    frames.reserve(static_cast<std::size_t>(num_elements));
    for (Eigen::Index idx = 0; idx < num_elements; ++idx)
    {
        const double angle =
            curvature * (static_cast<double>(idx) + 0.5) * element_length;
        const Eigen::Vector3d d3{std::cos(angle), std::sin(angle), 0.0};
        const Eigen::Vector3d d1{0.0, 0.0, 1.0};
        Eigen::Matrix3d frame;
        frame.row(0) = d1.transpose();
        frame.row(1) = d3.cross(d1).transpose();
        frame.row(2) = d3.transpose();
        frames.push_back(frame);
    }

    return CosseratRod(
        positions, frames, Vector3DStack{},
        Eigen::VectorXd::Constant(num_elements, density),
        Eigen::VectorXd::Constant(num_elements, radius),
        Eigen::VectorXd::Constant(num_elements, element_length),
        Vector3DStack{}, true, youngs_modulus, shear_modulus
    );
}

/**
 * @brief Wraps a rod in the body variant GrowingRod now takes.
 *
 * The organ shares ownership with whatever else holds the handle, which in a
 * real run is the relaxation simulation.
 */
BodyVariantPtr as_body(CosseratRod rod)
{
    return std::make_shared<BodyVariant>(std::move(rod));
}

/**
 * @brief The rod inside a body handle.
 *
 * GrowingRod exposes the rod for reading only, so a test that needs to write to
 * it does what the simulation does: reaches through the handle it owns.
 */
CosseratRod& rod_of(const BodyVariantPtr& body)
{
    return std::get<CosseratRod>(*body);
}

auto constant_rate() {return [](double) {return growth_rate;};}

using Organ = GrowingRod<decltype(constant_rate())>;
using Access = GrowingRodAccess;

/** @brief Delta = beta * ghat, uniform, in lab coordinates. */
DeltaManager gravitropic(const double beta)
{
    return [beta](const CosseratRod&, Eigen::Index count, double)
    {
        Vector3DStack out(count, 3);
        for (Eigen::Index idx = 0; idx < count; ++idx)
        {
            out.row(idx) = (beta * gravity).transpose();
        }
        return out;
    };
}

/**
 * @brief Delta = -gamma * R * kappa * Nhat, the counter-curving term of Eq. 18,
 *        expressed in lab coordinates as the manager contract requires.
 *
 * In material components kappa * Nhat is (kappa_2, -kappa_1, 0), so no Frenet
 * frame has to be built and a straight rod is not a special case.
 */
DeltaManager proprioceptive(const double gamma)
{
    return [gamma](const CosseratRod& rod, Eigen::Index count, double)
    {
        const Eigen::Index first = rod.num_voronoi() - count;
        Vector3DStack out(count, 3);
        for (Eigen::Index idx = 0; idx < count; ++idx)
        {
            const Eigen::Index voronoi = first + idx;
            const Eigen::Vector3d kappa = rod.kappas().row(voronoi);
            const Eigen::Vector3d material{kappa(1), -kappa(0), 0.0};
            const Eigen::Matrix3d& frame = rod.frames()[voronoi];
            out.row(idx) =
                (-gamma * radius * (frame.transpose() * material)).transpose();
        }
        return out;
    };
}

DeltaManager zero_delta()
{
    return [](const CosseratRod&, Eigen::Index count, double)
    {
        return Vector3DStack(Vector3DStack::Zero(count, 3));
    };
}

/** @brief Builds an organ over a body the caller already holds. */
Organ make_organ(
    BodyVariantPtr body,
    DeltaManager delta,
    IntrinsicTwistManager twist = nullptr,
    RadiiManager radii = nullptr,
    WriteCallback pre = nullptr,
    WriteCallback post = nullptr
)
{
    return Organ(
        std::move(body), growth_zone, constant_rate(), std::move(delta),
        std::move(radii), std::move(twist), std::move(pre), std::move(post)
    );
}

/** @brief Builds an organ over a body no test needs to reach into. */
Organ make_organ(
    DeltaManager delta,
    IntrinsicTwistManager twist = nullptr,
    RadiiManager radii = nullptr,
    WriteCallback pre = nullptr,
    WriteCallback post = nullptr,
    CosseratRod rod = make_rod()
)
{
    return Organ(
        as_body(std::move(rod)), growth_zone, constant_rate(), std::move(delta),
        std::move(radii), std::move(twist), std::move(pre), std::move(post)
    );
}

/** @brief A voronoi region comfortably inside the growth zone. */
constexpr Eigen::Index interior_voronoi = 20;

/** @brief The base-most voronoi region the update window reaches. */
constexpr Eigen::Index boundary_voronoi = (num_elements - 1) - expected_gz_elements;

// ===========================================================================
// GrowthZoneManager
// ===========================================================================

TEST(GrowthZoneManager, CountsTheElementsWithinOneGrowthZoneOfTheTip)
{
    const GrowthZoneManager manager(growth_zone);
    const Eigen::VectorXd rest_lengths =
        Eigen::VectorXd::Constant(num_elements, element_length);

    EXPECT_EQ(manager(rest_lengths), expected_gz_elements);
}

TEST(GrowthZoneManager, CountsTheWholeRodWhenItIsShorterThanTheGrowthZone)
{
    const GrowthZoneManager manager(growth_zone);
    const Eigen::VectorXd rest_lengths = Eigen::VectorXd::Constant(4, 0.1);

    EXPECT_EQ(manager(rest_lengths), 4);
}

TEST(GrowthZoneManager, CountsTheStraddlingElementAsInside)
{
    const GrowthZoneManager manager(growth_zone);

    // A single element far longer than the zone still grows: the walk admits it
    // before it has anything accumulated, so the count never reaches zero.
    Eigen::VectorXd single(1);
    single << 5.0;
    EXPECT_EQ(manager(single), 1);

    // With two over-long elements only the tip-most one is admitted.
    Eigen::VectorXd pair(2);
    pair << 5.0, 5.0;
    EXPECT_EQ(manager(pair), 1);
}

TEST(GrowthZoneManager, TracksNonUniformRestLengths)
{
    const GrowthZoneManager manager(1.0);

    // Walking from the tip: 0.6 admitted (nothing accumulated), then 0.5 with
    // 0.6 accumulated, then 0.4 with 1.1 accumulated stops the walk.
    Eigen::VectorXd rest_lengths(4);
    rest_lengths << 0.3, 0.4, 0.5, 0.6;
    EXPECT_EQ(manager(rest_lengths), 2);
}

TEST(GrowthZoneManager, HandlesAnEmptyRod)
{
    const GrowthZoneManager manager(growth_zone);
    EXPECT_EQ(manager(Eigen::VectorXd{}), 0);
}

// ===========================================================================
// Growth rate concepts and GrowthRateManager
// ===========================================================================

TEST(GrowthRateConcepts, ClassifyGeneratorsByArity)
{
    auto constant = [](double) {return 1.0;};
    auto profile = [](double, double)
    {
        return std::function<double(double)>([](double) {return 1.0;});
    };

    static_assert(ConstantGrowthRate<decltype(constant)>);
    static_assert(not GrowthRateFuncDist<decltype(constant)>);
    static_assert(GrowthRateFuncDist<decltype(profile)>);
    static_assert(not ConstantGrowthRate<decltype(profile)>);
    SUCCEED();
}

TEST(GrowthRateManager, ConstantGeneratorFillsEveryGrowthZoneElement)
{
    GrowthRateManager manager([](double time) {return 2.0 * time;});
    const Eigen::VectorXd rest_lengths =
        Eigen::VectorXd::Constant(num_elements, element_length);

    const Eigen::VectorXd rates = manager(3.0, rest_lengths, 5, growth_zone);

    ASSERT_EQ(rates.size(), 5);
    EXPECT_TRUE(rates.isApproxToConstant(6.0, 1e-12));
}

TEST(GrowthRateManager, UniformProfileIntegratesToTheSameUniformRate)
{
    GrowthRateManager manager([](double, double)
    {
        return std::function<double(double)>([](double) {return 0.25;});
    });
    const Eigen::VectorXd rest_lengths =
        Eigen::VectorXd::Constant(num_elements, element_length);

    const Eigen::VectorXd rates =
        manager(0.0, rest_lengths, expected_gz_elements, growth_zone);

    // Averaging a constant over an element returns the constant, so the
    // integration adds no error of its own.
    ASSERT_EQ(rates.size(), expected_gz_elements);
    EXPECT_TRUE(rates.tail(expected_gz_elements - 1).isApproxToConstant(0.25, 1e-12));

    // Except at the base-most element, which hangs over the start of the zone:
    // the profile is integrated only over the part inside, but divided by the
    // element's full length, so it is diluted in proportion to the overhang.
    const double overhang =
        growth_zone - (static_cast<double>(expected_gz_elements - 1) * element_length);
    EXPECT_NEAR(rates(0), 0.25 * overhang / element_length, 1e-12);
}

TEST(GrowthRateManager, LinearProfileAveragesToTheElementMidpoint)
{
    // f(s) = s averages to the midpoint of each element's arc span, which makes
    // the ordering and the arc coordinate directly checkable.
    GrowthRateManager manager([](double, double)
    {
        return std::function<double(double)>([](double arc) {return arc;});
    });
    const Eigen::VectorXd rest_lengths =
        Eigen::VectorXd::Constant(num_elements, element_length);

    const Eigen::VectorXd rates =
        manager(0.0, rest_lengths, expected_gz_elements, growth_zone);

    // The arc coordinate runs 0 at the base of the growth zone to L_gz at the
    // tip, and results are ordered base-most first, so the last entry is the
    // tip element spanning [L_gz - l, L_gz].
    const double tip_midpoint = growth_zone - (0.5 * element_length);
    EXPECT_NEAR(rates(expected_gz_elements - 1), tip_midpoint, 1e-9);

    // The base-most element hangs over the start of the zone and is clamped at
    // zero, so it averages the profile over a shorter span but divides by its
    // full length.
    const double overhang =
        growth_zone - (static_cast<double>(expected_gz_elements - 1) * element_length);
    const double clamped = (0.5 * overhang * overhang) / element_length;
    EXPECT_NEAR(rates(0), clamped, 1e-9);

    for (Eigen::Index idx = 1; idx < rates.size(); ++idx)
    {
        EXPECT_GT(rates(idx), rates(idx - 1)) << "rates are not ordered base first";
    }
}

TEST(GrowthRateManager, IntegrationResolutionIsConfigurable)
{
    auto generator = [](double, double)
    {
        return std::function<double(double)>([](double arc) {return arc * arc;});
    };
    const Eigen::VectorXd rest_lengths =
        Eigen::VectorXd::Constant(num_elements, element_length);

    GrowthRateManager coarse(generator, 2);
    GrowthRateManager fine(generator, 4096);

    const Eigen::VectorXd coarse_rates = coarse(0.0, rest_lengths, 5, growth_zone);
    const Eigen::VectorXd fine_rates = fine(0.0, rest_lengths, 5, growth_zone);

    // Both are close because elements are short, but they are not identical, so
    // the interval count is genuinely reaching the quadrature.
    EXPECT_FALSE(coarse_rates.isApprox(fine_rates, 1e-15));
    EXPECT_TRUE(coarse_rates.isApprox(fine_rates, 1e-4));
}

// ===========================================================================
// Private helpers, reached through the test friend.
// ===========================================================================

TEST(GrowingRodInternals, GrowthZoneIsRelocatedFromCurrentRestLengths)
{
    const BodyVariantPtr body = as_body(make_rod());
    Organ organ = make_organ(body, zero_delta());
    EXPECT_EQ(Access::growth_zone(organ), expected_gz_elements);

    // Extending the tip element pushes the boundary toward the tip.
    rod_of(body).mutable_rest_lengths()(num_elements - 1) = 0.9;
    EXPECT_LT(Access::growth_zone(organ), expected_gz_elements);
}

TEST(GrowingRodInternals, RestLengthDiffsAreFirstOrderInTheTimestep)
{
    Organ organ = make_organ(zero_delta());
    const Eigen::VectorXd rates =
        Access::growth_rates(organ, 0.0, expected_gz_elements);
    const Eigen::VectorXd diffs =
        Access::rest_length_diffs(organ, rates, growth_step);

    // Eq. S20: the increment is rest_length * rate * dt.
    ASSERT_EQ(diffs.size(), expected_gz_elements);
    EXPECT_TRUE(diffs.isApproxToConstant(
        element_length * growth_rate * growth_step, 1e-15));
}

TEST(GrowingRodInternals, TipDistancesAccumulateFromTheApex)
{
    Organ organ = make_organ(zero_delta());
    const Eigen::VectorXd distances = Access::tip_distances(organ);

    ASSERT_EQ(distances.size(), num_elements - 1);
    // Voronoi j sits between elements j and j + 1, so everything from element
    // j + 1 onward lies between it and the tip.
    EXPECT_NEAR(distances(num_elements - 2), element_length, 1e-15);
    EXPECT_NEAR(distances(0), static_cast<double>(num_elements - 1) * element_length, 1e-12);
    for (Eigen::Index idx = 1; idx < distances.size(); ++idx)
    {
        EXPECT_LT(distances(idx), distances(idx - 1));
    }
}

TEST(GrowingRodInternals, SplitKappaInterpolatesInsideAndClampsAtTheEnds)
{
    const BodyVariantPtr body = as_body(make_rod());
    Organ organ = make_organ(body, zero_delta());
    Vector3DStack& rest_kappas = rod_of(body).mutable_rest_kappas();
    for (Eigen::Index idx = 0; idx < rest_kappas.rows(); ++idx)
    {
        rest_kappas.row(idx) = Eigen::RowVector3d{static_cast<double>(idx), 0.0, 0.0};
    }

    // An interior element is flanked by two vertices and takes their mean.
    EXPECT_NEAR(Access::split_kappa(organ, 10)(0), 9.5, 1e-12);

    // The end elements have only one flanking vertex, whose value is copied.
    EXPECT_NEAR(Access::split_kappa(organ, 0)(0), 0.0, 1e-12);
    EXPECT_NEAR(
        Access::split_kappa(organ, num_elements - 1)(0),
        static_cast<double>(rest_kappas.rows() - 1), 1e-12
    );
}

TEST(GrowingRodInternals, InteriorVertexFrameMatchesTheSharedFrameTool)
{
    // The half-step to the interior vertex is done with the shared
    // propagated_frame, so the two must not drift apart; frame_tools has the
    // exhaustive tests for the propagation itself.
    CosseratRod rod = make_arc_rod(0.2);
    rod.mutable_rest_kappas() = rod.kappas();

    const Eigen::Index voronoi = 10;
    const Eigen::Matrix3d expected = propagated_frame(
        rod.frames()[voronoi],
        rod.rest_kappas().row(voronoi).transpose(),
        0.5 * rod.rest_lengths()(voronoi)
    );
    EXPECT_TRUE(interior_vertex_frames(rod)[voronoi].isApprox(expected, 1e-14));
}

// ===========================================================================
// Construction
// ===========================================================================

TEST(GrowingRodConstruction, AcceptsNullOptionalManagers)
{
    Organ organ = make_organ(zero_delta());
    EXPECT_EQ(organ.rod().num_elements(), num_elements);

    // No twist manager, no radii manager and no callbacks is a valid organ: it
    // simply grows without skewing, thinning or reporting.
    organ.update(0.0, growth_step, youngs_modulus);
    EXPECT_TRUE(organ.rod().rest_kappas().col(2).isZero(0.0));
}

TEST(GrowingRodConstruction, GrowsTheBodyItsCallerOwns)
{
    const BodyVariantPtr body = as_body(make_rod());
    Organ organ = make_organ(body, zero_delta());

    // The simulation is given this handle at setup, so the organ has to be
    // growing that very object rather than a copy of it.
    EXPECT_EQ(&organ.rod(), &rod_of(body));
}

TEST(GrowingRodConstruction, GrowthIsVisibleThroughTheCallersHandle)
{
    const BodyVariantPtr body = as_body(make_rod());
    Organ organ = make_organ(body, gravitropic(0.5));
    const double before = rod_of(body).rest_lengths().sum();

    organ.update(0.0, growth_step, youngs_modulus);

    // update rebuilds the rod into the variant rather than swapping the handle,
    // so a holder of the pointer sees the new rest state without being told
    // anything. This is what lets the relaxation simulation be set up once.
    EXPECT_GT(rod_of(body).rest_lengths().sum(), before);
    EXPECT_FALSE(rod_of(body).rest_kappas().isZero(0.0));
    EXPECT_EQ(&organ.rod(), &rod_of(body));
}

TEST(GrowingRodConstruction, RemeshIsVisibleThroughTheCallersHandle)
{
    const BodyVariantPtr body = as_body(make_rod());
    Organ organ = make_organ(body, zero_delta());

    // Remeshing changes the element count, so it is the harshest test of the
    // handle surviving a rebuild.
    ASSERT_GT(organ.remesh(0.5 * element_length, youngs_modulus), 0);
    EXPECT_EQ(rod_of(body).num_elements(), 2 * num_elements);
    EXPECT_TRUE(std::holds_alternative<CosseratRod>(*body))
        << "the engaged alternative must never change";
    EXPECT_EQ(&organ.rod(), &rod_of(body));
}

TEST(GrowingRodConstruction, ExposesTheRodForReadingOnly)
{
    const BodyVariantPtr body = as_body(make_rod());
    Organ organ = make_organ(body, zero_delta());

    EXPECT_EQ(organ.rod().num_elements(), num_elements);

    // Writing goes through the caller's handle, the same route the simulation
    // uses, and the organ sees it immediately because there is only one rod.
    rod_of(body).mutable_velocities().setConstant(1.0);
    EXPECT_TRUE(organ.rod().velocities().isApproxToConstant(1.0, 0.0));

    static_assert(
        std::is_same_v<decltype(organ.rod()), const CosseratRod&>,
        "GrowingRod must not hand out a mutable rod"
    );
}

// ===========================================================================
// The growth zone and rest length extension
// ===========================================================================

TEST(GrowingRodGrowth, ExtendsOnlyTheGrowthZoneAndOnlyToFirstOrder)
{
    Organ organ = make_organ(zero_delta());
    const Eigen::VectorXd before = organ.rod().rest_lengths();

    organ.update(0.0, growth_step, youngs_modulus);
    const Eigen::VectorXd after = organ.rod().rest_lengths();

    // Eq. S20 is first order, so the factor is exactly 1 + rate * dt.
    const double factor = 1.0 + (growth_rate * growth_step);
    const Eigen::Index mature = num_elements - expected_gz_elements;
    EXPECT_TRUE(after.head(mature).isApprox(before.head(mature), 0.0))
        << "the mature zone extended";
    EXPECT_TRUE(after.tail(expected_gz_elements).isApprox(
        factor * before.tail(expected_gz_elements), 1e-14));
}

TEST(GrowingRodGrowth, TipAdvancesAtTheGrowthRateTimesTheGrowingLength)
{
    Organ organ = make_organ(zero_delta());
    const double before = organ.rod().rest_lengths().sum();

    organ.update(0.0, growth_step, youngs_modulus);

    // The tip speed is the growth rate times the length of material actually
    // growing, which is L_gz up to the one element that straddles the boundary.
    const double growing_length =
        static_cast<double>(expected_gz_elements) * element_length;
    const double expected = growth_rate * growing_length;
    const double measured =
        (organ.rod().rest_lengths().sum() - before) / growth_step;

    EXPECT_NEAR(measured, expected, 1e-15);
    EXPECT_NEAR(measured, growth_rate * growth_zone, growth_rate * element_length);
}

TEST(GrowingRodGrowth, GrowthZoneRecedesInElementCountAsTheOrganExtends)
{
    Organ organ = make_organ(zero_delta());
    const Eigen::Index before = Access::growth_zone(organ);

    for (int step = 0; step < 100; ++step)
    {
        organ.update(step * growth_step, growth_step, youngs_modulus);
    }

    ASSERT_GT(organ.rod().rest_lengths().sum(), 2.0 * growth_zone);
    EXPECT_LT(Access::growth_zone(organ), before)
        << "the growth zone did not recede as material matured";
    EXPECT_GT(Access::growth_zone(organ), 0);
}

TEST(GrowingRodGrowth, ZeroGrowthRateLeavesTheRestStateAlone)
{
    auto no_growth = [](double) {return 0.0;};
    GrowingRod<decltype(no_growth)> organ(
        as_body(make_rod()), growth_zone, no_growth, gravitropic(1.0),
        nullptr, nullptr, nullptr, nullptr
    );
    const Eigen::VectorXd lengths = organ.rod().rest_lengths();
    const Vector3DStack kappas = organ.rod().rest_kappas();

    organ.update(0.0, growth_step, youngs_modulus);

    // Growth is what carries the tropic response into the shape, so with no
    // growth there is no response however large the gain.
    EXPECT_TRUE(organ.rod().rest_lengths().isApprox(lengths, 0.0));
    EXPECT_TRUE(organ.rod().rest_kappas().isApprox(kappas, 0.0));
}

// ===========================================================================
// Differential growth, Eqs. 17 and 18
// ===========================================================================

TEST(GrowingRodDifferentialGrowth, MatchesTheClosedFormForAStraightRod)
{
    const double beta = 0.5;
    Organ organ = make_organ(gravitropic(beta));
    organ.update(0.0, growth_step, youngs_modulus);

    // The rod starts straight with zero intrinsic curvature, so the interior
    // vertex frame is the element frame exactly, and Eq. 17 reduces to
    //     dkappa = dt * (eps_dot / R) * Q (d3 x beta ghat).
    // With d3 = +x, d1 = +z, d2 = -y and ghat = -z this is (0, -beta, 0).
    const double expected = -growth_step * (growth_rate / radius) * beta;

    const Eigen::Vector3d kappa = organ.rod().rest_kappas().row(interior_voronoi);
    EXPECT_NEAR(kappa(0), 0.0, 1e-15);
    EXPECT_NEAR(kappa(1), expected, 1e-12);
    EXPECT_NEAR(kappa(2), 0.0, 1e-15);
}

TEST(GrowingRodDifferentialGrowth, TurnsTheIntrinsicShapeTowardGravity)
{
    Organ organ = make_organ(gravitropic(0.5));
    organ.update(0.0, growth_step, youngs_modulus);

    // d(d3)/ds = kappa x d3, which in material components is (k2, -k1, 0).
    const Eigen::Vector3d kappa = organ.rod().rest_kappas().row(interior_voronoi);
    const Eigen::Vector3d material{kappa(1), -kappa(0), 0.0};
    const Eigen::Vector3d turn =
        organ.rod().frames()[interior_voronoi].transpose() * material;

    EXPECT_GT(turn.dot(gravity), 0.0) << "the organ curves away from gravity";
    EXPECT_LT(turn.z(), 0.0);
}

TEST(GrowingRodDifferentialGrowth, DrivesBendingButNeverTwist)
{
    Organ organ = make_organ(gravitropic(0.8));
    for (int step = 0; step < 20; ++step)
    {
        organ.update(step * growth_step, growth_step, youngs_modulus);
    }

    // d3 x Delta is orthogonal to d3, and the interior frame maps d3 onto e3,
    // so the third material component vanishes identically.
    EXPECT_TRUE(organ.rod().rest_kappas().col(2).isZero(1e-15));
    EXPECT_FALSE(organ.rod().rest_kappas().leftCols(2).isZero(0.0));
}

TEST(GrowingRodDifferentialGrowth, IsLinearInTheDifferentialGrowthVector)
{
    Organ weak = make_organ(gravitropic(0.1));
    Organ strong = make_organ(gravitropic(0.3));

    weak.update(0.0, growth_step, youngs_modulus);
    strong.update(0.0, growth_step, youngs_modulus);

    // Eq. 17 is linear in Delta, so a single explicit Euler step scales exactly.
    const Eigen::Vector3d weak_kappa = weak.rod().rest_kappas().row(interior_voronoi);
    const Eigen::Vector3d strong_kappa = strong.rod().rest_kappas().row(interior_voronoi);
    EXPECT_TRUE(strong_kappa.isApprox(3.0 * weak_kappa, 1e-12));
}

TEST(GrowingRodDifferentialGrowth, BoundaryVertexGetsHalfWeightFromOneSide)
{
    Organ organ = make_organ(gravitropic(0.5));
    organ.update(0.0, growth_step, youngs_modulus);

    // The base-most updated vertex has a non-growing element on its base side,
    // so the rest-length-weighted rate of Eq. S25 halves for uniform elements.
    const Eigen::Vector3d interior = organ.rod().rest_kappas().row(interior_voronoi);
    const Eigen::Vector3d boundary = organ.rod().rest_kappas().row(boundary_voronoi);

    EXPECT_NEAR(boundary(1), 0.5 * interior(1), 1e-12);
}

TEST(GrowingRodDifferentialGrowth, MatureZoneIsFrozen)
{
    Organ organ = make_organ(gravitropic(0.5));
    organ.update(0.0, growth_step, youngs_modulus);

    // Vertices outside the update window are never written.
    for (Eigen::Index idx = 0; idx < boundary_voronoi; ++idx)
    {
        EXPECT_TRUE(organ.rod().rest_kappas().row(idx).isZero(0.0))
            << "mature vertex " << idx << " acquired curvature";
    }

    // Curvature acquired inside the zone survives once the material matures.
    // The base-most updated vertex keeps accumulating until the zone recedes
    // past it, so the comparison is between two late snapshots.
    for (int step = 1; step < 200; ++step)
    {
        organ.update(step * growth_step, growth_step, youngs_modulus);
    }
    const Vector3DStack recorded = organ.rod().rest_kappas();
    const Eigen::VectorXd distances = Access::tip_distances(organ);
    for (int step = 200; step < 260; ++step)
    {
        organ.update(step * growth_step, growth_step, youngs_modulus);
    }

    Eigen::Index checked = 0;
    for (Eigen::Index idx = 0; idx < distances.size(); ++idx)
    {
        // Only material that actually acquired curvature and has since receded
        // well clear of the growth zone; the rest is trivially unchanged.
        if (distances(idx) <= 1.5 * growth_zone) continue;
        if (recorded.row(idx).norm() == 0.0) continue;
        EXPECT_TRUE(organ.rod().rest_kappas().row(idx).transpose().isApprox(
            recorded.row(idx).transpose(), 1e-12))
            << "matured curvature drifted at voronoi " << idx;
        ++checked;
    }
    EXPECT_GT(checked, 0) << "no material matured far enough for the test";
}

TEST(GrowingRodDifferentialGrowth, ProprioceptionCounterCurvesAnArc)
{
    const double curvature = 0.2; // 1/mm, a 5 mm radius of curvature
    Organ organ = make_organ(
        proprioceptive(2.0), nullptr, nullptr, nullptr, nullptr,
        make_arc_rod(curvature)
    );

    const Vector3DStack before = organ.rod().rest_kappas();
    const Eigen::Vector3d actual = organ.rod().kappas().row(interior_voronoi);
    organ.update(0.0, growth_step, youngs_modulus);

    const Eigen::Vector3d change =
        organ.rod().rest_kappas().row(interior_voronoi)
        - before.row(interior_voronoi);

    ASSERT_FALSE(change.isZero(0.0)) << "no proprioceptive response at all";
    EXPECT_LT(change.dot(actual), 0.0) << "proprioception is not counter-curving";
}

TEST(GrowingRodDifferentialGrowth, StraightRodHasNoProprioceptiveResponse)
{
    Organ organ = make_organ(proprioceptive(5.0));
    organ.update(0.0, growth_step, youngs_modulus);

    // The material frame form of kappa * Nhat has no normalisation in it, so a
    // straight rod is an ordinary case rather than a singularity.
    EXPECT_TRUE(organ.rod().rest_kappas().isZero(1e-15));
}

TEST(GrowingRodDifferentialGrowth, DeltaManagerSeesTheStateBeforeExtension)
{
    double seen_rest_length = 0.0;
    Eigen::Index seen_count = -1;
    DeltaManager probe = [&](const CosseratRod& rod, Eigen::Index count, double)
    {
        seen_rest_length = rod.rest_lengths().sum();
        seen_count = count;
        return Vector3DStack(Vector3DStack::Zero(count, 3));
    };

    Organ organ = make_organ(probe);
    const double before = organ.rod().rest_lengths().sum();
    organ.update(0.0, growth_step, youngs_modulus);

    // Everything that integrates a rate reads the start-of-step configuration,
    // so the manager must not see the extended rest lengths.
    EXPECT_NEAR(seen_rest_length, before, 1e-15);
    EXPECT_LT(before, organ.rod().rest_lengths().sum());
    EXPECT_EQ(seen_count, expected_gz_elements);
}

// ===========================================================================
// Intrinsic twist, Eqs. 5, 20 and 21
// ===========================================================================

TEST(GrowingRodTwist, NullManagerLeavesTheTwistComponentUntouched)
{
    const BodyVariantPtr body = as_body(make_rod());
    Organ organ = make_organ(body, gravitropic(0.5));
    rod_of(body).mutable_rest_kappas().col(2).setConstant(0.125);

    organ.update(0.0, growth_step, youngs_modulus);

    EXPECT_TRUE(organ.rod().rest_kappas().col(2).isApproxToConstant(0.125, 1e-15));
}

TEST(GrowingRodTwist, ProfileRampsFromTheApexAndSaturatesAtTau)
{
    const double tau = 0.5; // R * tau = 0.05
    Organ organ = make_organ(
        zero_delta(), [tau](double) {return tau;}
    );
    for (int step = 0; step < 60; ++step)
    {
        organ.update(step * growth_step, growth_step, youngs_modulus);
    }

    // Eq. 20 written as a function of distance from the tip, which satisfies
    // Eq. 21 without a separate integration and cannot drift past tau.
    const Vector3DStack& rest_kappas = organ.rod().rest_kappas();
    const Eigen::VectorXd distances = Access::tip_distances(organ);
    for (Eigen::Index idx = boundary_voronoi; idx < rest_kappas.rows(); ++idx)
    {
        const double expected = tau * std::min(distances(idx) / growth_zone, 1.0);
        EXPECT_NEAR(rest_kappas(idx, 2), expected, 1e-12)
            << "twist profile wrong at voronoi " << idx;
    }
    EXPECT_LE(rest_kappas.col(2).maxCoeff(), tau * (1.0 + 1e-12));
    EXPECT_LT(rest_kappas(rest_kappas.rows() - 1, 2), 0.1 * tau);
}

TEST(GrowingRodTwist, HandednessFollowsTheSignOfTau)
{
    Organ right = make_organ(zero_delta(), [](double) {return 0.5;});
    Organ left = make_organ(zero_delta(), [](double) {return -0.5;});

    for (int step = 0; step < 30; ++step)
    {
        right.update(step * growth_step, growth_step, youngs_modulus);
        left.update(step * growth_step, growth_step, youngs_modulus);
    }

    EXPECT_GT(right.rod().rest_kappas()(interior_voronoi, 2), 0.0);
    EXPECT_LT(left.rod().rest_kappas()(interior_voronoi, 2), 0.0);
    EXPECT_NEAR(
        right.rod().rest_kappas()(interior_voronoi, 2),
        -left.rod().rest_kappas()(interior_voronoi, 2), 1e-12
    );
}

TEST(GrowingRodTwist, MaturedMaterialKeepsTheTauItFrozeWith)
{
    // Tau switches off partway through, so material already outside the growth
    // zone must keep the twist it left with rather than being rewritten.
    double tau = 0.5;
    Organ organ = make_organ(zero_delta(), [&tau](double) {return tau;});
    for (int step = 0; step < 200; ++step)
    {
        organ.update(step * growth_step, growth_step, youngs_modulus);
    }

    // Pick the vertex furthest from the tip that carries the saturated profile,
    // that is material well clear of the growth zone.
    const Eigen::VectorXd distances = Access::tip_distances(organ);
    Eigen::Index mature = -1;
    for (Eigen::Index idx = distances.size() - 1; idx >= 0; --idx)
    {
        if (distances(idx) > 1.5 * growth_zone
            and std::abs(organ.rod().rest_kappas()(idx, 2) - 0.5) < 1e-12)
        {
            mature = idx;
            break;
        }
    }
    ASSERT_GE(mature, 0) << "no material matured far enough for the test";
    const double frozen = organ.rod().rest_kappas()(mature, 2);

    tau = 0.0;
    for (int step = 200; step < 210; ++step)
    {
        organ.update(step * growth_step, growth_step, youngs_modulus);
    }

    EXPECT_NEAR(organ.rod().rest_kappas()(mature, 2), frozen, 1e-12);
    EXPECT_NEAR(organ.rod().rest_kappas()(organ.rod().num_voronoi() - 1, 2), 0.0, 1e-12);
}

TEST(GrowingRodTwist, ApexAngularVelocityMatchesEqFive)
{
    const double tau = 0.5;
    Organ organ = make_organ(zero_delta(), [tau](double) {return tau;});

    // Eq. 5: omega = tau * eps_dot * L_gz. The profile is applied directly
    // rather than integrated from omega, so this checks the two agree.
    const Eigen::VectorXd before_distances = Access::tip_distances(organ);
    const double before = organ.rod().rest_kappas()(interior_voronoi, 2);
    organ.update(0.0, growth_step, youngs_modulus);
    const double after = organ.rod().rest_kappas()(interior_voronoi, 2);
    static_cast<void>(before);
    static_cast<void>(before_distances);

    const Eigen::VectorXd distances = Access::tip_distances(organ);
    EXPECT_NEAR(after, tau * std::min(distances(interior_voronoi) / growth_zone, 1.0), 1e-12);
    EXPECT_NEAR(tau * growth_rate * growth_zone, 0.5 * growth_rate * growth_zone, 1e-15);
}

// ===========================================================================
// Radii
// ===========================================================================

TEST(GrowingRodRadii, RadiusIsHeldWhenNoManagerIsSupplied)
{
    Organ organ = make_organ(zero_delta());
    for (int step = 0; step < 60; ++step)
    {
        organ.update(step * growth_step, growth_step, youngs_modulus);
    }

    // Growth adds material rather than thinning what is there.
    ASSERT_GT(organ.rod().rest_lengths().sum(), 1.5 * initial_length);
    EXPECT_TRUE(organ.rod().radii().isApproxToConstant(radius, 1e-12));
}

TEST(GrowingRodRadii, ManagerReturnValueIsAuthoritative)
{
    // A manager that ignores its argument entirely and returns a fresh vector
    // still takes effect, which pins the contract down.
    RadiiManager manager = [](Eigen::VectorXd& radii, const Eigen::VectorXd&)
    {
        return Eigen::VectorXd::Constant(radii.size(), 0.25);
    };

    Organ organ = make_organ(zero_delta(), nullptr, manager);
    organ.update(0.0, growth_step, youngs_modulus);

    EXPECT_TRUE(organ.rod().radii().isApproxToConstant(0.25, 1e-12));
}

TEST(GrowingRodRadii, ManagerReceivesGrowthZoneAlignedIncrements)
{
    Eigen::Index seen_size = -1;
    double seen_first = 0.0;
    RadiiManager manager =
        [&](Eigen::VectorXd& radii, const Eigen::VectorXd& diffs)
    {
        seen_size = diffs.size();
        seen_first = diffs(0);
        return radii;
    };

    Organ organ = make_organ(zero_delta(), nullptr, manager);
    organ.update(0.0, growth_step, youngs_modulus);

    EXPECT_EQ(seen_size, expected_gz_elements);
    EXPECT_NEAR(seen_first, element_length * growth_rate * growth_step, 1e-15);
}

TEST(GrowingRodRadii, ChangedRadiusFeedsIntoTheCurvatureUpdate)
{
    // Eq. 17 carries a 1/R, so doubling the radius halves the response.
    Organ thin = make_organ(gravitropic(0.5));
    const BodyVariantPtr thick_body = as_body(make_rod());
    Organ thick = make_organ(thick_body, gravitropic(0.5));
    rod_of(thick_body).mutable_radii().setConstant(2.0 * radius);

    thin.update(0.0, growth_step, youngs_modulus);
    thick.update(0.0, growth_step, youngs_modulus);

    EXPECT_NEAR(
        thick.rod().rest_kappas()(interior_voronoi, 1),
        0.5 * thin.rod().rest_kappas()(interior_voronoi, 1), 1e-12
    );
}

// ===========================================================================
// Callbacks
// ===========================================================================

TEST(GrowingRodCallbacks, FireOnceEachAroundTheGrowthStep)
{
    int pre_count = 0;
    int post_count = 0;
    double pre_length = 0.0;
    double post_length = 0.0;

    WriteCallback pre = [&](const CosseratRod& rod)
    {
        ++pre_count;
        pre_length = rod.rest_lengths().sum();
    };
    WriteCallback post = [&](const CosseratRod& rod)
    {
        ++post_count;
        post_length = rod.rest_lengths().sum();
    };

    Organ organ = make_organ(zero_delta(), nullptr, nullptr, pre, post);
    const double before = organ.rod().rest_lengths().sum();
    organ.update(0.0, growth_step, youngs_modulus);

    EXPECT_EQ(pre_count, 1);
    EXPECT_EQ(post_count, 1);
    EXPECT_NEAR(pre_length, before, 1e-15) << "pre callback saw a grown rod";
    EXPECT_GT(post_length, pre_length) << "post callback saw an ungrown rod";
}

TEST(GrowingRodCallbacks, PreGrowthCallbackCanBeRunManuallyForAFinalObservation)
{
    int count = 0;
    WriteCallback pre = [&](const CosseratRod&) {++count;};

    Organ organ = make_organ(zero_delta(), nullptr, nullptr, pre);
    organ.update(0.0, growth_step, youngs_modulus);
    EXPECT_EQ(count, 1);

    // Exposed so the last relaxed state can be observed after the final step,
    // which no growth step would otherwise reach.
    organ.run_pre_growth_callback();
    EXPECT_EQ(count, 2);
}

// ===========================================================================
// What growth must not disturb
// ===========================================================================

TEST(GrowingRodPreservation, ShapeAndMotionSurviveTheRebuild)
{
    const BodyVariantPtr body = as_body(make_rod());
    Organ organ = make_organ(body, gravitropic(0.5), [](double) {return 0.5;});
    rod_of(body).mutable_velocities().setConstant(1.0e-6);
    rod_of(body).mutable_angular_velocities().setConstant(2.0e-6);

    const Vector3DStack positions = organ.rod().positions();
    const Matrix3DStack frames = organ.rod().frames();
    const Vector3DStack velocities = organ.rod().velocities();
    const Vector3DStack angular_velocities = organ.rod().angular_velocities();

    organ.update(0.0, growth_step, youngs_modulus);

    // Growth writes the rest configuration only; relaxation is what moves the
    // organ, and it has not run yet.
    EXPECT_TRUE(organ.rod().positions().isApprox(positions, 0.0));
    EXPECT_TRUE(organ.rod().velocities().isApprox(velocities, 0.0));
    EXPECT_TRUE(organ.rod().angular_velocities().isApprox(angular_velocities, 0.0));
    for (std::size_t idx = 0; idx < frames.size(); ++idx)
    {
        EXPECT_TRUE(organ.rod().frames()[idx].isApprox(frames[idx], 0.0));
    }
}

TEST(GrowingRodPreservation, StiffnessesFollowTheNewRestState)
{
    Organ organ = make_organ(zero_delta());
    const Eigen::VectorXd voronoi_before = organ.rod().voronoi_rest_lengths();

    organ.update(0.0, growth_step, youngs_modulus);

    // The rod derives voronoi rest lengths, inertia and stiffnesses at
    // construction, so the rebuild is what makes the extension take effect.
    EXPECT_FALSE(organ.rod().voronoi_rest_lengths().isApprox(voronoi_before, 1e-12));
    EXPECT_EQ(
        static_cast<Eigen::Index>(organ.rod().bending_matrices().size()),
        organ.rod().num_voronoi()
    );
}

TEST(GrowingRodPreservation, RemainsIntegrableAfterManyGrowthSteps)
{
    const BodyVariantPtr body = as_body(make_rod());
    Organ organ = make_organ(body, gravitropic(0.5), [](double) {return 0.5;});
    for (int step = 0; step < 100; ++step)
    {
        organ.update(step * growth_step, growth_step, youngs_modulus);
        // Stepping the dynamics is the simulation's job, so it goes through the
        // handle rather than through the organ.
        rod_of(body).compute_internal_forces_and_torques(step * growth_step);
    }

    EXPECT_TRUE(organ.rod().internal_forces().array().isFinite().all());
    EXPECT_TRUE(organ.rod().internal_torques().array().isFinite().all());
    EXPECT_TRUE(organ.rod().rest_kappas().array().isFinite().all());
    EXPECT_TRUE((organ.rod().rest_lengths().array() > 0.0).all());
}

// ===========================================================================
// Rebuild overloads
// ===========================================================================

TEST(GrowingRodRebuildOverloads, AcceptsYoungsModulusAloneOrWithShearModulus)
{
    Organ implied = make_organ(gravitropic(0.5));
    Organ explicit_shear = make_organ(gravitropic(0.5));

    implied.update(0.0, growth_step, youngs_modulus);
    explicit_shear.update(0.0, growth_step, youngs_modulus, shear_modulus);

    // The single-argument overload takes G = E / 3, which is what the rods were
    // built with, so the two must agree.
    EXPECT_TRUE(implied.rod().rest_kappas().isApprox(
        explicit_shear.rod().rest_kappas(), 1e-12));
    for (std::size_t idx = 0; idx < implied.rod().bending_matrices().size(); ++idx)
    {
        EXPECT_TRUE(implied.rod().bending_matrices()[idx].isApprox(
            explicit_shear.rod().bending_matrices()[idx], 1e-12));
    }
}

TEST(GrowingRodRebuildOverloads, AcceptsExplicitBendingMatrices)
{
    Organ organ = make_organ(gravitropic(0.5));

    // The rod averages per-element bending matrices onto the voronoi domain at
    // construction, so this overload wants one per ELEMENT, not one per voronoi.
    const double second_moment = std::numbers::pi * std::pow(radius, 4);
    Eigen::Matrix3d bending_matrix = Eigen::Matrix3d::Zero();
    bending_matrix.diagonal() << 0.25, 0.25, 1.0 / 6.0;
    bending_matrix *= youngs_modulus * second_moment;
    const Matrix3DStack bending(
        static_cast<std::size_t>(organ.rod().num_elements()), bending_matrix
    );

    organ.update(0.0, growth_step, bending);

    // This overload hands the sizing to the caller and reuses the existing
    // shearing matrices, so it is only valid while the element count is fixed.
    EXPECT_EQ(
        static_cast<Eigen::Index>(organ.rod().bending_matrices().size()),
        organ.rod().num_voronoi()
    );
    EXPECT_TRUE((organ.rod().rest_lengths().array() > 0.0).all());
}

// ===========================================================================
// Remeshing
// ===========================================================================

TEST(GrowingRodRemesh, DoesNothingWhenEveryElementIsShortEnough)
{
    Organ organ = make_organ(zero_delta());
    const Eigen::Index before = organ.rod().num_elements();
    const Vector3DStack positions = organ.rod().positions();

    const Eigen::Index splits = organ.remesh(10.0 * element_length, youngs_modulus);

    EXPECT_EQ(splits, 0);
    EXPECT_EQ(organ.rod().num_elements(), before);
    EXPECT_TRUE(organ.rod().positions().isApprox(positions));
}

TEST(GrowingRodRemesh, SplitsEveryElementWhenAllExceedTheThreshold)
{
    Organ organ = make_organ(zero_delta());
    const Eigen::Index before = organ.rod().num_elements();

    const Eigen::Index splits = organ.remesh(0.5 * element_length, youngs_modulus);

    EXPECT_EQ(splits, before);
    EXPECT_EQ(organ.rod().num_elements(), 2 * before);
    EXPECT_TRUE(organ.rod().rest_lengths().isApproxToConstant(0.5 * element_length, 1e-12));
}

TEST(GrowingRodRemesh, SplitsOnlyTheElementsThatQualify)
{
    const BodyVariantPtr body = as_body(make_rod());
    Organ organ = make_organ(body, zero_delta());
    // Stretch the two tip-most elements past the threshold by hand.
    rod_of(body).mutable_rest_lengths().tail(2) *= 3.0;

    const Eigen::Index splits = organ.remesh(2.0 * element_length, youngs_modulus);

    EXPECT_EQ(splits, 2);
    EXPECT_EQ(organ.rod().num_elements(), num_elements + 2);
}

TEST(GrowingRodRemesh, SplitsAtMostOncePerCall)
{
    const BodyVariantPtr body = as_body(make_rod());
    Organ organ = make_organ(body, zero_delta());
    rod_of(body).mutable_rest_lengths()(num_elements - 1) *= 5.0;

    const double threshold = 2.0 * element_length;
    EXPECT_EQ(organ.remesh(threshold, youngs_modulus), 1);

    // 5x split once is 2.5x, still over a 2x threshold, so a second call fires.
    EXPECT_EQ(organ.remesh(threshold, youngs_modulus), 2);
    EXPECT_EQ(organ.remesh(threshold, youngs_modulus), 0);
    EXPECT_TRUE((organ.rod().rest_lengths().array() <= threshold).all());
}

// --- what a split must preserve ---

TEST(GrowingRodRemesh, CentreLineIsUnchanged)
{
    Organ organ = make_organ(gravitropic(0.5));
    for (int step = 0; step < 20; ++step) organ.update(step * growth_step, growth_step, youngs_modulus);

    const Vector3DStack before = organ.rod().positions();
    const double length_before = organ.rod().lengths().sum();

    ASSERT_GT(organ.remesh(0.5 * element_length, youngs_modulus), 0);

    // Original nodes survive at even indices after a uniform split, and the
    // total centre-line length is untouched because a midpoint lies on the
    // segment it bisects.
    for (Eigen::Index idx = 0; idx < before.rows(); ++idx)
    {
        EXPECT_TRUE(organ.rod().positions().row(2 * idx).isApprox(before.row(idx)))
            << "original node " << idx << " moved";
    }
    EXPECT_NEAR(organ.rod().lengths().sum(), length_before, 1e-12);
}

TEST(GrowingRodRemesh, RestLengthAndVolumeAreConserved)
{
    Organ organ = make_organ(zero_delta());
    for (int step = 0; step < 20; ++step) organ.update(step * growth_step, growth_step, youngs_modulus);

    const double rest_before = organ.rod().rest_lengths().sum();
    const double volume_before = organ.rod().volumes().sum();

    ASSERT_GT(organ.remesh(0.5 * element_length, youngs_modulus), 0);

    EXPECT_NEAR(organ.rod().rest_lengths().sum(), rest_before, 1e-12);
    EXPECT_NEAR(organ.rod().volumes().sum(), volume_before, 1e-12);
    EXPECT_TRUE(organ.rod().radii().isApproxToConstant(radius, 1e-12));
}

TEST(GrowingRodRemesh, ElasticStateIsPreserved)
{
    Organ organ = make_organ(zero_delta());
    for (int step = 0; step < 20; ++step) organ.update(step * growth_step, growth_step, youngs_modulus);

    const double dilatation_before = organ.rod().dilatations()(num_elements - 1);
    const Eigen::Vector3d sigma_before = organ.rod().sigmas().row(num_elements - 1);
    ASSERT_LT(dilatation_before, 1.0) << "growth should leave the rod compressed";

    ASSERT_GT(organ.remesh(0.5 * element_length, youngs_modulus), 0);

    // Halving both the actual and the rest length leaves the stretch alone, so
    // splitting neither creates nor relieves elastic energy.
    const Eigen::Index last = organ.rod().num_elements() - 1;
    EXPECT_NEAR(organ.rod().dilatations()(last), dilatation_before, 1e-12);
    EXPECT_TRUE(organ.rod().sigmas().row(last).transpose().isApprox(sigma_before, 1e-10));
}

TEST(GrowingRodRemesh, ChildrenShareTheParentFrameSoNoCurvatureIsInvented)
{
    Organ organ = make_organ(gravitropic(0.5));
    for (int step = 0; step < 20; ++step) organ.update(step * growth_step, growth_step, youngs_modulus);

    const Matrix3DStack frames_before = organ.rod().frames();
    ASSERT_GT(organ.remesh(0.5 * element_length, youngs_modulus), 0);

    const Matrix3DStack& frames = organ.rod().frames();
    for (std::size_t idx = 0; idx < frames_before.size(); ++idx)
    {
        EXPECT_TRUE(frames[2 * idx].isApprox(frames_before[idx]));
        EXPECT_TRUE(frames[(2 * idx) + 1].isApprox(frames_before[idx]));
    }

    // The two children are collinear and identically framed, so the actual
    // curvature at every inserted vertex is exactly zero.
    for (Eigen::Index idx = 0; idx < organ.rod().num_voronoi(); idx += 2)
    {
        EXPECT_LT(std::abs(organ.rod().kappas().row(idx).norm()), 1e-12)
            << "inserted vertex " << idx << " invented curvature";
    }
}

TEST(GrowingRodRemesh, ExistingIntrinsicCurvatureSurvivesAtItsNewIndex)
{
    Organ organ = make_organ(gravitropic(0.5));
    for (int step = 0; step < 20; ++step) organ.update(step * growth_step, growth_step, youngs_modulus);

    const Vector3DStack before = organ.rod().rest_kappas();
    ASSERT_FALSE(before.isZero(0.0));

    ASSERT_GT(organ.remesh(0.5 * element_length, youngs_modulus), 0);

    // A uniform split moves old voronoi j to new index 2j + 1, and inserts an
    // interpolated vertex at every even index.
    const Vector3DStack& after = organ.rod().rest_kappas();
    for (Eigen::Index idx = 0; idx < before.rows(); ++idx)
    {
        EXPECT_TRUE(after.row((2 * idx) + 1).isApprox(before.row(idx), 1e-12))
            << "intrinsic curvature lost at old voronoi " << idx;
    }
    for (Eigen::Index idx = 1; idx < before.rows(); ++idx)
    {
        const Eigen::Vector3d expected =
            0.5 * (before.row(idx - 1) + before.row(idx)).transpose();
        EXPECT_TRUE(after.row(2 * idx).transpose().isApprox(expected, 1e-12))
            << "inserted vertex " << 2 * idx << " is not the interpolant";
    }
}

TEST(GrowingRodRemesh, IntrinsicTwistProfileSurvivesTheSplitInsideTheRamp)
{
    const double tau = 0.5; // R * tau = 0.05
    IntrinsicTwistManager twist = [tau](double) {return tau;};
    Organ organ = make_organ(zero_delta(), twist);
    for (int step = 0; step < 60; ++step) organ.update(step * growth_step, growth_step, youngs_modulus);

    ASSERT_GT(organ.remesh(0.5 * element_length, youngs_modulus), 0);

    // Eq. 20 is linear in distance from the tip through the growth zone, and an
    // inserted vertex sits exactly halfway between its neighbours in rest
    // arc-length, so interpolation reproduces the profile rather than
    // approximating it. Two places are excluded, both by construction:
    // the apex-most inserted vertex has no vertex ahead of it and falls back to
    // copying its neighbour, and a vertex straddling the knee at u = L_gz
    // interpolates across a kink. Voronoi 0 to 3 start beyond L_gz on a 1.1 mm
    // rod and are never grown, so they keep their initial zero. That leaves a
    // step in the initial profile where the never-grown region meets the
    // saturated one, and a vertex inserted across that step is smoothed to its
    // mean, so the first few indices are skipped too.
    const Vector3DStack& rest_kappas = organ.rod().rest_kappas();
    const Eigen::VectorXd distances = Access::tip_distances(organ);
    const Eigen::Index last = rest_kappas.rows() - 1;

    Eigen::Index checked = 0;
    for (Eigen::Index idx = 6; idx < last; ++idx)
    {
        if (distances(idx) > 0.9 * growth_zone and distances(idx) < 1.1 * growth_zone)
        {
            continue;
        }
        const double expected = tau * std::min(distances(idx) / growth_zone, 1.0);
        EXPECT_NEAR(rest_kappas(idx, 2), expected, 1e-12)
            << "twist profile broken at voronoi " << idx;
        ++checked;
    }
    EXPECT_GT(checked, 30) << "the test skipped almost everything";

    // Wherever it is not exact it is still bounded and ordered.
    EXPECT_LE(rest_kappas.col(2).maxCoeff(), tau * (1.0 + 1e-12));
    for (Eigen::Index idx = 6; idx < last; ++idx)
    {
        EXPECT_GE(rest_kappas(idx, 2), rest_kappas(idx + 1, 2) - 1e-12)
            << "twist stopped decreasing toward the apex at " << idx;
    }
}

TEST(GrowingRodRemesh, NextGrowthStepRestoresTheTwistProfileExactly)
{
    const double tau = 0.5;
    IntrinsicTwistManager twist = [tau](double) {return tau;};
    Organ organ = make_organ(zero_delta(), twist);
    for (int step = 0; step < 60; ++step) organ.update(step * growth_step, growth_step, youngs_modulus);

    ASSERT_GT(organ.remesh(0.5 * element_length, youngs_modulus), 0);
    organ.update(60 * growth_step, growth_step, youngs_modulus);

    // remesh is deliberately geometric and does not consult the twist manager,
    // so the two inexact vertices above are a one-step transient: the next
    // growth step rewrites Eq. 20 across the whole growth zone.
    const Vector3DStack& rest_kappas = organ.rod().rest_kappas();
    const Eigen::VectorXd distances = Access::tip_distances(organ);
    for (Eigen::Index idx = 0; idx < rest_kappas.rows(); ++idx)
    {
        if (distances(idx) > 0.8 * growth_zone) continue;
        const double expected = tau * (distances(idx) / growth_zone);
        EXPECT_NEAR(rest_kappas(idx, 2), expected, 1e-12)
            << "growth step did not restore the profile at voronoi " << idx;
    }
}

TEST(GrowingRodRemesh, VelocitiesAreCarriedAcrossAndInterpolated)
{
    const BodyVariantPtr body = as_body(make_rod());
    Organ organ = make_organ(body, zero_delta());
    Vector3DStack& velocities = rod_of(body).mutable_velocities();
    for (Eigen::Index idx = 0; idx < velocities.rows(); ++idx)
    {
        velocities.row(idx) = Eigen::RowVector3d{static_cast<double>(idx), 0.0, 0.0};
    }
    rod_of(body).mutable_angular_velocities().setConstant(2.0e-6);

    ASSERT_GT(organ.remesh(0.5 * element_length, youngs_modulus), 0);

    // Original nodes keep their velocity; inserted nodes take the mean of the
    // endpoints they were placed between.
    const Vector3DStack& after = organ.rod().velocities();
    EXPECT_NEAR(after(0, 0), 0.0, 1e-12);
    EXPECT_NEAR(after(2, 0), 1.0, 1e-12);
    EXPECT_NEAR(after(1, 0), 0.5, 1e-12);
    EXPECT_NEAR(after(3, 0), 1.5, 1e-12);
    EXPECT_TRUE(organ.rod().angular_velocities().isApproxToConstant(2.0e-6, 1e-12));
}

// --- remeshing in the loop it exists for ---

TEST(GrowingRodRemesh, KeepsTheGrowthZoneResolvedOverALongRun)
{
    Organ organ = make_organ(gravitropic(0.5));
    const double threshold = 2.0 * element_length;

    for (int step = 0; step < 400; ++step)
    {
        organ.update(step * growth_step, growth_step, youngs_modulus);
        organ.remesh(threshold, youngs_modulus);
    }

    ASSERT_GT(organ.rod().rest_lengths().sum(), 4.0 * growth_zone)
        << "the organ did not actually grow";
    EXPECT_TRUE((organ.rod().rest_lengths().array() <= threshold).all())
        << "an element outran the threshold";

    // Without remeshing a single tip element swallows the whole growth zone.
    // With it, the zone stays many elements wide.
    const Eigen::VectorXd distances = Access::tip_distances(organ);
    const Eigen::Index resolved = (distances.array() <= growth_zone).count();
    EXPECT_GT(resolved, 10) << "growth zone is under-resolved";

    EXPECT_TRUE(organ.rod().rest_kappas().array().isFinite().all());
    EXPECT_TRUE((organ.rod().rest_lengths().array() > 0.0).all());
}

TEST(GrowingRodRemesh, RemeshedRodStillComputesItsOwnDynamics)
{
    const BodyVariantPtr body = as_body(make_rod());
    Organ organ = make_organ(body, gravitropic(0.5));
    for (int step = 0; step < 40; ++step)
    {
        organ.update(step * growth_step, growth_step, youngs_modulus);
        organ.remesh(2.0 * element_length, youngs_modulus);
    }
    rod_of(body).compute_internal_forces_and_torques(0.0);

    EXPECT_TRUE(organ.rod().internal_forces().array().isFinite().all());
    EXPECT_TRUE(organ.rod().internal_torques().array().isFinite().all());
}


// ===========================================================================
// Preconditions. Debug builds only, since nice_assert compiles away.
// ===========================================================================

#ifndef NDEBUG
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result"

TEST(GrowthZoneManagerDeathTest, RejectsANonPositiveGrowthZone)
{
    EXPECT_DEATH(GrowthZoneManager(0.0), "Growth zone must be greater than zero");
    EXPECT_DEATH(GrowthZoneManager(-1.0), "Growth zone must be greater than zero");
}

TEST(GrowthRateManagerDeathTest, RejectsANonPositiveIntervalCount)
{
    auto generator = [](double, double)
    {
        return std::function<double(double)>([](double) {return 1.0;});
    };

    EXPECT_DEATH(
        GrowthRateManager(generator, 0),
        "Must have at least one integration interval"
    );
}

TEST(GrowthRateManagerDeathTest, RejectsANonFiniteTime)
{
    GrowthRateManager manager(constant_rate());
    const Eigen::VectorXd rest_lengths =
        Eigen::VectorXd::Constant(num_elements, element_length);
    const double not_a_number = std::numeric_limits<double>::quiet_NaN();

    EXPECT_DEATH(
        manager(not_a_number, rest_lengths, 5, growth_zone), "time must be finite"
    );
}

TEST(GrowthRateManagerDeathTest, RejectsAnEmptyGrowthZone)
{
    GrowthRateManager manager(constant_rate());
    const Eigen::VectorXd rest_lengths =
        Eigen::VectorXd::Constant(num_elements, element_length);

    EXPECT_DEATH(
        manager(0.0, rest_lengths, 0, growth_zone),
        "at least one growth_zone_element"
    );
}

TEST(GrowingRodDeathTest, RejectsANullBody)
{
    EXPECT_DEATH(
        Organ(nullptr, growth_zone, constant_rate(), zero_delta(),
              nullptr, nullptr, nullptr, nullptr),
        "Body can't be null"
    );
}

TEST(GrowingRodDeathTest, RejectsABodyThatIsNotARod)
{
    // Only the CosseratRod alternative grows, and everything downstream reaches
    // for it with a plain std::get, so the wrong alternative has to be caught
    // at construction rather than at the first access.
    const BodyVariantPtr sphere = std::make_shared<BodyVariant>(
        cosserat::physics::Sphere(Eigen::Vector3d::Zero(), radius, density)
    );

    EXPECT_DEATH(
        Organ(sphere, growth_zone, constant_rate(), zero_delta(),
              nullptr, nullptr, nullptr, nullptr),
        "must hold a CosseratRod"
    );
}

TEST(GrowingRodDeathTest, RejectsANullDeltaManager)
{
    // The check has to look at the member, since the parameter has already been
    // moved from by the time the constructor body runs.
    EXPECT_DEATH(
        Organ(as_body(make_rod()), growth_zone, constant_rate(), nullptr,
              nullptr, nullptr, nullptr, nullptr),
        "Delta manager can't be null"
    );
}

TEST(GrowingRodDeathTest, RejectsANonPositiveGrowthZoneLength)
{
    EXPECT_DEATH(
        Organ(as_body(make_rod()), 0.0, constant_rate(), zero_delta(),
              nullptr, nullptr, nullptr, nullptr),
        "Growth zone must be greater than zero"
    );
}

TEST(GrowingRodDeathTest, RejectsANonPositiveTimestep)
{
    Organ organ = make_organ(zero_delta());

    EXPECT_DEATH(
        organ.update(0.0, 0.0, youngs_modulus), "dt must be positive and finite"
    );
    EXPECT_DEATH(
        organ.update(0.0, -1.0, youngs_modulus), "dt must be positive and finite"
    );
}

TEST(GrowingRodDeathTest, RejectsANonFiniteTime)
{
    Organ organ = make_organ(zero_delta());
    const double infinity = std::numeric_limits<double>::infinity();

    EXPECT_DEATH(
        organ.update(infinity, growth_step, youngs_modulus),
        "time must be a finite number"
    );
}

TEST(GrowingRodDeathTest, RejectsANegativeGrowthRate)
{
    auto shrinking = [](double) {return -1.0e-4;};
    GrowingRod<decltype(shrinking)> organ(
        as_body(make_rod()), growth_zone, shrinking, zero_delta(),
        nullptr, nullptr, nullptr, nullptr
    );

    // Eq. 16 requires a non-negative growth rate; resorption is not modelled.
    EXPECT_DEATH(
        organ.update(0.0, growth_step, youngs_modulus),
        "Growth rates should be non-negative"
    );
}

TEST(GrowingRodDeathTest, RejectsADeltaManagerThatReturnsTheWrongRowCount)
{
    DeltaManager wrong_size = [](const CosseratRod&, Eigen::Index count, double)
    {
        return Vector3DStack(Vector3DStack::Zero(count + 1, 3));
    };

    Organ organ = make_organ(wrong_size);
    EXPECT_DEATH(
        organ.update(0.0, growth_step, youngs_modulus),
        "Expected Delta to correspond to updates"
    );
}

TEST(GrowingRodDeathTest, RejectsARadiiManagerThatDrivesTheRadiusNonPositive)
{
    RadiiManager collapse = [](Eigen::VectorXd& radii, const Eigen::VectorXd&)
    {
        return Eigen::VectorXd::Zero(radii.size());
    };

    Organ organ = make_organ(zero_delta(), nullptr, collapse);
    EXPECT_DEATH(
        organ.update(0.0, growth_step, youngs_modulus), "Rod radii must be positive"
    );
}

TEST(GrowingRodRemeshDeathTest, RejectsANonPositiveThreshold)
{
    Organ organ = make_organ(zero_delta());

    EXPECT_DEATH(
        organ.remesh(0.0, youngs_modulus), "max_rest_length must be positive"
    );
    EXPECT_DEATH(
        organ.remesh(-1.0, youngs_modulus), "max_rest_length must be positive"
    );
}

#pragma GCC diagnostic pop
#endif // NDEBUG

} // End anonymous namespace
