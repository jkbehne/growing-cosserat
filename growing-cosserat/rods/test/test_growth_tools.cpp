#include <growing-cosserat/rods/frame_tools.hpp>
#include <growing-cosserat/rods/growth_tools.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <variant>
#include <limits>
#include <numbers>
#include <utility>

#include <Eigen/Core>

#include <cosserat/math/types.hpp>
#include <cosserat/physics/bodies.hpp>
#include <cosserat/physics/rods.hpp>

namespace
{

using cosserat::Matrix3DStack;
using cosserat::Vector3DStack;
using cosserat::physics::BodyVariant;
using cosserat::physics::BodyVariantPtr;
using cosserat::physics::CosseratRod;
using cosserat::physics::straight_cosserat_rod;
using growing_cosserat::rods::bishop_frame;
using growing_cosserat::rods::Circumnutation;
using growing_cosserat::rods::circumnutation_delta;
using growing_cosserat::rods::ConstantAttractor;
using growing_cosserat::rods::constant_attractor_delta;
using growing_cosserat::rods::curvature_normal;
using growing_cosserat::rods::DeltaManager;
using growing_cosserat::rods::DifferentialGrowth;
using growing_cosserat::rods::DifferentialGrowthManager;
using growing_cosserat::rods::GrowingRod;
using growing_cosserat::rods::LineAttractor;
using growing_cosserat::rods::line_attractor_delta;
using growing_cosserat::rods::make_delta_manager;
using growing_cosserat::rods::perpendicular_stimulus;
using growing_cosserat::rods::PointAttractor;
using growing_cosserat::rods::point_attractor_delta;
using growing_cosserat::rods::Proprioception;
using growing_cosserat::rods::proprioception_delta;
using growing_cosserat::rods::stevens_sensitivity;
using growing_cosserat::rods::weber_fechner_sensitivity;

// ---------------------------------------------------------------------------
// Fixtures. Millimetre-gram-second, as elsewhere in this project.
// ---------------------------------------------------------------------------

constexpr Eigen::Index num_elements = 40;
constexpr double initial_length = 1.1;
constexpr double radius = 0.1;
constexpr double growth_zone = 1.0;
constexpr double growth_rate = 0.2 / 3600.0;
constexpr double youngs_modulus = 50.0e6;
constexpr double density = 1.0e-3;
constexpr double growth_step = 180.0;
constexpr double element_length = initial_length / static_cast<double>(num_elements);
constexpr Eigen::Index interior_voronoi = 20;

const Eigen::Vector3d gravity{0.0, 0.0, -1.0};

/** @brief Straight along +x with d1 = +z, so d2 = -y. */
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
        Vector3DStack{}, true, youngs_modulus
    );
}

/** @brief Wraps a rod in the body variant GrowingRod now takes. */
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

Organ make_organ(BodyVariantPtr body, DeltaManager delta)
{
    return Organ(
        std::move(body), growth_zone, constant_rate(), std::move(delta),
        nullptr, nullptr, nullptr, nullptr
    );
}

Organ make_organ(DeltaManager delta, CosseratRod rod = make_rod())
{
    return make_organ(as_body(std::move(rod)), std::move(delta));
}

// ===========================================================================





// ===========================================================================








// ===========================================================================






// ===========================================================================
// Sensitivity laws
// ===========================================================================

TEST(GrowthToolsSensitivity, PerpendicularStimulusRemovesTheAxialPart)
{
    const Eigen::Vector3d tangent{1.0, 0.0, 0.0};
    const Eigen::Vector3d stimulus{3.0, 4.0, 0.0};

    const Eigen::Vector3d perpendicular = perpendicular_stimulus(stimulus, tangent);

    EXPECT_NEAR(perpendicular.dot(tangent), 0.0, 1e-15);
    EXPECT_TRUE(perpendicular.isApprox(Eigen::Vector3d{0.0, 4.0, 0.0}, 1e-12));
}

TEST(GrowthToolsSensitivity, PerpendicularStimulusFollowsTheSineOfTheAngle)
{
    const Eigen::Vector3d tangent{0.0, 0.0, 1.0};
    const double angle = std::numbers::pi / 6.0;
    const double magnitude = 5.0;
    const Eigen::Vector3d stimulus =
        magnitude * Eigen::Vector3d{std::sin(angle), 0.0, std::cos(angle)};

    EXPECT_NEAR(
        perpendicular_stimulus(stimulus, tangent).norm(),
        magnitude * std::sin(angle), 1e-12
    );

    // A stimulus along the organ is sensed not at all.
    EXPECT_TRUE(perpendicular_stimulus(tangent, tangent).isZero(1e-15));
}

TEST(GrowthToolsSensitivity, WeberFechnerIsLogarithmicAboutTheReference)
{
    EXPECT_NEAR(weber_fechner_sensitivity(2.0, 0.5, 1.5, 2.0), 0.5, 1e-12);
    EXPECT_NEAR(
        weber_fechner_sensitivity(4.0, 0.5, 1.5, 2.0),
        0.5 + (1.5 * std::log(2.0)), 1e-12
    );
    EXPECT_GT(
        weber_fechner_sensitivity(8.0, 0.0, 1.0, 1.0),
        weber_fechner_sensitivity(4.0, 0.0, 1.0, 1.0)
    );
}

TEST(GrowthToolsSensitivity, StevensIsAPowerLaw)
{
    EXPECT_NEAR(stevens_sensitivity(4.0, 3.0, 0.5), 6.0, 1e-12);
    EXPECT_NEAR(stevens_sensitivity(0.0, 3.0, 0.5), 0.0, 1e-12);
    EXPECT_NEAR(stevens_sensitivity(7.0, 2.0, 0.0), 2.0, 1e-12)
        << "a zero exponent is a constant sensitivity, as for gravitropism";
}

// ===========================================================================
// Individual growth mechanisms
// ===========================================================================

TEST(GrowthToolsMechanisms, ConstantAttractorNormalisesItsDirection)
{
    const ConstantAttractor attractor{Eigen::Vector3d{0.0, 0.0, -7.0}, 0.5};
    const Eigen::Vector3d delta = constant_attractor_delta(attractor);

    // Only the direction of the supplied vector matters; the gain sets the size.
    EXPECT_NEAR(delta.norm(), 0.5, 1e-12);
    EXPECT_TRUE(delta.isApprox(0.5 * gravity, 1e-12));
}

TEST(GrowthToolsMechanisms, ConstantAttractorReversesWithANegativeGain)
{
    const Eigen::Vector3d toward =
        constant_attractor_delta(ConstantAttractor{gravity, 0.5});
    const Eigen::Vector3d away =
        constant_attractor_delta(ConstantAttractor{gravity, -0.5});

    EXPECT_TRUE(away.isApprox(-toward, 1e-12));
}

TEST(GrowthToolsMechanisms, PointAttractorAimsAtTheSourceFromEitherSide)
{
    const PointAttractor attractor{Eigen::Vector3d{0.0, 0.0, 5.0}, 0.4};

    const Eigen::Vector3d below =
        point_attractor_delta(attractor, Eigen::Vector3d{0.0, 0.0, 1.0});
    const Eigen::Vector3d above =
        point_attractor_delta(attractor, Eigen::Vector3d{0.0, 0.0, 9.0});

    // Unlike a distant stimulus the direction depends on where the organ is, so
    // an organ that overshoots turns back.
    EXPECT_TRUE(below.isApprox(0.4 * Eigen::Vector3d{0.0, 0.0, 1.0}, 1e-12));
    EXPECT_TRUE(above.isApprox(0.4 * Eigen::Vector3d{0.0, 0.0, -1.0}, 1e-12));
    EXPECT_NEAR(below.norm(), 0.4, 1e-12);
}

TEST(GrowthToolsMechanisms, LineAttractorPullsInwardAndPushesAlong)
{
    // A vertical support through the origin, with the organ 2 units out along x.
    const LineAttractor attractor{
        Eigen::Vector3d{0.0, 0.0, 0.0}, Eigen::Vector3d{0.0, 0.0, 3.0}, 0.2, 0.5
    };
    const Eigen::Vector3d delta =
        line_attractor_delta(attractor, Eigen::Vector3d{2.0, 0.0, 4.0});

    // Axial along the support, radial toward it, and the axial offset of the
    // station along the line makes no difference.
    EXPECT_TRUE(delta.isApprox(Eigen::Vector3d{-0.5, 0.0, 0.2}, 1e-12));
}

TEST(GrowthToolsMechanisms, LineAttractorRadialTermIsPerpendicularToTheSupport)
{
    const Eigen::Vector3d axis = Eigen::Vector3d{1.0, 1.0, 1.0}.normalized();
    const LineAttractor attractor{
        Eigen::Vector3d{0.5, -1.0, 2.0}, 4.0 * axis, 0.0, 1.0
    };
    const Eigen::Vector3d position{3.0, 0.0, -1.0};

    const Eigen::Vector3d delta = line_attractor_delta(attractor, position);

    // With no axial gain the response is purely radial, unit length, and points
    // from the organ back toward the support.
    EXPECT_NEAR(delta.dot(axis), 0.0, 1e-12);
    EXPECT_NEAR(delta.norm(), 1.0, 1e-12);

    const Eigen::Vector3d offset = position - attractor.location;
    const Eigen::Vector3d radial = offset - (axis * offset.dot(axis));
    EXPECT_TRUE(delta.isApprox(-radial.normalized(), 1e-12));
}

TEST(GrowthToolsMechanisms, LineAttractorReducesToTheVerticalCaseOfTheGeneralForm)
{
    // The paper fixes the axial term to lambda_0 * zhat; the generalisation
    // used here recovers that whenever the support happens to be vertical.
    const LineAttractor attractor{
        Eigen::Vector3d{1.0, 1.0, 0.0}, Eigen::Vector3d{0.0, 0.0, 1.0}, 0.3, 0.7
    };
    const Eigen::Vector3d position{2.0, 1.0, 5.0};

    const Eigen::Vector3d delta = line_attractor_delta(attractor, position);
    const Eigen::Vector3d paper_form =
        (0.3 * Eigen::Vector3d::UnitZ()) - (0.7 * Eigen::Vector3d::UnitX());

    EXPECT_TRUE(delta.isApprox(paper_form, 1e-12));
}

TEST(GrowthToolsMechanisms, CircumnutationStaysInTheCrossSectionPlane)
{
    const Eigen::Matrix3d bishop = bishop_frame(make_arc_rod(0.2).frames()[10], 0.4);
    const Eigen::Vector3d tangent = bishop.row(2);

    const Eigen::Vector3d delta = circumnutation_delta(0.6, {0.8, -0.6}, bishop);

    // The oscillator turns within the cross-section, so it can never drive
    // stretching, only bending.
    EXPECT_NEAR(delta.dot(tangent), 0.0, 1e-15);
    EXPECT_NEAR(delta.norm(), 0.6, 1e-12) << "phase pair here is a unit vector";
}

TEST(GrowthToolsMechanisms, CircumnutationRotatesWithItsPhase)
{
    const Eigen::Matrix3d bishop = bishop_frame(make_arc_rod(0.2).frames()[10], 0.4);

    const Eigen::Vector3d first = circumnutation_delta(1.0, {1.0, 0.0}, bishop);
    const Eigen::Vector3d quarter = circumnutation_delta(1.0, {0.0, 1.0}, bishop);
    const Eigen::Vector3d half = circumnutation_delta(1.0, {-1.0, 0.0}, bishop);

    EXPECT_TRUE(first.isApprox(bishop.row(0).transpose(), 1e-12));
    EXPECT_TRUE(quarter.isApprox(bishop.row(1).transpose(), 1e-12));
    EXPECT_TRUE(half.isApprox(-first, 1e-12));
    EXPECT_NEAR(first.dot(quarter), 0.0, 1e-15);
}

TEST(GrowthToolsMechanisms, ProprioceptionOpposesTheCurvature)
{
    const CosseratRod rod = make_arc_rod(0.2);
    const Eigen::Index element = 10;
    const Eigen::Vector3d kappa = rod.kappas().row(element);

    const Eigen::Vector3d delta = proprioception_delta(
        Proprioception{2.0}, rod.frames()[element], kappa
    );
    const Eigen::Vector3d normal = curvature_normal(rod.frames()[element], kappa);

    EXPECT_LT(delta.dot(normal), 0.0) << "proprioception is not counter-curving";
    EXPECT_NEAR(delta.norm(), 2.0 * std::hypot(kappa(0), kappa(1)), 1e-12);
}

TEST(GrowthToolsMechanisms, ProprioceptionVanishesOnAStraightRod)
{
    const CosseratRod rod = make_rod();
    EXPECT_TRUE(
        proprioception_delta(
            Proprioception{5.0}, rod.frames()[10], rod.kappas().row(10).transpose()
        ).isZero(1e-15)
    );
}

// ===========================================================================
// Superposition through the manager
// ===========================================================================

TEST(GrowthToolsManager, ReturnsOneRowPerUpdatedRegionBaseFirst)
{
    const CosseratRod rod = make_rod();
    DifferentialGrowth mechanisms;
    mechanisms.point_attractor = PointAttractor{Eigen::Vector3d{0.0, 0.0, 5.0}, 1.0};
    const DifferentialGrowthManager manager(mechanisms);

    const Eigen::Index count = 12;
    const Vector3DStack deltas = manager(rod, count, 0.0);

    ASSERT_EQ(deltas.rows(), count);

    // Row 0 is the base-most updated region, whose station is the node just
    // above the element it sits on.
    const Eigen::Index first = rod.num_voronoi() - count;
    const Eigen::Vector3d expected = point_attractor_delta(
        *mechanisms.point_attractor, rod.positions().row(first + 1).transpose()
    );
    EXPECT_TRUE(deltas.row(0).transpose().isApprox(expected, 1e-12));
}

TEST(GrowthToolsManager, EmptyMechanismSetProducesNoDifferentialGrowth)
{
    const DifferentialGrowthManager manager{DifferentialGrowth{}};
    EXPECT_TRUE(manager(make_rod(), 10, 0.0).isZero(0.0));
}

TEST(GrowthToolsManager, MechanismsSuperposeAdditively)
{
    const CosseratRod rod = make_arc_rod(0.2);
    const Eigen::Index count = 15;

    ConstantAttractor constant{gravity, 0.3};
    PointAttractor point{Eigen::Vector3d{2.0, 2.0, 2.0}, 0.2};
    Proprioception proprioception{0.7};

    DifferentialGrowth only_constant;
    only_constant.constant_attractor = constant;
    DifferentialGrowth only_point;
    only_point.point_attractor = point;
    DifferentialGrowth only_proprioception;
    only_proprioception.proprioception = proprioception;

    DifferentialGrowth all;
    all.constant_attractor = constant;
    all.point_attractor = point;
    all.proprioception = proprioception;

    const Vector3DStack sum =
        DifferentialGrowthManager(only_constant)(rod, count, 0.0)
        + DifferentialGrowthManager(only_point)(rod, count, 0.0)
        + DifferentialGrowthManager(only_proprioception)(rod, count, 0.0);

    // Eq. 12 assumes the mechanisms are additive, so the whole is exactly the
    // sum of its parts.
    EXPECT_TRUE(DifferentialGrowthManager(all)(rod, count, 0.0).isApprox(sum, 1e-12));
}

TEST(GrowthToolsManager, IsStatelessAcrossCopiesAndCallOrder)
{
    DifferentialGrowth mechanisms;
    mechanisms.circumnutation = Circumnutation{
        [](double time)
        {
            return std::pair<double, double>{std::cos(time), std::sin(time)};
        },
        1.0, 0.0
    };
    const DifferentialGrowthManager manager(mechanisms);
    const DeltaManager copy = manager;
    const CosseratRod rod = make_rod();

    // Everything time-dependent arrives as an argument, so a copy cannot drift
    // from the original and repeating a time repeats the answer exactly.
    const Vector3DStack first = manager(rod, 10, 1.25);
    EXPECT_TRUE(copy(rod, 10, 1.25).isApprox(first, 0.0));
    EXPECT_TRUE(manager(rod, 10, 1.25).isApprox(first, 0.0));
    EXPECT_FALSE(manager(rod, 10, 2.5).isApprox(first, 1e-6));
}

TEST(GrowthToolsManager, CircumnutationTurnsBetweenSuccessiveSteps)
{
    DifferentialGrowth mechanisms;
    mechanisms.circumnutation = Circumnutation{
        [](double time)
        {
            const double phase = (std::numbers::pi / 2.0) * time;
            return std::pair<double, double>{std::cos(phase), std::sin(phase)};
        },
        1.0, 0.0
    };
    const DifferentialGrowthManager manager(mechanisms);
    const CosseratRod rod = make_rod();

    const Eigen::Vector3d first = manager(rod, 10, 0.0).row(0);
    const Eigen::Vector3d quarter = manager(rod, 10, 1.0).row(0);
    const Eigen::Vector3d half = manager(rod, 10, 2.0).row(0);

    // A quarter turn per unit time, so responses one unit apart are orthogonal
    // and two units apart are a reversal.
    EXPECT_NEAR(first.dot(quarter), 0.0, 1e-12);
    EXPECT_TRUE(half.isApprox(-first, 1e-12));
}

TEST(GrowthToolsManager, MakeDeltaManagerProducesAUsableManager)
{
    DifferentialGrowth mechanisms;
    mechanisms.constant_attractor = ConstantAttractor{gravity, 0.5};
    const DeltaManager manager = make_delta_manager(mechanisms);

    ASSERT_NE(manager, nullptr);
    const Vector3DStack deltas = manager(make_rod(), 8, 0.0);
    ASSERT_EQ(deltas.rows(), 8);
    for (Eigen::Index idx = 0; idx < deltas.rows(); ++idx)
    {
        EXPECT_TRUE(deltas.row(idx).transpose().isApprox(0.5 * gravity, 1e-12));
    }
}

// ===========================================================================
// Driving a GrowingRod
// ===========================================================================

TEST(GrowthToolsIntegration, ConstantAttractorTurnsTheOrganTowardTheStimulus)
{
    DifferentialGrowth mechanisms;
    mechanisms.constant_attractor = ConstantAttractor{gravity, 0.5};
    Organ organ = make_organ(make_delta_manager(mechanisms));

    organ.update(0.0, growth_step, youngs_modulus);

    // d(d3)/ds = kappa x d3, which in material components is (k2, -k1, 0).
    const Eigen::Vector3d kappa = organ.rod().rest_kappas().row(interior_voronoi);
    ASSERT_FALSE(kappa.isZero(0.0));
    const Eigen::Vector3d material{kappa(1), -kappa(0), 0.0};
    const Eigen::Vector3d turn =
        organ.rod().frames()[interior_voronoi].transpose() * material;

    EXPECT_GT(turn.dot(gravity), 0.0) << "the organ curves away from the stimulus";
}

TEST(GrowthToolsIntegration, PointAttractorTurnsTheOrganTowardTheSource)
{
    // A source directly below the middle of a horizontal organ.
    const Eigen::Vector3d source{0.5, 0.0, -3.0};
    DifferentialGrowth mechanisms;
    mechanisms.point_attractor = PointAttractor{source, 0.5};
    Organ organ = make_organ(make_delta_manager(mechanisms));

    organ.update(0.0, growth_step, youngs_modulus);

    const Eigen::Vector3d kappa = organ.rod().rest_kappas().row(interior_voronoi);
    const Eigen::Vector3d material{kappa(1), -kappa(0), 0.0};
    const Eigen::Vector3d turn =
        organ.rod().frames()[interior_voronoi].transpose() * material;
    const Eigen::Vector3d station =
        organ.rod().positions().row(interior_voronoi + 1);

    EXPECT_GT(turn.dot((source - station).normalized()), 0.0);
}

TEST(GrowthToolsIntegration, ProprioceptionCounterCurvesAnArc)
{
    DifferentialGrowth mechanisms;
    mechanisms.proprioception = Proprioception{2.0};
    Organ organ = make_organ(make_delta_manager(mechanisms), make_arc_rod(0.2));

    const Vector3DStack before = organ.rod().rest_kappas();
    const Eigen::Vector3d actual = organ.rod().kappas().row(interior_voronoi);
    organ.update(0.0, growth_step, youngs_modulus);

    const Eigen::Vector3d change =
        organ.rod().rest_kappas().row(interior_voronoi) - before.row(interior_voronoi);

    ASSERT_FALSE(change.isZero(0.0));
    EXPECT_LT(change.dot(actual), 0.0) << "proprioception is not counter-curving";
}

TEST(GrowthToolsIntegration, CircumnutationAloneKeepsTheOrganFiniteAndTwistFree)
{
    DifferentialGrowth mechanisms;
    mechanisms.circumnutation = Circumnutation{
        [](double time)
        {
            const double phase = (2.0 * std::numbers::pi) * time / (30.0 * growth_step);
            return std::pair<double, double>{std::cos(phase), std::sin(phase)};
        },
        0.5, 0.0
    };
    Organ organ = make_organ(make_delta_manager(mechanisms));

    for (int step = 0; step < 60; ++step)
    {
        organ.update(step * growth_step, growth_step, youngs_modulus);
    }

    // The oscillator lives in the cross-section, so like every other
    // differential growth term it bends without twisting.
    EXPECT_TRUE(organ.rod().rest_kappas().col(2).isZero(1e-14));
    EXPECT_FALSE(organ.rod().rest_kappas().leftCols(2).isZero(0.0));
    EXPECT_TRUE(organ.rod().rest_kappas().array().isFinite().all());
}

TEST(GrowthToolsIntegration, SuperposedStimuliDriveTheRodWithoutBlowingUp)
{
    DifferentialGrowth mechanisms;
    mechanisms.constant_attractor = ConstantAttractor{gravity, 0.2};
    mechanisms.line_attractor = LineAttractor{
        Eigen::Vector3d{2.0, 0.0, 0.0}, Eigen::Vector3d{0.0, 0.0, 1.0}, 0.1, 0.3
    };
    mechanisms.circumnutation = Circumnutation{
        [](double time)
        {
            const double phase = (2.0 * std::numbers::pi) * time / (40.0 * growth_step);
            return std::pair<double, double>{std::cos(phase), std::sin(phase)};
        },
        0.1, 0.0
    };
    mechanisms.proprioception = Proprioception{0.5};
    const BodyVariantPtr body = as_body(make_rod());
    Organ organ = make_organ(body, make_delta_manager(mechanisms));

    for (int step = 0; step < 60; ++step)
    {
        organ.update(step * growth_step, growth_step, youngs_modulus);
        // Stepping the dynamics is the simulation's job, so it goes through the
        // handle rather than through the organ.
        rod_of(body).compute_internal_forces_and_torques(step * growth_step);
    }

    EXPECT_TRUE(organ.rod().rest_kappas().array().isFinite().all());
    EXPECT_TRUE(organ.rod().internal_forces().array().isFinite().all());
    EXPECT_TRUE((organ.rod().rest_lengths().array() > 0.0).all());
}

// ===========================================================================
// Preconditions. Debug builds only, since nice_assert compiles away.
// ===========================================================================

#ifndef NDEBUG
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result"

TEST(GrowthToolsDeathTest, RejectsADegenerateConstantDirection)
{
    EXPECT_DEATH(
        constant_attractor_delta(ConstantAttractor{Eigen::Vector3d::Zero(), 1.0}),
        "direction must not be degenerate"
    );
}

TEST(GrowthToolsDeathTest, RejectsAnOrganSittingOnThePointSource)
{
    const Eigen::Vector3d station{1.0, 2.0, 3.0};
    EXPECT_DEATH(
        point_attractor_delta(PointAttractor{station, 1.0}, station),
        "coincides with the point source"
    );
}

TEST(GrowthToolsDeathTest, RejectsADegenerateLine)
{
    EXPECT_DEATH(
        line_attractor_delta(
            LineAttractor{
                Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), 1.0, 1.0
            },
            Eigen::Vector3d{1.0, 0.0, 0.0}
        ),
        "line direction must not be degenerate"
    );
}

TEST(GrowthToolsDeathTest, RejectsAnOrganSittingOnTheLine)
{
    // On the support itself the radial direction is undefined, which is the
    // twining geometry breaking down rather than a numerical accident.
    EXPECT_DEATH(
        line_attractor_delta(
            LineAttractor{
                Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitZ(), 1.0, 1.0
            },
            Eigen::Vector3d{0.0, 0.0, 4.0}
        ),
        "lies on the line"
    );
}

TEST(GrowthToolsDeathTest, RejectsACircumnutationWithoutAPhaseFunction)
{
    DifferentialGrowth mechanisms;
    mechanisms.circumnutation = Circumnutation{nullptr, 1.0, 0.0};

    // Parenthesised, since EXPECT_DEATH would otherwise parse the expression
    // as a declaration of a variable named "mechanisms".
    EXPECT_DEATH(
        static_cast<void>(DifferentialGrowthManager{mechanisms}),
        "needs a phase function"
    );
}

TEST(GrowthToolsDeathTest, RejectsAnUpdateCountOutsideTheRod)
{
    const DifferentialGrowthManager manager{DifferentialGrowth{}};
    const CosseratRod rod = make_rod();

    EXPECT_DEATH(manager(rod, 0, 0.0), "update count must fit within the rod");
    EXPECT_DEATH(
        manager(rod, rod.num_voronoi() + 1, 0.0), "update count must fit within the rod"
    );
}

TEST(GrowthToolsDeathTest, RejectsInvalidSensitivityArguments)
{
    EXPECT_DEATH(
        static_cast<void>(weber_fechner_sensitivity(0.0, 1.0, 1.0, 1.0)), "intensity must be positive"
    );
    EXPECT_DEATH(
        static_cast<void>(weber_fechner_sensitivity(1.0, 1.0, 1.0, 0.0)), "reference must be positive"
    );
    EXPECT_DEATH(
        static_cast<void>(stevens_sensitivity(-1.0, 1.0, 1.0)), "intensity must not be negative"
    );
}

TEST(GrowthToolsDeathTest, RejectsANonUnitTangent)
{
    EXPECT_DEATH(
        perpendicular_stimulus(
            Eigen::Vector3d::UnitX(), Eigen::Vector3d{0.0, 0.0, 2.0}
        ),
        "tangent must be a unit vector"
    );
}

#pragma GCC diagnostic pop
#endif // NDEBUG

} // End anonymous namespace
