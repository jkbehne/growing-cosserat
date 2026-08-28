#include <growing-cosserat/rods/frame_tools.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numbers>

#include <Eigen/Core>

#include <cosserat/math/types.hpp>
#include <cosserat/physics/rods.hpp>

namespace
{

using cosserat::Matrix3DStack;
using cosserat::Vector3DStack;
using cosserat::physics::CosseratRod;
using cosserat::physics::straight_cosserat_rod;
using growing_cosserat::rods::bishop_frame;
using growing_cosserat::rods::curvature_normal;
using growing_cosserat::rods::frenet_serret_frame;
using growing_cosserat::rods::interior_vertex_frames;
using growing_cosserat::rods::propagated_frame;
using growing_cosserat::rods::register_angles;

// ---------------------------------------------------------------------------
// Fixtures. Millimetre-gram-second, as elsewhere in this project.
// ---------------------------------------------------------------------------

constexpr Eigen::Index num_elements = 40;
constexpr double initial_length = 1.1;
constexpr double radius = 0.1;
constexpr double youngs_modulus = 50.0e6;
constexpr double density = 1.0e-3;
constexpr double element_length = initial_length / static_cast<double>(num_elements);

/** @brief Builds a rod from a centre-line and a frame field. */
CosseratRod make_rod_from(Vector3DStack positions, Matrix3DStack frames)
{
    return CosseratRod(
        std::move(positions), std::move(frames), Vector3DStack{},
        Eigen::VectorXd::Constant(num_elements, density),
        Eigen::VectorXd::Constant(num_elements, radius),
        Eigen::VectorXd::Constant(num_elements, element_length),
        Vector3DStack{}, true, youngs_modulus
    );
}

/** @brief Straight along +x with d1 = +z, so the frame is constant. */
CosseratRod make_straight_rod()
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
    return make_rod_from(std::move(positions), std::move(frames));
}

/** @brief Straight along +x, with a material frame twisting at @p rate. */
CosseratRod make_twisted_rod(const double rate)
{
    Vector3DStack positions(num_elements + 1, 3);
    for (Eigen::Index idx = 0; idx <= num_elements; ++idx)
    {
        positions.row(idx) =
            Eigen::RowVector3d{static_cast<double>(idx) * element_length, 0.0, 0.0};
    }

    Matrix3DStack frames;
    frames.reserve(static_cast<std::size_t>(num_elements));
    for (Eigen::Index idx = 0; idx < num_elements; ++idx)
    {
        const double angle = rate * (static_cast<double>(idx) + 0.5) * element_length;
        const Eigen::Vector3d d3{1.0, 0.0, 0.0};
        const Eigen::Vector3d d1{0.0, std::cos(angle), std::sin(angle)};
        Eigen::Matrix3d frame;
        frame.row(0) = d1.transpose();
        frame.row(1) = d3.cross(d1).transpose();
        frame.row(2) = d3.transpose();
        frames.push_back(frame);
    }
    return make_rod_from(std::move(positions), std::move(frames));
}

/** @brief A helix, so that bending and twist are both non-zero. */
CosseratRod make_helical_rod(const double helix_radius, const double pitch)
{
    const double scale = std::hypot(helix_radius, pitch);
    const auto point = [&](const double arc)
    {
        const double angle = arc / scale;
        return Eigen::Vector3d{
            helix_radius * std::cos(angle),
            helix_radius * std::sin(angle),
            pitch * angle
        };
    };

    Vector3DStack positions(num_elements + 1, 3);
    for (Eigen::Index idx = 0; idx <= num_elements; ++idx)
    {
        positions.row(idx) =
            point(static_cast<double>(idx) * element_length).transpose();
    }

    Matrix3DStack frames;
    frames.reserve(static_cast<std::size_t>(num_elements));
    for (Eigen::Index idx = 0; idx < num_elements; ++idx)
    {
        const double arc = (static_cast<double>(idx) + 0.5) * element_length;
        const double step = 1e-7;
        const Eigen::Vector3d d3 = (point(arc + step) - point(arc - step)).normalized();
        const Eigen::Vector3d reference{0.0, 0.0, 1.0};
        const Eigen::Vector3d d1 =
            (reference - (reference.dot(d3) * d3)).normalized();
        Eigen::Matrix3d frame;
        frame.row(0) = d1.transpose();
        frame.row(1) = d3.cross(d1).transpose();
        frame.row(2) = d3.transpose();
        frames.push_back(frame);
    }
    return make_rod_from(std::move(positions), std::move(frames));
}

/** @brief True when the matrix is a proper rotation. */
bool is_rotation(const Eigen::Matrix3d& matrix)
{
    const bool orthonormal =
        (matrix * matrix.transpose()).isApprox(Eigen::Matrix3d::Identity(), 1e-12);
    return orthonormal and std::abs(matrix.determinant() - 1.0) < 1e-12;
}

// ===========================================================================
// Frame propagation
// ===========================================================================

TEST(FrameToolsPropagation, IsTheIdentityWithoutCurvature)
{
    const Eigen::Matrix3d frame = make_straight_rod().frames()[0];
    EXPECT_TRUE(propagated_frame(frame, Eigen::Vector3d::Zero(), 0.5).isApprox(frame));
}

TEST(FrameToolsPropagation, IsTheIdentityOverZeroArcLength)
{
    const CosseratRod rod = make_arc_rod(0.2);
    const Eigen::Matrix3d frame = rod.frames()[10];
    EXPECT_TRUE(
        propagated_frame(frame, rod.kappas().row(10).transpose(), 0.0)
            .isApprox(frame, 1e-14)
    );
}

TEST(FrameToolsPropagation, ReproducesTheNeighbouringFrame)
{
    const CosseratRod rod = make_arc_rod(0.2);
    const Eigen::Index voronoi = 10;

    // A full voronoi rest length of travel must land exactly on the next
    // frame, which fixes both the multiplication side and the sign.
    const Eigen::Matrix3d propagated = propagated_frame(
        rod.frames()[voronoi],
        rod.kappas().row(voronoi).transpose(),
        rod.voronoi_rest_lengths()(voronoi)
    );
    EXPECT_TRUE(propagated.isApprox(rod.frames()[voronoi + 1], 1e-12));
}

TEST(FrameToolsPropagation, ReproducesTheNeighbouringFrameOnAHelix)
{
    // Bending and twist together, so a sign error in either would show.
    const CosseratRod rod = make_helical_rod(0.3, 0.25);
    for (Eigen::Index idx = 0; idx < rod.num_voronoi(); ++idx)
    {
        const Eigen::Matrix3d propagated = propagated_frame(
            rod.frames()[idx],
            rod.kappas().row(idx).transpose(),
            rod.voronoi_rest_lengths()(idx)
        );
        EXPECT_TRUE(propagated.isApprox(rod.frames()[idx + 1], 1e-12))
            << "propagation missed at voronoi " << idx;
    }
}

TEST(FrameToolsPropagation, ComposesAndInvertsOverArcLength)
{
    const CosseratRod rod = make_arc_rod(0.2);
    const Eigen::Matrix3d frame = rod.frames()[10];
    const Eigen::Vector3d kappa = rod.kappas().row(10);
    const double arc = 0.3;

    // Two half steps equal one whole step, and a negative arc undoes it.
    const Eigen::Matrix3d halves =
        propagated_frame(propagated_frame(frame, kappa, 0.5 * arc), kappa, 0.5 * arc);
    EXPECT_TRUE(halves.isApprox(propagated_frame(frame, kappa, arc), 1e-12));
    EXPECT_TRUE(
        propagated_frame(propagated_frame(frame, kappa, arc), kappa, -arc)
            .isApprox(frame, 1e-12)
    );
}

TEST(FrameToolsPropagation, PreservesRotationStructure)
{
    const CosseratRod rod = make_helical_rod(0.3, 0.25);
    EXPECT_TRUE(is_rotation(
        propagated_frame(rod.frames()[5], rod.kappas().row(5).transpose(), 0.4)
    ));
}

// ===========================================================================
// Interior vertex frames
// ===========================================================================

TEST(FrameToolsInteriorVertex, ProducesOneRotationPerVoronoiRegion)
{
    const CosseratRod rod = make_helical_rod(0.3, 0.25);
    const Matrix3DStack frames = interior_vertex_frames(rod);

    ASSERT_EQ(static_cast<Eigen::Index>(frames.size()), rod.num_voronoi());
    for (const Eigen::Matrix3d& frame : frames) EXPECT_TRUE(is_rotation(frame));
}

TEST(FrameToolsInteriorVertex, FallsBackToElementFramesWithoutRestCurvature)
{
    // The half-step is driven by the intrinsic curvature, which a freshly built
    // rod has none of, so it degenerates to the identity.
    const CosseratRod rod = make_arc_rod(0.2);
    ASSERT_TRUE(rod.rest_kappas().isZero(0.0));

    const Matrix3DStack frames = interior_vertex_frames(rod);
    for (std::size_t idx = 0; idx < frames.size(); ++idx)
    {
        EXPECT_TRUE(frames[idx].isApprox(rod.frames()[idx]));
    }
}

TEST(FrameToolsInteriorVertex, CarriesTheFrameHalfAnElementForward)
{
    CosseratRod rod = make_arc_rod(0.2);
    // Give the rod an intrinsic curvature so the half-step actually turns.
    rod.mutable_rest_kappas() = rod.kappas();

    const Matrix3DStack frames = interior_vertex_frames(rod);
    const Eigen::Index voronoi = 10;
    const Eigen::Matrix3d expected = propagated_frame(
        rod.frames()[voronoi],
        rod.rest_kappas().row(voronoi).transpose(),
        0.5 * rod.rest_lengths()(voronoi)
    );

    EXPECT_TRUE(frames[voronoi].isApprox(expected, 1e-14));

    // Half a step lands between the two element frames rather than on either.
    EXPECT_FALSE(frames[voronoi].isApprox(rod.frames()[voronoi], 1e-6));
    EXPECT_FALSE(frames[voronoi].isApprox(rod.frames()[voronoi + 1], 1e-6));
}

// ===========================================================================
// Register angles
// ===========================================================================

TEST(FrameToolsRegisterAngles, AreConstantWithoutTwist)
{
    const CosseratRod rod = make_arc_rod(0.2);
    ASSERT_TRUE(rod.kappas().col(2).isZero(1e-12));

    const Eigen::VectorXd angles = register_angles(rod, 0.25);

    ASSERT_EQ(angles.size(), rod.num_voronoi());
    EXPECT_TRUE(angles.isApproxToConstant(0.25, 1e-12));
}

TEST(FrameToolsRegisterAngles, IntegrateTheTwist)
{
    const double rate = 2.0;
    const CosseratRod rod = make_twisted_rod(rate);
    ASSERT_NEAR(rod.kappas()(10, 2), rate, 1e-9);

    const Eigen::VectorXd angles = register_angles(rod, 0.0);

    for (Eigen::Index idx = 1; idx < angles.size(); ++idx)
    {
        EXPECT_NEAR(angles(idx) - angles(idx - 1), rate * element_length, 1e-9)
            << "twist did not integrate evenly at vertex " << idx;
    }
    EXPECT_NEAR(
        angles(angles.size() - 1),
        rate * element_length * static_cast<double>(angles.size() - 1), 1e-9
    );
}

TEST(FrameToolsRegisterAngles, ReverseWithTheSignOfTheTwist)
{
    const Eigen::VectorXd right = register_angles(make_twisted_rod(2.0), 0.0);
    const Eigen::VectorXd left = register_angles(make_twisted_rod(-2.0), 0.0);

    EXPECT_TRUE(left.isApprox(-right, 1e-9));
}

TEST(FrameToolsRegisterAngles, BaseAngleOffsetsTheWholeProfile)
{
    const CosseratRod rod = make_twisted_rod(2.0);
    const Eigen::VectorXd zeroed = register_angles(rod, 0.0);
    const Eigen::VectorXd offset = register_angles(rod, 1.5);

    EXPECT_TRUE((offset - zeroed).isApproxToConstant(1.5, 1e-12));
}

// ===========================================================================
// Bishop frame
// ===========================================================================

TEST(FrameToolsBishop, ZeroRegisterAngleLeavesTheMaterialFrameAlone)
{
    const Eigen::Matrix3d material = make_arc_rod(0.2).frames()[10];
    EXPECT_TRUE(bishop_frame(material, 0.0).isApprox(material));
}

TEST(FrameToolsBishop, IsARotationSharingTheTangent)
{
    const Eigen::Matrix3d material = make_helical_rod(0.3, 0.25).frames()[10];
    const Eigen::Matrix3d bishop = bishop_frame(material, 0.7);

    EXPECT_TRUE(is_rotation(bishop));
    EXPECT_TRUE(bishop.row(2).isApprox(material.row(2)))
        << "the Bishop frame must share the tangent";
}

TEST(FrameToolsBishop, MaterialDirectorsAreRecovered)
{
    const Eigen::Matrix3d material = make_arc_rod(0.2).frames()[10];
    const double angle = 0.7;
    const Eigen::Matrix3d bishop = bishop_frame(material, angle);

    // d1 = cos(xi) m1 + sin(xi) m2 and d2 = -sin(xi) m1 + cos(xi) m2.
    EXPECT_TRUE(
        ((std::cos(angle) * bishop.row(0)) + (std::sin(angle) * bishop.row(1)))
            .isApprox(material.row(0), 1e-12)
    );
    EXPECT_TRUE(
        ((-std::sin(angle) * bishop.row(0)) + (std::cos(angle) * bishop.row(1)))
            .isApprox(material.row(1), 1e-12)
    );
}

TEST(FrameToolsBishop, IsPeriodicAndAdditiveInTheRegisterAngle)
{
    const Eigen::Matrix3d material = make_arc_rod(0.2).frames()[10];

    EXPECT_TRUE(
        bishop_frame(material, 2.0 * std::numbers::pi).isApprox(material, 1e-12)
    );
    EXPECT_TRUE(
        bishop_frame(bishop_frame(material, 0.3), 0.4)
            .isApprox(bishop_frame(material, 0.7), 1e-12)
    );
}

TEST(FrameToolsBishop, CarriesNoTwistAlongAPurelyTwistedRod)
{
    // The defining property: the material frame spins about the tangent while
    // the Bishop frame, being parallel transported, does not move at all.
    const CosseratRod rod = make_twisted_rod(2.0);
    const Eigen::VectorXd angles = register_angles(rod, 0.0);
    const Matrix3DStack frames = interior_vertex_frames(rod);

    const Eigen::Matrix3d reference = bishop_frame(frames[0], angles(0));
    for (Eigen::Index idx = 1; idx < rod.num_voronoi(); ++idx)
    {
        EXPECT_TRUE(
            bishop_frame(frames[static_cast<std::size_t>(idx)], angles(idx))
                .isApprox(reference, 1e-9)
        ) << "the Bishop frame rotated at vertex " << idx;
    }

    // The material frame really is turning, so the check above has teeth.
    EXPECT_FALSE(rod.frames()[20].isApprox(rod.frames()[0], 1e-3));
}

TEST(FrameToolsBishop, IsDefinedOnAStraightRodWhereFrenetIsNot)
{
    const CosseratRod rod = make_straight_rod();
    const Eigen::VectorXd angles = register_angles(rod, 0.0);
    const Matrix3DStack frames = interior_vertex_frames(rod);

    for (Eigen::Index idx = 0; idx < rod.num_voronoi(); ++idx)
    {
        EXPECT_TRUE(is_rotation(
            bishop_frame(frames[static_cast<std::size_t>(idx)], angles(idx))
        ));
        EXPECT_FALSE(frenet_serret_frame(
            frames[static_cast<std::size_t>(idx)], rod.kappas().row(idx).transpose()
        ).has_value());
    }
}

// ===========================================================================
// Frenet-Serret frame
// ===========================================================================

TEST(FrameToolsFrenet, IsUndefinedOnAStraightRod)
{
    const CosseratRod rod = make_straight_rod();
    EXPECT_FALSE(
        frenet_serret_frame(rod.frames()[10], rod.kappas().row(10).transpose())
            .has_value()
    );
}

TEST(FrameToolsFrenet, IsUndefinedForPureTwist)
{
    // Twist alone leaves the centre-line straight, so there is still no normal.
    const CosseratRod rod = make_twisted_rod(2.0);
    ASSERT_GT(std::abs(rod.kappas()(10, 2)), 1.0);
    EXPECT_FALSE(
        frenet_serret_frame(rod.frames()[10], rod.kappas().row(10).transpose())
            .has_value()
    );
}

TEST(FrameToolsFrenet, IsARotationSharingTheTangent)
{
    const CosseratRod rod = make_helical_rod(0.3, 0.25);
    const auto frame =
        frenet_serret_frame(rod.frames()[10], rod.kappas().row(10).transpose());

    ASSERT_TRUE(frame.has_value());
    EXPECT_TRUE(is_rotation(*frame));
    EXPECT_TRUE(frame->row(2).isApprox(rod.frames()[10].row(2)));
}

TEST(FrameToolsFrenet, NormalPointsToTheCentreOfCurvature)
{
    const double curvature = 0.2;
    const CosseratRod rod = make_arc_rod(curvature);
    const Eigen::Index element = 10;

    const auto frame = frenet_serret_frame(
        rod.frames()[element], rod.kappas().row(element).transpose()
    );
    ASSERT_TRUE(frame.has_value());

    // The arc is built about (0, 1/c, 0), so the normal points from the
    // centre-line to that centre.
    const Eigen::Vector3d centre{0.0, 1.0 / curvature, 0.0};
    const Eigen::Vector3d station =
        0.5 * (rod.positions().row(element) + rod.positions().row(element + 1));

    EXPECT_TRUE(frame->row(0).transpose().isApprox((centre - station).normalized(), 1e-3));
}

TEST(FrameToolsFrenet, BinormalCompletesARightHandedSet)
{
    const CosseratRod rod = make_helical_rod(0.3, 0.25);
    const auto frame =
        frenet_serret_frame(rod.frames()[10], rod.kappas().row(10).transpose());
    ASSERT_TRUE(frame.has_value());

    // Rows are (N, B, T) here rather than the textbook (T, N, B), so the
    // right-handed relation to check is B = T x N.
    const Eigen::Vector3d normal = frame->row(0);
    const Eigen::Vector3d binormal = frame->row(1);
    const Eigen::Vector3d tangent = frame->row(2);

    EXPECT_TRUE(binormal.isApprox(tangent.cross(normal), 1e-12));
    EXPECT_NEAR(normal.dot(tangent), 0.0, 1e-14);
    EXPECT_NEAR(normal.dot(binormal), 0.0, 1e-14);
}

TEST(FrameToolsFrenet, IsUnaffectedByTwistAboutTheTangent)
{
    // The Frenet frame follows the centre-line alone, so rotating the material
    // frame about its own tangent must leave it where it was.
    const CosseratRod rod = make_arc_rod(0.2);
    const Eigen::Index element = 10;
    const Eigen::Matrix3d material = rod.frames()[element];
    const Eigen::Vector3d kappa = rod.kappas().row(element);

    const auto original = frenet_serret_frame(material, kappa);
    ASSERT_TRUE(original.has_value());

    // Turn the material frame about its own tangent and re-express the same
    // physical curvature in that turned frame. bishop_frame applies exactly
    // this rotation, so the curvature components follow the same law, and the
    // twist is untouched because a constant turn adds none.
    const double angle = 0.9;
    const Eigen::Matrix3d turned = bishop_frame(material, angle);
    const Eigen::Vector3d turned_kappa{
        (std::cos(angle) * kappa(0)) - (std::sin(angle) * kappa(1)),
        (std::sin(angle) * kappa(0)) + (std::cos(angle) * kappa(1)),
        kappa(2)
    };

    const auto rotated = frenet_serret_frame(turned, turned_kappa);
    ASSERT_TRUE(rotated.has_value());
    EXPECT_TRUE(rotated->isApprox(*original, 1e-12));
}

// ===========================================================================
// Curvature normal
// ===========================================================================

TEST(FrameToolsCurvatureNormal, AgreesWithTheFrenetNormalScaledByCurvature)
{
    const CosseratRod rod = make_helical_rod(0.3, 0.25);
    const Eigen::Index element = 10;
    const Eigen::Vector3d kappa = rod.kappas().row(element);

    const Eigen::Vector3d product = curvature_normal(rod.frames()[element], kappa);
    const auto frame = frenet_serret_frame(rod.frames()[element], kappa);
    ASSERT_TRUE(frame.has_value());

    const double bending = std::hypot(kappa(0), kappa(1));
    EXPECT_NEAR(product.norm(), bending, 1e-12);
    EXPECT_TRUE(product.isApprox(bending * frame->row(0).transpose(), 1e-12));
}

TEST(FrameToolsCurvatureNormal, VanishesWithoutASingularity)
{
    // The product is what a counter-curving response needs, and unlike the
    // normal alone it is perfectly well behaved on a straight rod.
    const CosseratRod rod = make_straight_rod();
    EXPECT_TRUE(
        curvature_normal(rod.frames()[10], rod.kappas().row(10).transpose())
            .isZero(1e-15)
    );
}

TEST(FrameToolsCurvatureNormal, IsPerpendicularToTheTangentAndIgnoresTwist)
{
    const CosseratRod rod = make_helical_rod(0.3, 0.25);
    const Eigen::Index element = 10;
    Eigen::Vector3d kappa = rod.kappas().row(element);

    const Eigen::Vector3d tangent = rod.frames()[element].row(2);
    EXPECT_NEAR(
        curvature_normal(rod.frames()[element], kappa).dot(tangent), 0.0, 1e-14
    );

    // Only the bending components enter, so changing the twist changes nothing.
    const Eigen::Vector3d before = curvature_normal(rod.frames()[element], kappa);
    kappa(2) += 5.0;
    EXPECT_TRUE(curvature_normal(rod.frames()[element], kappa).isApprox(before, 0.0));
}

TEST(FrameToolsCurvatureNormal, IsLinearInTheBendingCurvature)
{
    const Eigen::Matrix3d material = make_arc_rod(0.2).frames()[10];
    const Eigen::Vector3d kappa{0.3, -0.4, 0.1};

    EXPECT_TRUE(
        curvature_normal(material, 2.5 * kappa)
            .isApprox(2.5 * curvature_normal(material, kappa), 1e-12)
    );
}

// ===========================================================================
// Preconditions. Debug builds only, since nice_assert compiles away.
// ===========================================================================

#ifndef NDEBUG
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result"

TEST(FrameToolsDeathTest, RejectsANonFiniteBaseRegisterAngle)
{
    EXPECT_DEATH(
        register_angles(make_straight_rod(), std::numeric_limits<double>::quiet_NaN()),
        "base register angle must be finite"
    );
    EXPECT_DEATH(
        register_angles(
            make_straight_rod(), std::numeric_limits<double>::infinity()
        ),
        "base register angle must be finite"
    );
}

#pragma GCC diagnostic pop
#endif // NDEBUG

} // End anonymous namespace
