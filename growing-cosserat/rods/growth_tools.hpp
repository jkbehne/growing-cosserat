#pragma once

/**
 * @file growth_tools.hpp
 * @brief Differential growth mechanisms and frame conversions for a growing rod.
 *
 * Implements the growth-driven movements of Porat, Tedone, Palladino, Marcati
 * and Meroz, "A General 3D Model for Growth Dynamics of Sensory-Growth Systems:
 * From Plants to Robotics", Front. Robot. AI 7:89 (2020), as building blocks
 * for the @c DeltaManager consumed by @c GrowingRod. Bare equation numbers
 * refer to that paper; numbers prefixed PNAS refer to Porat et al., PNAS
 * 121(11) e2312761121 (2024), which @c growing_rod.hpp implements.
 *
 * @section growth_tools_split Division of labour
 *
 * The Frontiers paper carries the whole model, growth and shape together,
 * because it neglects elasticity outright. Here the two halves are separated:
 * this header supplies only the differential growth vector
 * @f$ \Delta(s,t) @f$ of its Eq. 12, and @c GrowingRod turns that into rest
 * curvature through Eq. 17 of the PNAS paper before the solver relaxes the rod.
 * So the Frontiers Eqs. 9, 24 and 25 have no counterpart here: their role is
 * played by @c GrowingRod::update, which additionally accounts for the elastic
 * response the Frontiers model sets aside.
 *
 * @section growth_tools_frames Frames
 *
 * The Bishop and Frenet-Serret frames these mechanisms need, along with the
 * material-frame conventions they follow, live in @c frame_tools.hpp.
 */

#include <cstdint>
#include <functional>
#include <optional>
#include <utility>

#include <Eigen/Core>

#include <cosserat/math/types.hpp>
#include <cosserat/physics/rods.hpp>
#include <cosserat/utils/assertions.hpp>

#include <growing-cosserat/rods/frame_tools.hpp>
#include <growing-cosserat/rods/growing_rod.hpp>

namespace growing_cosserat::rods {

using cosserat::Matrix3DStack;
using cosserat::Vector3DStack;
using cosserat::physics::CosseratRod;
using cosserat::utils::nice_assert;

/**
 * @brief Below this length a direction is treated as degenerate.
 *
 * Guards the normalisations in the attractors, where a zero-length direction
 * or a rod point sitting exactly on its own attractor has no defined answer.
 */
inline constexpr double direction_tolerance = 1e-12;

// ===========================================================================
// Sensitivity laws
// ===========================================================================

/**
 * @brief The component of a stimulus perpendicular to the organ, Eq. 10.
 *
 * @f$ \vec{I}_\perp = \hat{T}\times(\vec{I}\times\hat{T}) @f$, whose magnitude
 * is @f$ I\sin\theta @f$ for @f$ \theta @f$ the angle between the organ and the
 * stimulus. This is the effective stimulus the organ senses, and its magnitude
 * is the argument the sensitivity laws below take.
 *
 * @param stimulus The stimulus field at this station, in lab components.
 * @param tangent Unit tangent of the organ at the same station.
 *
 * @return The perpendicular component, in lab components.
 */
[[nodiscard]] Eigen::Vector3d perpendicular_stimulus(
    const Eigen::Vector3d& stimulus, const Eigen::Vector3d& tangent
);

/**
 * @brief The Weber-Fechner law, @f$ \lambda(I) = a + b\log(I/I_0) @f$.
 *
 * One of the two sensory response laws the paper cites in its section 2.3.
 *
 * @param intensity Effective stimulus magnitude. Must be positive.
 * @param offset The constant @f$ a @f$.
 * @param slope The coefficient @f$ b @f$.
 * @param reference The reference intensity @f$ I_0 @f$. Must be positive.
 *
 * @return The sensitivity @f$ \lambda @f$.
 */
[[nodiscard]] double weber_fechner_sensitivity(
    double intensity, double offset, double slope, double reference
);

/**
 * @brief Stevens' law, @f$ \lambda(I) = aI^b @f$.
 *
 * The other law cited in section 2.3; the paper notes phototropism follows it,
 * while gravitropism senses inclination alone and has constant sensitivity.
 *
 * @param intensity Effective stimulus magnitude. Must not be negative.
 * @param scale The coefficient @f$ a @f$.
 * @param exponent The exponent @f$ b @f$.
 *
 * @return The sensitivity @f$ \lambda @f$.
 */
[[nodiscard]] double stevens_sensitivity(
    double intensity, double scale, double exponent
);

// ===========================================================================
// Growth mechanisms
// ===========================================================================

/**
 * @brief An infinitely distant stimulus such as gravity or sunlight, Eq. 41.
 *
 * A parallel vector field, so every station sees the same direction. The
 * Python reference normalises the supplied vector and scales by the gain, so
 * only the direction of @ref direction carries meaning.
 */
struct ConstantAttractor
{
    /**
     * @brief Direction the organ grows toward, in lab components. Need not be
     *        normalised, but must be longer than @ref direction_tolerance.
     */
    Eigen::Vector3d direction;

    /**
     * @brief Tropic gain @f$ \lambda_0 @f$. Negative grows away from
     *        @ref direction, which is how a shoot and a root differ.
     */
    double gain;
};

/**
 * @brief A localised source such as a nearby lamp or water source, Eq. 42.
 *
 * Produces a radial field centred on the source, so unlike
 * @ref ConstantAttractor the direction varies along the organ, and an organ
 * that has grown past the source will curl back toward it.
 */
struct PointAttractor
{
    /** @brief Position of the source, in lab coordinates. */
    Eigen::Vector3d location;

    /** @brief Tropic gain @f$ \lambda_0 @f$. Negative grows away. */
    double gain;
};

/**
 * @brief An attracting straight line, the twining support of Eq. 44.
 *
 * Two effects at once: a pull toward the line and a push along it. The paper
 * fixes the axial term to @f$ \lambda_0\hat{z} @f$, a separate gravitropic or
 * phototropic stimulus that happens to be parallel to the support and is there
 * to stop the organ intersecting itself. The Python reference generalises it to
 * the line's own direction, which is what is implemented here: it reduces to
 * the paper when the support is vertical, and stays sensible when it is not.
 */
struct LineAttractor
{
    /** @brief Any point on the line, in lab coordinates. */
    Eigen::Vector3d location;

    /**
     * @brief Direction of the line, in lab components. Need not be normalised,
     *        but must be longer than @ref direction_tolerance.
     */
    Eigen::Vector3d direction;

    /**
     * @brief Gain @f$ \lambda_0 @f$ of the axial term along @ref direction,
     *        which drives the organ up the support.
     */
    double axial_gain;

    /**
     * @brief Gain @f$ \lambda_1 @f$ of the radial term toward the line, which
     *        wraps the organ around the support.
     */
    double radial_gain;
};

/**
 * @brief Phase of the circumnutation oscillator at a growth time.
 *
 * Called once per growth step, not once per station, since the paper's
 * @f$ \psi(t) @f$ depends on time alone. The pair is
 * @f$ (\cos\psi, \sin\psi) @f$ for the circular oscillator of Eq. 45, but any
 * pair is allowed: this is the generalisation the Python reference makes, and
 * it covers the "more elaborate forms" the paper alludes to, such as elliptical
 * or intermittent nutation.
 *
 * The Python reference keys the oscillator on the growth step index rather than
 * on time. With a fixed growth timestep the two differ only by that constant
 * factor, and taking time keeps the manager a pure function of its arguments
 * rather than a stateful one carrying a counter.
 */
using CircumnutationPhase = std::function<std::pair<double, double>(double)>;

/**
 * @brief An internal oscillator turning the growth direction, Eq. 45.
 *
 * Nastic rather than tropic: it responds to no external field, and drives the
 * search movements of a climbing shoot or a probing root.
 */
struct Circumnutation
{
    /**
     * @brief The oscillator phase, evaluated once per growth step against the
     *        growth time.
     */
    CircumnutationPhase phase;

    /** @brief Bending intensity @f$ \lambda_0 @f$. */
    double gain;

    /**
     * @brief Register angle at the base-most vertex, fixing @f$ \hat{m}_1 @f$.
     *
     * The oscillator turns against the Bishop frame, which is only pinned down
     * up to this constant. Changing it rotates the whole nutation pattern about
     * the organ; it does not change its shape.
     */
    double base_register_angle;
};

/**
 * @brief The counter-curving response that stabilises posture.
 *
 * Not a mechanical restoring force but an active tendency to resist being bent,
 * @f$ -\gamma\kappa\hat{N} @f$. The paper shows it is what gives the dynamics a
 * steady state, setting the convergence length @f$ L_c = \gamma/\lambda @f$ and
 * hence the balance number @f$ B = \lambda L_{gz}/\gamma @f$ of its Eq. 17.
 */
struct Proprioception
{
    /**
     * @brief Proprioceptive gain @f$ \gamma @f$, with units of length.
     *
     * Follows the Frontiers convention, where @f$ \gamma\kappa @f$ is
     * dimensionless. The PNAS paper writes the same term as
     * @f$ \gamma_{PNAS} R\kappa @f$ with a dimensionless gain, so
     * @f$ \gamma = \gamma_{PNAS} R @f$.
     */
    double gain;
};

/**
 * @brief Contribution of a distant stimulus at any station, Eq. 41.
 *
 * @param attractor The stimulus.
 * @return The contribution to @f$ \Delta @f$, in lab components.
 */
[[nodiscard]] Eigen::Vector3d constant_attractor_delta(
    const ConstantAttractor& attractor
);

/**
 * @brief Contribution of a point source at one station, Eq. 42.
 *
 * @param attractor The source.
 * @param position Position of the station, in lab coordinates. Must not
 *        coincide with the source.
 * @return The contribution to @f$ \Delta @f$, in lab components.
 */
[[nodiscard]] Eigen::Vector3d point_attractor_delta(
    const PointAttractor& attractor, const Eigen::Vector3d& position
);

/**
 * @brief Contribution of a line stimulus at one station, Eq. 44.
 *
 * @param attractor The support.
 * @param position Position of the station, in lab coordinates. Must not lie on
 *        the line, where the radial direction is undefined.
 * @return The contribution to @f$ \Delta @f$, in lab components.
 */
[[nodiscard]] Eigen::Vector3d line_attractor_delta(
    const LineAttractor& attractor, const Eigen::Vector3d& position
);

/**
 * @brief Contribution of the internal oscillator at one station, Eq. 45.
 *
 * Takes the already-evaluated phase rather than the oscillator, since the phase
 * is common to every station within a step.
 *
 * @param gain Bending intensity @f$ \lambda_0 @f$.
 * @param phase The pair returned by the oscillator at this growth time.
 * @param bishop The Bishop frame at this station, from @ref growing_cosserat::rods::bishop_frame.
 * @return The contribution to @f$ \Delta @f$, in lab components. Always lies in
 *         the cross-section plane.
 */
[[nodiscard]] Eigen::Vector3d circumnutation_delta(
    double gain, const std::pair<double, double>& phase,
    const Eigen::Matrix3d& bishop
);

/**
 * @brief Contribution of proprioception at one station.
 *
 * @param proprioception The gain.
 * @param material_frame The rod's frame at this station.
 * @param kappa Curvature in material components at the same station.
 * @return The contribution to @f$ \Delta @f$, in lab components. Vanishes on a
 *         straight rod without a singularity, see @ref growing_cosserat::rods::curvature_normal.
 */
[[nodiscard]] Eigen::Vector3d proprioception_delta(
    const Proprioception& proprioception,
    const Eigen::Matrix3d& material_frame,
    const Eigen::Vector3d& kappa
);

// ===========================================================================
// Superposition
// ===========================================================================

/**
 * @brief A set of growth mechanisms acting at once, Eq. 12.
 *
 * The paper assumes the mechanisms are additive, so any subset may be enabled
 * and the contributions simply sum. Every field is optional; an empty set is
 * legal and yields no differential growth, which is a rod that grows straight.
 */
struct DifferentialGrowth
{
    /** @brief A distant stimulus, such as gravity. */
    std::optional<ConstantAttractor> constant_attractor;

    /** @brief A localised source. */
    std::optional<PointAttractor> point_attractor;

    /** @brief An attracting support to twine around. */
    std::optional<LineAttractor> line_attractor;

    /** @brief An internal oscillator. */
    std::optional<Circumnutation> circumnutation;

    /**
     * @brief Posture control. The Python reference always applies this;
     *        leaving it empty here is equivalent to a zero gain.
     */
    std::optional<Proprioception> proprioception;
};

/**
 * @brief Evaluates a set of growth mechanisms as a @c DeltaManager.
 *
 * Assembles @f$ \Delta @f$ over the voronoi regions @c GrowingRod is about to
 * update, in the base-first order and the lab components that @c DeltaManager
 * requires.
 *
 * Stateless: everything time-dependent arrives through the @c DeltaManager
 * time argument, so a manager may be copied, shared or called out of order
 * without any of the copies drifting apart.
 */
class DifferentialGrowthManager
{
private: // Members
    /** @brief The enabled mechanisms. */
    DifferentialGrowth m_mechanisms;

public: // Methods
    /**
     * @brief Builds a manager over a set of mechanisms.
     *
     * @param mechanisms The mechanisms to superpose. A circumnutation, if
     *        present, must carry a non-null phase function.
     */
    explicit DifferentialGrowthManager(DifferentialGrowth mechanisms);

    /**
     * @brief Evaluates @f$ \Delta @f$ over the regions about to be updated.
     *
     * @param rod The relaxed rod, as handed over by @c GrowingRod.
     * @param num_updates Number of tip-most voronoi regions being updated.
     * @param time Current growth time, used by any nastic movement.
     *
     * @return One row per updated region, base first, in lab components.
     */
    [[nodiscard]] Vector3DStack operator()(
        const CosseratRod& rod, Eigen::Index num_updates, double time
    ) const;

    /** @brief The mechanisms this manager evaluates. */
    [[nodiscard]] const DifferentialGrowth& mechanisms() const;
};

/**
 * @brief Convenience wrapper building a @c DeltaManager directly.
 *
 * @param mechanisms The mechanisms to superpose.
 * @return A manager ready to hand to @c GrowingRod's constructor.
 */
[[nodiscard]] DeltaManager make_delta_manager(DifferentialGrowth mechanisms);

} // End namespace growing_cosserat::rods
