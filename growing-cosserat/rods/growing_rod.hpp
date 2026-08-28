#pragma once

/**
 * @file growing_rod.hpp
 * @brief Growth-driven evolution of the rest configuration of a Cosserat rod.
 *
 * Implements the growth half of the model in Porat, Tekinalp, Bhosale, Gazzola
 * and Meroz, "On the mechanical origins of waving, coiling and skewing in
 * Arabidopsis thaliana roots", PNAS 121(11) e2312761121 (2024). Equation
 * numbers refer to that paper's Materials and Methods, and equations numbered
 * with an S prefix to its SI Appendix.
 *
 * @section growing_rod_scheme The two-step scheme
 *
 * The model assumes a separation of timescales between slow growth and fast
 * elastic relaxation, so one outer iteration is:
 *
 * @verbatim
 *   organ.update(time, dt, youngs_modulus);   rest state advances
 *   solver.full_solve(...)                    rod relaxes to equilibrium
 *   organ.remesh(max_rest_length, ...);       restore resolution
 *
 * where the solver and the organ refer to the same body; see the note on
 * ownership below.
 * @endverbatim
 *
 * @c GrowingRod::update writes only the rest configuration: rest lengths,
 * intrinsic curvatures, radii and the stiffnesses derived from them. Positions,
 * frames and both velocity fields carry across untouched, so the relaxation
 * step sees the shape it left behind, now out of equilibrium against a longer,
 * differently curved rest state. Relaxation itself is the caller's job.
 *
 * @section growing_rod_ownership Sharing the body with the simulation
 *
 * The rod is held as a @c cosserat::physics::BodyVariantPtr, which is how the
 * simulation takes ownership of its bodies. The caller creates that handle and
 * gives it to both:
 *
 * @verbatim
 *   auto body = std::make_shared<BodyVariant>(straight_cosserat_rod(...));
 *   simulation.add_body(body);
 *   GrowingRod organ(body, ...);
 * @endverbatim
 *
 * The two then stay in step with no further plumbing, because growth rebuilds
 * the rod inside the variant rather than swapping the handle, so the simulation
 * always relaxes the current rest state.
 *
 * Because the caller already holds the handle, @c GrowingRod hands nothing
 * mutable back: it exposes the rod for reading through
 * @c GrowingRod::rod and keeps the handle to itself. Anything that needs to
 * write to the rod, add force rules, apply constraints or step the dynamics,
 * goes through the caller's own copy of the pointer. Growth and relaxation are
 * then the only two things that write to the rod, and each has one way in.
 *
 * Only the @c CosseratRod alternative is ever engaged, established once in the
 * constructor, so the variant is unwrapped with a plain @c std::get and no
 * visitation appears anywhere in this header.
 *
 * Feedback runs the other way through the differential growth vector: the
 * @c DeltaManager is handed the relaxed rod, so gravity is sensed in the
 * orientation the organ actually ended up in and proprioception senses the
 * shape it actually has. Nothing from the relaxed state is ever copied into
 * the rest state, which would make the rod perfectly plastic.
 *
 * @section growing_rod_frames Domains and frames
 *
 * Growth rates are per element; intrinsic curvature and the differential
 * growth vector are per voronoi region, so they line up with the rest
 * curvatures they drive. A voronoi region has no frame of its own, so the
 * frame of the element on its base side is propagated half a rest element
 * forward, per Eq. S26.
 *
 * The rod stores curvature in material components while the differential
 * growth vector arrives in lab components, so Eq. 17 is evaluated in the lab
 * frame and rotated into material components afterwards.
 *
 * @section growing_rod_tip Which end is the tip
 *
 * The last node is the growing apex and node zero is the base, matching a rod
 * built by @c straight_cosserat_rod. Distances are measured backwards from the
 * last node along the rest arc-length.
 */

#include <algorithm>
#include <cmath>
#include <concepts>
#include <functional>
#include <optional>
#include <utility>
#include <variant>

#include <Eigen/Core>

#include <cosserat/math/linalg.hpp>
#include <cosserat/math/types.hpp>
#include <cosserat/physics/bodies.hpp>
#include <cosserat/physics/rods.hpp>
#include <cosserat/utils/assertions.hpp>

#include <growing-cosserat/math/integration.hpp>
#include <growing-cosserat/rods/frame_tools.hpp>

namespace growing_cosserat::testing {
/**
 * @brief Grants the unit tests access to @c GrowingRod's internals.
 *
 * Declared here and defined only in the test translation unit, so the private
 * helpers can be exercised directly without widening the public interface.
 */
struct GrowingRodAccess;
} // End namespace growing_cosserat::testing

namespace growing_cosserat::rods {

using cosserat::Vector3DStack;
using cosserat::Matrix3DStack;
using cosserat::physics::BodyVariant;
using cosserat::physics::BodyVariantPtr;
using cosserat::physics::CosseratRod;
using cosserat::utils::nice_assert;

/**
 * @brief Locates the sub-apical growth zone within a rod's rest lengths.
 *
 * Growth is confined to a fixed length of material behind the tip (Fig. 1E of
 * the paper), so at every step the elements lying inside it have to be
 * identified afresh: as the organ extends, material flows out of the zone and
 * the boundary recedes toward the tip in element index.
 */
struct GrowthZoneManager
{
public: // Members
    /**
     * @brief Length of the growth zone [@f$ L_{gz} @f$], in the rod's length
     *        units. The paper uses 1 mm for Arabidopsis.
     */
    double growth_zone;

public: // Methods
    /**
     * @brief Builds a manager for a growth zone of the given length.
     *
     * @param growth_zone Length of the growth zone. Must be positive.
     */
    explicit GrowthZoneManager(double growth_zone);

    /**
     * @brief Counts the tip-most elements that lie within the growth zone.
     *
     * Walks from the tip toward the base, accumulating rest lengths, and stops
     * once the material already passed exceeds the growth zone length. An
     * element straddling the boundary is counted as inside, so the count never
     * reaches zero while the rod has elements.
     *
     * @param rest_lengths Element rest lengths, base first and tip last.
     *
     * @return The number of elements, counted from the tip, that are treated
     *         as growing. May equal @c rest_lengths.size() if the whole organ
     *         is shorter than the growth zone.
     */
    [[nodiscard]] Eigen::Index operator()(const Eigen::VectorXd& rest_lengths) const;
};

/**
 * @brief A generator giving one relative growth rate for the whole zone.
 *
 * Callable as @c rate(time), returning the relative axial growth rate
 * [@f$ \dot{\varepsilon}^0_g @f$] shared by every element inside the growth
 * zone. This is the uniform profile the paper uses throughout.
 *
 * @tparam T The candidate generator type.
 */
template<typename T>
concept ConstantGrowthRate = requires(T&& rate, double time)
{
    {rate(time)} -> std::convertible_to<double>;
};

/**
 * @brief A generator giving a growth rate that varies along the growth zone.
 *
 * Callable as @c dist(time, growth_zone_length), returning a function of arc
 * coordinate. That coordinate runs from zero at the BASE of the growth zone to
 * @c growth_zone_length at the tip, which is the reverse of the
 * distance-from-tip convention used elsewhere in this header.
 *
 * The returned profile is averaged over each element per Eq. S18, so it is
 * integrated rather than merely sampled.
 *
 * @tparam T The candidate generator type.
 */
template<typename T>
concept GrowthRateFuncDist = requires(T&& dist, double time, double gz_length)
{
    {dist(time, gz_length)} -> std::convertible_to<std::function<double(double)>>;
};

/**
 * @brief Either kind of growth rate generator.
 *
 * A type satisfying both is dispatched as a @c ConstantGrowthRate, since that
 * branch is tested first.
 *
 * @tparam T The candidate generator type.
 */
template<typename T>
concept GrowthRateGenerator = ConstantGrowthRate<T> or GrowthRateFuncDist<T>;

/**
 * @brief Discretises a growth rate law onto the elements of the growth zone.
 *
 * Wraps either kind of generator behind one call, dispatching at compile time
 * so that a uniform growth rate costs nothing but a fill and the integration
 * machinery is not instantiated at all.
 *
 * @tparam GeneratorType The growth rate law, satisfying
 *         @c GrowthRateGenerator. A @c ConstantGrowthRate yields the same
 *         rate for every element; a @c GrowthRateFuncDist is averaged over
 *         each element per Eq. S18.
 */
template<GrowthRateGenerator GeneratorType>
struct GrowthRateManager
{
public: // Members
    /** @brief The growth rate law being discretised. */
    GeneratorType m_generator;

    /**
     * @brief Trapezoid intervals used when averaging a profile over an element.
     *
     * Unused by the @c ConstantGrowthRate branch, which does no integration.
     */
    Eigen::Index m_num_intervals;

public: // Methods
    /**
     * @brief Builds a manager using the default integration resolution.
     *
     * @param generator The growth rate law.
     */
    explicit GrowthRateManager(GeneratorType generator)
        : m_generator(std::move(generator)),
          m_num_intervals(math::default_interval_count) {}

    /**
     * @brief Builds a manager with an explicit integration resolution.
     *
     * Worth setting when a profile is cheap and smooth, since elements are
     * short and the default count is generous.
     *
     * @param generator The growth rate law.
     * @param num_intervals Trapezoid intervals per element. Must be positive.
     */
    GrowthRateManager(GeneratorType generator, Eigen::Index num_intervals)
        : m_generator(std::move(generator)), m_num_intervals(num_intervals)
    {
        nice_assert(num_intervals > 0, "Must have at least one integration interval");
    }

    /**
     * @brief Evaluates the relative growth rate of each growth zone element.
     *
     * @param time Current growth time. Must be finite.
     * @param rest_lengths Element rest lengths of the whole rod, base first.
     *        Only read by the @c GrowthRateFuncDist branch, which needs the
     *        element extents to integrate over.
     * @param num_gz_elements Number of tip-most elements inside the growth
     *        zone, from @ref GrowthZoneManager. Must be positive.
     * @param growth_zone_length Length of the growth zone. Only read by the
     *        @c GrowthRateFuncDist branch, which uses it to place the arc
     *        coordinate.
     *
     * @return One rate per growth zone element, ordered base-most first so
     *         that it aligns with the tail of the rod's element arrays.
     */
    [[nodiscard]] Eigen::VectorXd operator()(
        double time,
        [[maybe_unused]] const Eigen::VectorXd& rest_lengths,
        Eigen::Index num_gz_elements,
        [[maybe_unused]] double growth_zone_length
    )
    {
        nice_assert(std::isfinite(time), "time must be finite");
        nice_assert(num_gz_elements > 0, "Must have at least one growth_zone_element");
        if constexpr (ConstantGrowthRate<GeneratorType>)
        {
            const auto growth_rate = m_generator(time);
            return Eigen::VectorXd::Constant(num_gz_elements, growth_rate);
        }

        else if constexpr (GrowthRateFuncDist<GeneratorType>)
        {
            nice_assert(
                rest_lengths.size() >= num_gz_elements,
                "Can't have more growth zone elements than rest_lengths"
            );

            // Assumes that growth_rate function is defined on [0, growth_zone_length]
            const auto growth_rate_func = m_generator(time, growth_zone_length);
            double cumulative = 0.0;
            Eigen::VectorXd result(num_gz_elements);
            for (Eigen::Index idx = 0; idx < num_gz_elements; ++idx)
            {
                const auto rev_idx = rest_lengths.size() - idx - 1;
                const auto end_arc_coord = growth_zone_length - cumulative;
                cumulative += rest_lengths(rev_idx);
                const auto start_arc_coord = growth_zone_length - cumulative;
                nice_assert(end_arc_coord > 0.0, "Ending arc coord must be positive");

                const auto rev_rate_idx = num_gz_elements - idx - 1;
                const double scale = 1.0 / rest_lengths(rev_idx);
                const double integral = math::integrate_trapezoid(
                    growth_rate_func,
                    std::max(start_arc_coord, 0.0),
                    end_arc_coord,
                    m_num_intervals
                );
                result(rev_rate_idx) = scale * integral;
            }
            return result;
        }
    }
};

/**
 * @brief Optional rule for how element radii respond to growth.
 *
 * Called as @c manager(radii, rest_length_diffs), where @c radii covers the
 * whole rod and @c rest_length_diffs covers only the growth zone elements, so
 * it aligns with the tail of @c radii. The returned vector is authoritative
 * and replaces the radii; a manager that edits its argument in place and
 * returns it is equally fine.
 *
 * Leave null to hold the radius fixed, which is what growth of a root does:
 * new material is added rather than existing material thinned.
 */
using RadiiManager = std::function<
    Eigen::VectorXd(Eigen::VectorXd&, const Eigen::VectorXd&)
>;

/**
 * @brief The differential growth vector [@f$ \Delta @f$] of Eq. 18.
 *
 * Called as @c manager(rod, num_updates, time) with the relaxed rod, and
 * returns one row per updated voronoi region ordered from the base-most updated
 * region toward the tip. This is the only channel by which the relaxed
 * configuration feeds back into growth, so it is where gravitropism,
 * proprioception and any internal oscillator are expressed.
 *
 * The time is the same growth time handed to @ref growing_cosserat::rods::GrowingRod::update, and is
 * what a nastic movement such as circumnutation oscillates against. Passing it
 * here keeps such a manager a pure function of its arguments, rather than
 * forcing it to carry a step counter of its own.
 *
 * Rows are in LAB (global) coordinates. @c GrowingRod rotates them into
 * material components internally.
 *
 * Mandatory: a growing rod with no differential growth has nothing to steer it.
 */
using DeltaManager =
    std::function<Vector3DStack(const CosseratRod&, Eigen::Index, double)>;

/**
 * @brief Optional intrinsic twist line density [@f$ \tau @f$] against time.
 *
 * Called as @c manager(time), in units of inverse length. Positive is
 * right-handed, negative left-handed. Leave null for an organ with no cell
 * file rotation, which is the non-skewing case.
 */
using IntrinsicTwistManager = std::function<double(double)>;

/**
 * @brief Optional observer invoked with the rod, for output or diagnostics.
 *
 * Must not modify the rod. Leave null to disable.
 */
using WriteCallback = std::function<void(const CosseratRod&)>;

/**
 * @brief A Cosserat rod whose rest configuration is driven by growth.
 *
 * Composed from small policy objects rather than inheritance, so the growth
 * law, the tropic response, the radius rule and the twist profile can each be
 * varied independently with no runtime dispatch. See the file-level notes for
 * the two-step scheme this is meant to sit inside.
 *
 * @tparam GeneratorType The growth rate law, satisfying
 *         @c GrowthRateGenerator. Fixed at compile time so the uniform case
 *         costs nothing.
 */
template<GrowthRateGenerator GeneratorType>
class GrowingRod
{
private: // Friends
    friend struct ::growing_cosserat::testing::GrowingRodAccess;

private: // Members
    /**
     * @brief The body, carrying both the rest and the actual configuration.
     *
     * Held as a @c BodyVariantPtr rather than a @c CosseratRod so that the same
     * body can be handed to the relaxation simulation, which owns its bodies
     * through that handle. Growth only ever engages the @c CosseratRod
     * alternative, so every access goes through @ref current_rod and no
     * visitation is needed.
     */
    BodyVariantPtr m_body;

    // Mandator managers
    /** @brief Locates the growth zone within the current rest lengths. */
    GrowthZoneManager m_gz_manager;
    /** @brief Discretises the growth law onto the growth zone elements. */
    GrowthRateManager<GeneratorType> m_rate_manager;
    /** @brief Supplies the differential growth vector each step. */
    DeltaManager m_delta_manager;

    // Optional managers
    /** @brief Radius response to growth; null holds the radius fixed. */
    RadiiManager m_radii_manager;
    /** @brief Intrinsic twist density; null disables the twist profile. */
    IntrinsicTwistManager m_twist_manager;

    // Callbacks
    /** @brief Invoked at the top of @ref update, on the relaxed state. */
    WriteCallback m_pre_growth_callback;
    /** @brief Invoked at the end of @ref update, on the grown state. */
    WriteCallback m_post_growth_callback;

public: // Methods
    /**
     * @brief Builds a growing organ around an existing rod.
     *
     * The rod's current rest state is taken as the state at time zero, so any
     * initial intrinsic curvature or twist profile should already be baked
     * into it.
     *
     * @param initial_body The starting configuration. Must be non-null and
     *        must hold a @c CosseratRod; the other alternatives do not grow.
     *        Shared with the caller, so the same handle can be given to the
     *        relaxation simulation and will see every growth step.
     * @param growth_zone_length Length of the growth zone
     *        [@f$ L_{gz} @f$]. Must be positive.
     * @param generator The growth rate law, see @c GrowthRateGenerator.
     * @param delta_manager Differential growth vector, Eq. 18. Must not be
     *        null.
     * @param radii_manager Optional radius rule; pass @c nullptr to hold the
     *        radius fixed as the organ extends.
     * @param twist_manager Optional intrinsic twist density, Eq. 20; pass
     *        @c nullptr for an organ with no cell file rotation.
     * @param pre_growth_callback Optional observer run before each growth
     *        step, that is on the relaxed configuration; pass @c nullptr to
     *        disable.
     * @param post_growth_callback Optional observer run after each growth
     *        step, before relaxation; pass @c nullptr to disable.
     */
    GrowingRod(
        BodyVariantPtr initial_body,
        double growth_zone_length,
        GeneratorType generator,
        DeltaManager delta_manager,
        RadiiManager radii_manager,
        IntrinsicTwistManager twist_manager,
        WriteCallback pre_growth_callback,
        WriteCallback post_growth_callback
    ) : m_body(std::move(initial_body)),
        m_gz_manager(GrowthZoneManager(growth_zone_length)),
        m_rate_manager(std::move(generator)),
        m_delta_manager(std::move(delta_manager)),
        m_radii_manager(std::move(radii_manager)),
        m_twist_manager(std::move(twist_manager)),
        m_pre_growth_callback(std::move(pre_growth_callback)),
        m_post_growth_callback(std::move(post_growth_callback))
    {
        // Note: the parameters have already been moved from, so check members.
        nice_assert(m_body != nullptr, "Body can't be null");
        nice_assert(
            std::holds_alternative<CosseratRod>(*m_body),
            "Body must hold a CosseratRod; no other body type grows"
        );
        nice_assert(m_delta_manager != nullptr, "Delta manager can't be null");
    }

    /**
     * @brief The underlying rod, for inspection.
     *
     * Read only, deliberately. Anything wanting to modify the rod, the
     * relaxation simulation above all, works through the body handle it already
     * owns; see the note on ownership in the file documentation. Handing out a
     * mutable rod from here as well would give the same object two routes in
     * and make it impossible to reason about what may change it and when.
     */
    [[nodiscard]] const CosseratRod& rod() const {return current_rod();}

    /**
     * @brief Splits every element whose rest length exceeds a threshold.
     *
     * Iterating growth steps drives rest lengths up without bound, which
     * degrades the discretisation exactly where it matters most, in the growth
     * zone. This restores resolution by dividing an over-long element into two
     * children of equal rest length, as described in SI Appendix 3A of the
     * paper.
     *
     * The split is purely a subdivision of the current configuration, so the
     * actual state is preserved exactly:
     *
     * - the new node is placed at the midpoint of the parent's endpoints, so
     *   the centre-line polyline is unchanged;
     * - both children inherit the parent's frame, so the actual curvature at
     *   the new interior vertex is exactly zero and no rotation is invented;
     * - each child takes half the parent's rest length while taking half the
     *   parent's actual length, so the elastic stretch and the shear vector
     *   carry over unchanged and no elastic energy is created or destroyed;
     * - radius and density are inherited, so volume and mass are conserved.
     *
     * The intrinsic curvature at the new interior vertex is the average of the
     * two vertices flanking the parent, clamped at the ends of the rod. The new
     * vertex sits exactly halfway between them in rest arc-length, so this is
     * linear interpolation of the intrinsic curvature field, and it reproduces
     * the intrinsic twist profile of Eq. 20 exactly wherever that profile is in
     * its linear ramp. Curvature at pre-existing vertices is left alone: it is
     * a density per unit rest length and subdividing does not change it.
     *
     * Each qualifying element is split at most once per call, matching the
     * paper. An element longer than twice the threshold therefore still exceeds
     * it afterwards; call again, or check the return value, if that is
     * possible for your threshold. With the paper's choice of an initial
     * @f$ \hat{\ell} = R/4 @f$ and a threshold of @f$ R/3 @f$ it never is.
     *
     * When nothing needs splitting this allocates nothing and returns
     * immediately, so it is cheap to call after every growth step.
     *
     * @param max_rest_length Threshold on the element REST length, in the
     *        rod's length units. Must be positive and finite. Deliberately
     *        independent of the radius; scale it yourself if you want the
     *        paper's @f$ R/3 @f$.
     * @param bend_shear_args Forwarded to the rod constructor exactly as in
     *        @ref update. These must correspond to the post-split element
     *        count, so pass elastic moduli rather than pre-built stiffness
     *        matrices unless you have sized the matrices yourself.
     *
     * @return The number of elements that were split, and hence the number of
     *         nodes added. Zero means the rod was left untouched.
     */
    template<typename... T>
    Eigen::Index remesh(double max_rest_length, T&&... bend_shear_args)
    {
        nice_assert(
            std::isfinite(max_rest_length) and max_rest_length > 0.0,
            "max_rest_length must be positive and finite"
        );

        const Eigen::Index num_splits =
            (current_rod().rest_lengths().array() > max_rest_length).count();
        if (num_splits == 0) return 0;

        apply_splits(max_rest_length, num_splits);
        update_rod_in_place(std::forward<T>(bend_shear_args)...);
        return num_splits;
    }

    /**
     * @brief Runs the pre-growth callback, if one was supplied.
     *
     * Called at the top of @ref update. Exposed so that a final observation can
     * be made on the relaxed state after the last growth step, which would
     * otherwise never be seen by a callback.
     */
    void run_pre_growth_callback()
    {
        if (m_pre_growth_callback != nullptr) m_pre_growth_callback(current_rod());
    }

    /**
     * @brief Advances the rest configuration by one growth step.
     *
     * In order:
     *
     * -# The growth zone is relocated from the current rest lengths, so it
     *    tracks the receding tip.
     * -# The growth rate of each growth zone element is evaluated, Eq. 16.
     * -# Rest length increments are computed, Eq. S20.
     * -# The bending components of intrinsic curvature are advanced by
     *    explicit Euler on Eq. 17. Outside the growth zone the rate is zero, so
     *    curvature acquired there freezes in as the material matures.
     * -# Rest lengths and radii are extended.
     * -# The intrinsic twist profile is written, Eq. 20.
     *
     * Everything that integrates a rate reads the configuration as it stands
     * at the start of the step, so all of the rate evaluation happens before
     * any of the rest state is mutated. The rod does not recompute its
     * curvatures when rest lengths are written, so a cached curvature has to be
     * paired with the rest lengths it was computed against. The twist profile
     * is a snapshot rather than a rate and is therefore applied afterwards, so
     * that the stored twist matches the rest lengths stored beside it.
     *
     * The rod is then rebuilt so that stiffnesses, inertia and voronoi rest
     * lengths follow the new rest state. Positions, frames and both velocity
     * fields survive.
     *
     * @tparam T Argument pack forwarded to the rod constructor; see
     *         @p bend_shear_args.
     *
     * @param time Current growth time, passed to the rate and twist managers.
     *        Must be finite.
     * @param dt Growth timestep. Must be positive and finite. This is the slow
     *        outer timestep, not the elastic relaxation timestep; the paper
     *        sizes it so that @f$ \dot{\varepsilon}^0_g \Delta t = 0.01 @f$.
     * @param bend_shear_args Forwarded to the rod constructor to rebuild the
     *        stiffnesses. Either a Young's modulus, a Young's modulus and a
     *        shear modulus, or a stack of bending matrices sized to the
     *        current element count.
     */
    template<typename... T>
    void update(double time, double dt, T&&... bend_shear_args)
    {
        nice_assert(std::isfinite(time), "time must be a finite number");
        nice_assert(std::isfinite(dt) and dt > 0.0, "dt must be positive and finite");
        run_pre_growth_callback();

        const auto num_gz_elements = update_growth_zone();
        const Eigen::VectorXd nz_growth_rates = update_growth_rates(time, num_gz_elements);
        nice_assert(
            (nz_growth_rates.array() >= 0.0).all(), "Growth rates should be non-negative"
        );

        const Eigen::VectorXd rest_length_diffs =
            update_rest_length_diffs(nz_growth_rates, dt);

        const auto num_voronoi = current_rod().num_voronoi();
        const auto num_updates = num_voronoi >= num_gz_elements ?
            num_gz_elements : num_gz_elements - 1;
        nice_assert(num_updates > 0, "Must have at least one voronoi region to update");

        // Everything that integrates a rate is evaluated against the state at
        // the start of the step, so the bending update runs before any of the
        // rest state is mutated. In particular the rod does not recompute its
        // curvatures when rest lengths are written, so a cached kappa must be
        // paired with the rest lengths it was computed against.
        update_kappas_in_place(nz_growth_rates, time, dt, num_gz_elements, num_updates);

        update_rest_lengths_in_place(rest_length_diffs);
        update_radii_in_place(rest_length_diffs);
        nice_assert((current_rod().radii().array() > 0.0).all(), "Rod radii must be positive");

        // The twist profile is a snapshot rather than a rate, so it is applied
        // after the extension so that the stored rest twist is exactly Eq. 20
        // evaluated on the rest lengths stored alongside it.
        update_intrinsic_twist_in_place(time, num_updates);

        update_rod_in_place(std::forward<T>(bend_shear_args)...);
        run_post_growth_callback();
    }

private: // Methods
    /**
     * @brief The rod held by the body variant.
     *
     * The constructor establishes that the @c CosseratRod alternative is
     * engaged, and nothing here ever changes which alternative that is, so this
     * is the one place the variant is unwrapped and no visitor is required.
     */
    [[nodiscard]] CosseratRod& current_rod() {return std::get<CosseratRod>(*m_body);}

    /** @brief The rod held by the body variant. */
    [[nodiscard]] const CosseratRod& current_rod() const
    {
        return std::get<CosseratRod>(*m_body);
    }

    /** @brief Runs the post-growth callback, if one was supplied. */
    void run_post_growth_callback()
    {
        if (m_post_growth_callback != nullptr) m_post_growth_callback(current_rod());
    }

    /**
     * @brief Rebuilds the rod around the current arrays, preserving motion.
     *
     * The rebuilt rod is assigned into the body variant rather than replacing
     * the handle, so anything else holding the @c BodyVariantPtr, the
     * simulation above all, keeps pointing at the live rod.
     *
     * The rod derives its stiffnesses, inertia and voronoi rest lengths from
     * the rest state at construction, so a rebuild is how any change to the
     * rest state takes effect. Reconstruction also resizes the rod to whatever
     * the arrays now say, which is what lets @ref remesh change the element
     * count. Motion is not part of the rest state and is carried across by
     * hand, since construction zeroes it.
     *
     * @tparam T Argument pack selecting a @ref remake_rod overload.
     * @param args Forwarded to @ref remake_rod.
     */
    template<typename... T>
    void update_rod_in_place(T&&... args)
    {
        // Shouldn't be needed, but preserve velocities just in case
        Vector3DStack velocities = std::move(current_rod().mutable_velocities());
        Vector3DStack angular_velocities = std::move(current_rod().mutable_angular_velocities());
        current_rod() = remake_rod(std::forward<T>(args)...);
        Vector3DStack& current_velocities = current_rod().mutable_velocities();
        Vector3DStack& current_angular_velocities = current_rod().mutable_angular_velocities();
        current_velocities = std::move(velocities);
        current_angular_velocities = std::move(angular_velocities);
    }

    /**
     * @brief Rebuilds from explicit stiffness matrices.
     *
     * The caller owns the sizing here, so this overload is only usable when the
     * element count is unchanged or the matrices were built for the new count.
     *
     * @param bending_matrices Bending stiffnesses, one per voronoi region.
     * @return The rebuilt rod.
     */
    CosseratRod remake_rod(Matrix3DStack bending_matrices)
    {
        return CosseratRod(
            std::move(current_rod().mutable_positions()),
            std::move(current_rod().mutable_frames()),
            std::move(bending_matrices),
            std::move(current_rod().mutable_shearing_matrices()),
            std::move(current_rod().mutable_rest_sigmas()),
            std::move(current_rod().mutable_densities()),
            std::move(current_rod().mutable_radii()),
            std::move(current_rod().mutable_rest_lengths()),
            std::move(current_rod().mutable_rest_kappas()),
            true /* respect radii */
        );
    }

    /**
     * @brief Rebuilds from elastic moduli, deriving the stiffnesses.
     *
     * Safe across a change of element count, so this is the overload to use
     * with @ref remesh.
     *
     * @param youngs_modulus Young's modulus. Must be positive.
     * @param shear_modulus Shear modulus. Must be positive.
     * @return The rebuilt rod.
     */
    CosseratRod remake_rod(double youngs_modulus, double shear_modulus)
    {
        return CosseratRod(
            std::move(current_rod().mutable_positions()),
            std::move(current_rod().mutable_frames()),
            std::move(current_rod().mutable_rest_sigmas()),
            std::move(current_rod().mutable_densities()),
            std::move(current_rod().mutable_radii()),
            std::move(current_rod().mutable_rest_lengths()),
            std::move(current_rod().mutable_rest_kappas()),
            true, /* respect radii */
            youngs_modulus,
            shear_modulus
        );
    }

    /**
     * @brief Rebuilds from Young's modulus alone, taking @f$ G = E/3 @f$.
     *
     * Safe across a change of element count.
     *
     * @param youngs_modulus Young's modulus. Must be positive.
     * @return The rebuilt rod.
     */
    CosseratRod remake_rod(double youngs_modulus)
    {
        return CosseratRod(
            std::move(current_rod().mutable_positions()),
            std::move(current_rod().mutable_frames()),
            std::move(current_rod().mutable_rest_sigmas()),
            std::move(current_rod().mutable_densities()),
            std::move(current_rod().mutable_radii()),
            std::move(current_rod().mutable_rest_lengths()),
            std::move(current_rod().mutable_rest_kappas()),
            true, /* respect radii */
            youngs_modulus
        );
    }

    /**
     * @brief Intrinsic curvature for a node inserted at the centre of element
     *        @p element_idx.
     *
     * The new vertex lies exactly halfway in rest arc-length between the two
     * vertices flanking the parent element, so the average of their curvatures
     * is the linear interpolant. At the ends of the rod only one flanking
     * vertex exists and its value is carried across unchanged.
     *
     * @param element_idx Index of the element being split.
     *
     * @return The intrinsic curvature to assign, in material components.
     */
    Eigen::Vector3d split_kappa(Eigen::Index element_idx) const
    {
        const Vector3DStack& rest_kappas = current_rod().rest_kappas();
        const Eigen::Index num_voronoi = rest_kappas.rows();
        if (num_voronoi == 0) return Eigen::Vector3d::Zero();

        const bool has_base_side = element_idx >= 1;
        const bool has_tip_side = element_idx <= num_voronoi - 1;
        if (not has_base_side) return rest_kappas.row(0).transpose();
        if (not has_tip_side) return rest_kappas.row(num_voronoi - 1).transpose();
        return 0.5 * (
            rest_kappas.row(element_idx - 1) + rest_kappas.row(element_idx)
        ).transpose();
    }

    /**
     * @brief Rewrites every array in the rod with the subdivided mesh.
     *
     * Runs in a single pass over the old elements and leaves the rod's arrays
     * resized in place, ready for @ref update_rod_in_place to move them into a
     * freshly constructed rod that will derive the new element counts,
     * stiffnesses and inertia from them. Velocities are resized here too, so
     * that the save and restore in @ref update_rod_in_place still lines up.
     *
     * @param max_rest_length Threshold on the element rest length; elements
     *        strictly above it are split.
     * @param num_splits Number of elements that will be split, counted by the
     *        caller so the new arrays can be sized in one shot.
     */
    void apply_splits(double max_rest_length, Eigen::Index num_splits)
    {
        const Vector3DStack& positions = current_rod().positions();
        const Matrix3DStack& frames = current_rod().frames();
        const Vector3DStack& rest_sigmas = current_rod().rest_sigmas();
        const Eigen::VectorXd& densities = current_rod().densities();
        const Eigen::VectorXd& radii = current_rod().radii();
        const Eigen::VectorXd& rest_lengths = current_rod().rest_lengths();
        const Vector3DStack& rest_kappas = current_rod().rest_kappas();
        const Vector3DStack& velocities = current_rod().velocities();
        const Vector3DStack& angular_velocities = current_rod().angular_velocities();

        const Eigen::Index num_elements = rest_lengths.size();
        const Eigen::Index new_num_elements = num_elements + num_splits;
        const Eigen::Index new_num_nodes = new_num_elements + 1;
        const Eigen::Index new_num_voronoi = new_num_elements - 1;

        Vector3DStack new_positions(new_num_nodes, 3);
        Vector3DStack new_velocities(new_num_nodes, 3);
        Matrix3DStack new_frames;
        new_frames.reserve(static_cast<std::size_t>(new_num_elements));
        Vector3DStack new_rest_sigmas(new_num_elements, 3);
        Eigen::VectorXd new_densities(new_num_elements);
        Eigen::VectorXd new_radii(new_num_elements);
        Eigen::VectorXd new_rest_lengths(new_num_elements);
        Vector3DStack new_angular_velocities(new_num_elements, 3);
        Vector3DStack new_rest_kappas(new_num_voronoi, 3);

        new_positions.row(0) = positions.row(0);
        new_velocities.row(0) = velocities.row(0);

        Eigen::Index out = 0;
        for (Eigen::Index idx = 0; idx < num_elements; ++idx)
        {
            const bool split = rest_lengths(idx) > max_rest_length;
            const Eigen::Index num_children = split ? 2 : 1;
            const double child_rest_length =
                rest_lengths(idx) / static_cast<double>(num_children);

            for (Eigen::Index child = 0; child < num_children; ++child)
            {
                new_frames.push_back(frames[static_cast<std::size_t>(idx)]);
                new_rest_sigmas.row(out + child) = rest_sigmas.row(idx);
                new_densities(out + child) = densities(idx);
                new_radii(out + child) = radii(idx);
                new_rest_lengths(out + child) = child_rest_length;
                new_angular_velocities.row(out + child) = angular_velocities.row(idx);
            }

            if (split)
            {
                // The parent is a straight segment, so its midpoint keeps the
                // polyline, and hence every element's actual length, unchanged.
                new_positions.row(out + 1) =
                    0.5 * (positions.row(idx) + positions.row(idx + 1));
                new_velocities.row(out + 1) =
                    0.5 * (velocities.row(idx) + velocities.row(idx + 1));
                new_rest_kappas.row(out) = split_kappa(idx).transpose();
            }

            const Eigen::Index end_node = out + num_children;
            new_positions.row(end_node) = positions.row(idx + 1);
            new_velocities.row(end_node) = velocities.row(idx + 1);

            // The node closing this element is interior unless it is the tip.
            const Eigen::Index end_voronoi = end_node - 1;
            if (end_voronoi < new_num_voronoi)
            {
                new_rest_kappas.row(end_voronoi) = rest_kappas.row(idx);
            }
            out += num_children;
        }

        current_rod().mutable_positions() = std::move(new_positions);
        current_rod().mutable_frames() = std::move(new_frames);
        current_rod().mutable_rest_sigmas() = std::move(new_rest_sigmas);
        current_rod().mutable_densities() = std::move(new_densities);
        current_rod().mutable_radii() = std::move(new_radii);
        current_rod().mutable_rest_lengths() = std::move(new_rest_lengths);
        current_rod().mutable_rest_kappas() = std::move(new_rest_kappas);
        current_rod().mutable_velocities() = std::move(new_velocities);
        current_rod().mutable_angular_velocities() = std::move(new_angular_velocities);
    }

    /**
     * @brief Relocates the growth zone against the current rest lengths.
     *
     * @return The number of tip-most elements inside the growth zone.
     */
    Eigen::Index update_growth_zone() const {return m_gz_manager(current_rod().rest_lengths());}

    /**
     * Rest arc-length from the tip to each voronoi vertex. Voronoi region i
     * sits at the vertex between elements i and i + 1, so everything from
     * element i + 1 onward lies between it and the tip.
     *
     * @return One distance per voronoi region, base first.
     */
    Eigen::VectorXd voronoi_tip_distances() const
    {
        const Eigen::VectorXd& rest_lengths = current_rod().rest_lengths();
        const Eigen::Index num_elements = rest_lengths.size();
        Eigen::VectorXd distances(num_elements - 1);
        double beyond = 0.0;
        for (Eigen::Index idx = num_elements - 1; idx >= 1; --idx)
        {
            beyond += rest_lengths(idx);
            distances(idx - 1) = beyond;
        }
        return distances;
    }

    /**
     * @brief Evaluates the growth rate of each growth zone element, Eq. 16.
     *
     * @param time Current growth time.
     * @param num_gz_elements Number of elements inside the growth zone.
     * @return One rate per growth zone element, base-most first.
     */
    Eigen::VectorXd update_growth_rates(double time, Eigen::Index num_gz_elements)
    {
        return m_rate_manager(
            time, current_rod().rest_lengths(), num_gz_elements, m_gz_manager.growth_zone
        );
    }

    /**
     * @brief Rest length increments over one growth step, Eq. S20.
     *
     * First order in @p dt, matching the paper. Must be evaluated before the
     * rest lengths are mutated.
     *
     * @param nz_growth_rates Growth rates of the growth zone elements.
     * @param dt Growth timestep.
     * @return One increment per growth zone element, aligned with the tail of
     *         the rod's rest lengths.
     */
    Eigen::VectorXd update_rest_length_diffs(const Eigen::VectorXd& nz_growth_rates, double dt) const
    {
        const auto num_gz_elements = nz_growth_rates.size();
        const auto& rest_lengths = current_rod().rest_lengths().tail(num_gz_elements);
        return dt * rest_lengths.cwiseProduct(nz_growth_rates);
    }

    /**
     * @brief Applies the radius rule, if one was supplied.
     *
     * @param rest_length_diffs Rest length increments for the growth zone
     *        elements, aligned with the tail of the radii.
     */
    void update_radii_in_place(const Eigen::VectorXd& rest_length_diffs)
    {
        if (m_radii_manager == nullptr) return;
        Eigen::VectorXd& radii = current_rod().mutable_radii();
        // The returned vector is authoritative; a manager that edits in place
        // and returns its argument is also fine, since the call completes
        // before the assignment.
        radii = m_radii_manager(radii, rest_length_diffs);
    }

    /**
     * @brief Extends the rest lengths of the growth zone elements.
     *
     * @param rest_length_diffs Rest length increments, aligned with the tail of
     *        the rod's rest lengths.
     */
    void update_rest_lengths_in_place(const Eigen::VectorXd& rest_length_diffs)
    {
        const auto num_gz_elements = rest_length_diffs.size();
        current_rod().mutable_rest_lengths().tail(num_gz_elements) += rest_length_diffs;
    }

    /**
     * Advances the bending components of the intrinsic curvature, Eq. 17.
     *
     * Reads the rest state as it stands at the start of the growth step; the
     * caller must not have extended the rest lengths yet.
     *
     * @param growth_rates Growth rates of the growth zone elements.
     * @param time Current growth time, handed to the differential growth
     *        manager so a nastic movement can oscillate against it.
     * @param dt Growth timestep.
     * @param num_gz_elements Number of elements inside the growth zone, used
     *        to tell whether the base-most updated region has a growing
     *        element on its base side.
     * @param num_updates Number of tip-most voronoi regions to advance.
     */
    void update_kappas_in_place(
        const Eigen::VectorXd& growth_rates,
        double time,
        double dt,
        Eigen::Index num_gz_elements,
        Eigen::Index num_updates
    )
    {
        const auto num_voronoi = current_rod().num_voronoi();
        const Vector3DStack Delta = m_delta_manager(current_rod(), num_updates, time);
        nice_assert(Delta.rows() == num_updates, "Expected Delta to correspond to updates");
        const Eigen::VectorXd& rest_lengths = current_rod().rest_lengths();
        const Eigen::VectorXd& radii = current_rod().radii();
        const Matrix3DStack& frames = current_rod().frames();
        Vector3DStack& rest_kappas = current_rod().mutable_rest_kappas();

        for (Eigen::Index idx = 0; idx < num_updates; ++idx)
        {
            const auto global_idx = num_voronoi - num_updates + idx;

            // Frame at the interior vertex, Eq. S26. The intrinsic curvature is
            // used rather than the actual one, matching the paper, and the
            // half-step is in rest arc-length because both curvatures are
            // normalised by the voronoi rest length. Read before the row is
            // written below.
            const Eigen::Vector3d kappa = rest_kappas.row(global_idx).transpose();
            const Eigen::Matrix3d Q_int = propagated_frame(
                frames[global_idx], kappa, 0.5 * rest_lengths(global_idx)
            );
            const Eigen::Vector3d d3_int = Q_int.row(2).transpose();

            // Deal with implicit zero growth rate outside growth zone elements
            const auto local_idx = num_updates == num_gz_elements ? idx - 1 : idx;
            const auto li = rest_lengths(global_idx);
            const auto lip1 = rest_lengths(global_idx + 1);
            const auto eip1 = growth_rates(local_idx + 1);
            const auto ri = radii(global_idx);
            const auto rip1 = radii(global_idx + 1);
            const auto den = li * ri + lip1 * rip1;
            double numerator;
            if (local_idx == -1) numerator = lip1 * eip1;
            else numerator = li * growth_rates(local_idx) + lip1 * eip1;
            const auto left_scale = numerator / den;

            // Eq. 17 in lab coordinates: Delta arrives in the lab frame and
            // d3_int is the lab-frame director, so the cross product is a lab
            // vector.
            const Eigen::Vector3d delta_int = Delta.row(idx).transpose();
            const Eigen::Vector3d kappa_dot_lab =
                left_scale * d3_int.cross(delta_int);

            // Rest kappas are stored in material components, so rotate. The
            // cross product is orthogonal to d3_int and Q_int maps d3_int onto
            // e3, so the third component of kappa_dot vanishes identically:
            // differential growth drives bending only, never twist.
            const Eigen::Vector3d kappa_dot = Q_int * kappa_dot_lab;
            rest_kappas.row(global_idx) += dt * kappa_dot.transpose();
        }
    }

    /**
     * Writes the intrinsic twist profile, Eq. 20.
     *
     * The profile ramps linearly from zero at the apex to tau at the base of
     * the growth zone and holds there. Assigning it in closed form satisfies
     * Eq. 21 exactly and saturates at tau, rather than accumulating a rate.
     * Only the updated window is written, so material that has left the growth
     * zone keeps the value it froze with even if tau varies in time.
     *
     * Must be called after the rest lengths have been extended, so that the
     * stored twist matches the stored rest lengths.
     *
     * @param time Current growth time, passed to the twist manager.
     * @param num_updates Number of tip-most voronoi regions to write.
     */
    void update_intrinsic_twist_in_place(double time, Eigen::Index num_updates)
    {
        if (m_twist_manager == nullptr) return;
        const double twist_density = m_twist_manager(time);
        const auto num_voronoi = current_rod().num_voronoi();
        const Eigen::VectorXd tip_distances = voronoi_tip_distances();
        Vector3DStack& rest_kappas = current_rod().mutable_rest_kappas();

        for (Eigen::Index idx = 0; idx < num_updates; ++idx)
        {
            const auto global_idx = num_voronoi - num_updates + idx;
            const double ramp = std::min(
                tip_distances(global_idx) / m_gz_manager.growth_zone, 1.0
            );
            rest_kappas(global_idx, 2) = twist_density * ramp;
        }
    }
};
} // End namespace growing_cosserat::rods
