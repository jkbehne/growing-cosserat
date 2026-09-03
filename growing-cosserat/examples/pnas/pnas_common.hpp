#pragma once

/**
 * @file pnas_common.hpp
 * @brief Shared setup for the PNAS root growth examples.
 *
 * Common ground for the examples reproducing Porat, Tekinalp, Bhosale, Gazzola
 * and Meroz, "On the mechanical origins of waving, coiling and skewing in
 * Arabidopsis thaliana roots", PNAS 121(11) e2312761121 (2024). Parameter
 * values are Table 1 of that paper; equation numbers refer to it, and numbers
 * prefixed S to its SI Appendix.
 *
 * @section pnas_units Units are millimetre-gram-second, not SI
 *
 * @c CosseratRod validates its element volumes against
 * @c CosseratRod::tolerance, a @c static @c constexpr of 1e-12, and
 * @c GrowingRod rebuilds the rod through constructors that take that default.
 * An Arabidopsis root at the paper's dimensions has element volumes of about
 * @f$ 8.6\times10^{-13}\,\mathrm{m}^3 @f$, which is below that bound, so in SI
 * metres the rod refuses to build. Working in millimetres lifts the same
 * volumes to about @f$ 8.6\times10^{-4} @f$ and the problem disappears.
 *
 * Conversions used here, for a system of millimetres, grams and seconds:
 *
 * | Quantity        | SI                     | Here                   |
 * |-----------------|------------------------|------------------------|
 * | length          | 1 m                    | 1e3 mm                 |
 * | density         | 1e4 kg/m^3             | 1e-2 g/mm^3            |
 * | stress, modulus | 50 MPa                 | 50e6 (numerically equal) |
 * | force           | 1 N                    | 1e6 (micronewtons)     |
 * | spring constant | 1 kg/s^2               | 1e3                    |
 * | damping         | 1 kg/s                 | 1e3                    |
 *
 * Stress is numerically unchanged because force and area scale together, which
 * is why Young's modulus keeps the value the paper quotes.
 *
 * @section pnas_scheme The two-step loop
 *
 * Each outer iteration grows the rest configuration and then relaxes the rod
 * to mechanical equilibrium, following Fig. 1D. The organ and the simulation
 * share one @c BodyVariantPtr, so growth is visible to the solver without any
 * further plumbing.
 *
 * The simulation graph is rebuilt every growth step rather than built once.
 * That is required for the substrate examples, where the set of adhered nodes
 * grows as material matures, and it is harmless elsewhere.
 *
 * @section pnas_output Output
 *
 * Diagnostics are deliberately not registered on the simulation graph. Writing
 * every relaxation step would produce thousands of frames per growth step, all
 * of them showing the same slow shape. Instead the organ's own post-growth
 * callback drives a @c BasicDiagnostics, so exactly one frame is written per
 * growth step, in the layout
 * @c cosserat_python_tools.utils.binary_file_utils expects:
 *
 * @verbatim
 *   base/step_000000000_st_0.000/root/positions.bin
 *                                    /frames.bin
 *                                    /radii.bin
 * @endverbatim
 */

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <Eigen/Core>

#include <fstream>
#include <ios>

#include <nlohmann/json.hpp>

#include <cosserat/physics/bodies.hpp>
#include <cosserat/physics/quantities.hpp>
#include <cosserat/physics/constraints.hpp>
#include <cosserat/physics/damping.hpp>
#include <cosserat/physics/rods.hpp>
#include <cosserat/simulation/diagnostics.hpp>
#include <cosserat/simulation/logging.hpp>
#include <cosserat/simulation/simulation_graph.hpp>
#include <cosserat/simulation/solver.hpp>
#include <cosserat/simulation/stop_criteria.hpp>
#include <cosserat/utils/file_utils.hpp>
#include <cosserat/utils/assertions.hpp>

#include <growing-cosserat/rods/growing_rod.hpp>
#include <growing-cosserat/rods/growth_tools.hpp>

#include <cxxopts.hpp>
#include <spdlog/spdlog.h>

namespace pnas {

using cosserat::Matrix3DStack;
using cosserat::Vector3DStack;
using cosserat::physics::BodyVariant;
using cosserat::physics::BodyVariantPtr;
using cosserat::physics::CosseratRod;
using cosserat::utils::nice_assert;

/** @brief Solver over the graph, as in the cosserat examples. */
using SolverType =
    cosserat::simulation::Solver<cosserat::simulation::SimulationGraph>;

// ---------------------------------------------------------------------------
// Table 1 of the paper, in millimetre-gram-second units.
// ---------------------------------------------------------------------------

/** @brief Organ radius @f$ R @f$, 100 um. */
inline constexpr double default_radius = 0.1;

/** @brief Growth zone length @f$ L_{gz} @f$, 1 mm. */
inline constexpr double default_growth_zone = 1.0;

/** @brief Initial organ length @f$ L_0 @f$, 1.1 mm. */
inline constexpr double default_initial_length = 1.1;

/** @brief Relative growth rate @f$ \dot{\varepsilon}^0_g @f$, 0.2 per hour. */
inline constexpr double default_growth_rate = 0.2 / 3600.0;

/** @brief Young's modulus @f$ E @f$, 50 MPa. */
inline constexpr double default_youngs_modulus = 50.0e6;

/**
 * @brief Density, the paper's inflated 1e4 kg/m^3.
 *
 * SI Appendix 3B notes this is well above a real root's density and is chosen
 * to damp the elastic oscillations during relaxation. It does not affect the
 * quasi-static configuration.
 */
inline constexpr double default_density = 1.0e-2;

/** @brief Gravitropic gain @f$ \beta @f$. */
inline constexpr double default_gravitropic_gain = 0.2;

/** @brief Proprioceptive gain @f$ \gamma @f$, dimensionless in the PNAS form. */
inline constexpr double default_proprioceptive_gain = 0.1;

/**
 * @brief Growth timestep, 3 minutes.
 *
 * SI Appendix 3A sizes this so the incremental growth strain is
 * @f$ \dot{\varepsilon}^0_g \Delta t = 0.01 @f$, keeping the extension added in
 * one step below the discretisation length.
 */
inline constexpr double default_growth_step = 180.0;

/** @brief Element rest length at which an element is split, @f$ R/3 @f$. */
inline constexpr double default_max_rest_length = default_radius / 3.0;

/** @brief Initial element rest length, @f$ R/4 @f$. */
inline constexpr double default_element_length = default_radius / 4.0;

/**
 * @brief Translational damping during relaxation, the paper's 0.25 kg/s.
 *
 * Used with @c PhysicalAnalyticalDamper, whose translational coefficient is
 * @f$ e^{-\gamma_t \Delta t / m_i} @f$, so the constant carries units of mass
 * over time and the paper's value converts directly. @c LegacyAnalyticalDamper
 * would be wrong here: its constant is a bare rate, so the same number leaves
 * the rod ringing at hundreds of millimetres per second indefinitely.
 */
inline constexpr double default_damping = 250.0;

/**
 * @brief Rotational damping during relaxation.
 *
 * Carries units of inertia over time, since the rotational coefficient is
 * @f$ e^{-\gamma_r \Delta t (J^{-1})_{ij}} @f$. Chosen so that the rotational
 * decay per step is comparable to the translational one for an element of the
 * paper's dimensions.
 */
inline constexpr double default_rotational_damping = 0.43;

/**
 * @brief Speed below which the rod counts as settled, in mm/s.
 *
 * Relaxation is overdamped creep rather than a decaying oscillation, so the
 * measure falls off roughly as a power of time rather than exponentially and
 * the last decade is far more expensive than the first. This threshold stops
 * once the residual motion is small against the elastic transient, which for
 * the paper's parameters peaks near 5 mm/s.
 */
inline constexpr double default_settle_speed = 0.5;

/** @brief How long the rod must stay quiet before it is believed, in seconds. */
inline constexpr double default_settle_time = 2.0e-5;

/**
 * @brief Cap on one relaxation, in seconds.
 *
 * A criterion watching the state cannot promise to return, so relaxation is
 * always bounded. Hitting the cap is reported rather than ignored: it means the
 * step was left short of equilibrium and the quasi-static assumption is being
 * strained. Sized with headroom: relaxation typically settles well inside
 * this, and a cap that merely brushes the settling time turns every step into
 * a timeout.
 */
inline constexpr double default_max_relaxation_time = 2.0e-2;

/**
 * @brief Converts the PNAS proprioceptive gain to the form growth_tools takes.
 *
 * The PNAS paper writes the counter-curving term as
 * @f$ -\gamma R \kappa \hat{N} @f$ with a dimensionless gain, while
 * @c growth_tools follows the Frontiers convention
 * @f$ -\gamma \kappa \hat{N} @f$ with a gain carrying units of length.
 *
 * @param pnas_gain The dimensionless gain from Table 1.
 * @param radius The organ radius.
 * @return The gain to hand to @c Proprioception.
 */
[[nodiscard]] inline double proprioception_gain(
    const double pnas_gain, const double radius
)
{
    return pnas_gain * radius;
}

/**
 * @brief Gravity direction for an organ on a plane tilted by @p tilt.
 *
 * The examples keep the substrate horizontal and tilt gravity instead, which is
 * the same physical problem in a rotated frame and avoids having to build and
 * pin a tilted mesh. This is also the frame SI Appendix 6 works in: the plane
 * is @f$ z = 0 @f$ and
 * @f$ \hat{g} = -\cos\alpha\,\hat{y} - \sin\alpha\,\hat{z} @f$, so @p tilt is
 * measured from the vertical exactly as @f$ \alpha @f$ is in the paper. At
 * @f$ \alpha = 0 @f$ gravity lies in the plane and the root grows straight; at
 * @f$ \alpha = 90^\circ @f$ it points straight into the plane.
 *
 * @param tilt Substrate tilt @f$ \alpha @f$, in radians.
 * @return A unit vector along gravity.
 */
[[nodiscard]] inline Eigen::Vector3d tilted_gravity(const double tilt)
{
    return Eigen::Vector3d{0.0, -std::cos(tilt), -std::sin(tilt)};
}

/**
 * @brief Builds the initial straight root as a shared body.
 *
 * The caller keeps the handle and gives it to both the organ and the
 * simulation, which is how the two stay in step.
 *
 * @param num_elements Elements in the initial discretisation.
 * @param start Position of the base.
 * @param direction Unit vector the root initially points along.
 * @param normal Unit vector fixing the roll of the material frame.
 * @param length Initial length.
 * @param radius Organ radius.
 * @param density Mass density.
 * @param youngs_modulus Young's modulus.
 * @return A body holding the rod.
 */
[[nodiscard]] inline BodyVariantPtr make_root(
    const std::int64_t num_elements,
    const Eigen::Vector3d& start,
    const Eigen::Vector3d& direction,
    const Eigen::Vector3d& normal,
    const double length,
    const double radius,
    const double density,
    const double youngs_modulus
)
{
    return std::make_shared<BodyVariant>(
        cosserat::physics::straight_cosserat_rod(
            num_elements, start, direction, normal, length, radius, density,
            youngs_modulus,
            // Radius is held rather than derived from a conserved volume:
            // growth adds material rather than thinning what is there.
            true /* respect_radii */,
            CosseratRod::tolerance
        )
    );
}

/** @brief The rod inside a body handle. */
[[nodiscard]] inline CosseratRod& rod_of(const BodyVariantPtr& body)
{
    return std::get<CosseratRod>(*body);
}

/** @brief The rod inside a body handle. */
[[nodiscard]] inline const CosseratRod& const_rod_of(const BodyVariantPtr& body)
{
    return std::get<CosseratRod>(*body);
}

/**
 * @brief Writes one animation frame per growth step.
 *
 * Wraps a @c BasicDiagnostics so the output lands in the directory layout
 * @c cosserat_python_tools reads, while being driven by the organ's post-growth
 * callback rather than by the simulation graph. The organ's callback is handed
 * only the rod, so the frame index and time are held here and advanced by the
 * owner of the growth loop through @ref advance.
 */
class GrowthFrameWriter
{
private: // Members
    cosserat::simulation::BasicDiagnostics m_diagnostics;
    double m_time;
    std::uint64_t m_step;

public: // Methods
    /**
     * @brief Builds a writer rooted at a directory.
     *
     * @param base_path Directory to write frames beneath.
     * @param body_name Name of the body, used for the per-body subdirectory.
     * @param steps_to_skip Growth steps between frames; one writes every step.
     */
    GrowthFrameWriter(
        std::filesystem::path base_path,
        std::string body_name,
        const std::uint64_t steps_to_skip
    ) : m_diagnostics(std::move(base_path), std::move(body_name), steps_to_skip),
        m_time(0.0),
        m_step(0)
    {}

    /**
     * @brief Sets the growth time and step the next frame is labelled with.
     *
     * @param time Current growth time.
     * @param step Current growth step index.
     */
    void advance(const double time, const std::uint64_t step)
    {
        m_time = time;
        m_step = step;
    }

    /**
     * @brief Writes the rod, if this step falls on the schedule.
     * @param rod The rod to write.
     */
    void operator()(const CosseratRod& rod)
    {
        static_cast<void>(m_diagnostics.make_callback(rod, m_time, m_step));
    }
};

/** @brief What one relaxation did. */
struct RelaxationResult
{
    /** @brief True if the settle criterion fired, false if the cap was hit. */
    bool settled;

    /** @brief Residual material point speed when relaxation ended, in mm/s. */
    double residual_speed;

    /** @brief Relaxation time elapsed, in seconds. */
    double elapsed;
};

/** @brief Knobs controlling one relaxation. */
struct RelaxationSettings
{
    /** @brief Timestep for the dynamics, in seconds. */
    double dt;

    /** @brief Translational damping, in mass over time. */
    double damping;

    /** @brief Rotational damping, in inertia over time. */
    double rotational_damping;

    /** @brief Speed below which the rod counts as quiet, in mm/s. */
    double settle_speed;

    /** @brief How long the rod must stay quiet, in seconds. */
    double settle_time;

    /** @brief Cap on the relaxation, in seconds. */
    double max_time;
};

/**
 * @brief Relaxes the rod toward mechanical equilibrium.
 *
 * Builds a fresh simulation graph over the shared body, runs the dynamics until
 * the rod stops moving, and discards the graph. Rebuilding each growth step is
 * what lets the adhered node set change as material matures, and it also avoids
 * any question of whether a finalized graph still refers to a rod that growth
 * has since rebuilt. A @c Solver is single use, so one is made per call.
 *
 * Stopping is decided by @c SettledWhenQuiet watching
 * @c max_material_point_speed, which is the measure the library recommends for
 * exactly this question: it is a speed, so one threshold means the same thing
 * for every body, and it counts spin, which a nodal speed misses.
 *
 * This stands in for SI Appendix 3B, which watches the axial elastic strain
 * instead. Speed is the better measure here: a root's motion during relaxation
 * is bending rather than stretching, and a rod is far stiffer along its length
 * than across it, so axial strain reads almost nothing for the motion that
 * matters.
 *
 * @param body The shared body.
 * @param name Name to register the body under.
 * @param configure Callback given the graph and the body name, which adds the
 *        constraints, contacts and any other bodies the scenario needs. Called
 *        before the graph is finalized.
 * @param settings Timestep, damping and stopping parameters.
 *
 * @return What the relaxation did, including whether it actually settled.
 */
template<typename ConfigureType>
[[nodiscard]] RelaxationResult relax(
    const BodyVariantPtr& body,
    const std::string& name,
    ConfigureType&& configure,
    const RelaxationSettings& settings
)
{
    // The graph announces every body, constraint and damper as it is added.
    // Once per growth step that is thousands of lines saying the same thing, so
    // the library is quietened for the duration and restored afterwards.
    const auto previous_level = spdlog::get_level();
    spdlog::set_level(spdlog::level::err);

    cosserat::simulation::SimulationGraph sim;
    sim.add_body(name, cosserat::physics::BodyVariantWrapper(body));
    configure(sim, name);
    sim.dampen(
        name,
        cosserat::physics::PhysicalAnalyticalDamper(
            settings.damping, settings.rotational_damping, settings.dt
        )
    );
    sim.finalize();

    auto measure = [](cosserat::simulation::SimulationGraph& graph)
    {
        return cosserat::physics::max_material_point_speed(graph);
    };
    cosserat::simulation::SettledWhenQuiet criterion(
        measure, settings.settle_speed, settings.settle_time, settings.max_time
    );

    // Relaxation time is fictitious: it is the fast timescale the quasi-static
    // scheme assumes has already settled, so it is measured from zero every
    // growth step rather than continuing the growth clock.
    SolverType solver(settings.dt);
    const double elapsed = solver.full_solve(sim, criterion, 0.0);

    spdlog::set_level(previous_level);
    return RelaxationResult{
        criterion.settled(), criterion.last_measured(), elapsed
    };
}

/**
 * @brief Pins the base of the rod where it currently sits.
 *
 * Every scenario here anchors the root at its base, as the paper does; without
 * it the organ would translate freely under its own differential growth.
 *
 * @param body The shared body.
 * @return A constraint clamping node zero and element zero.
 */
[[nodiscard]] inline cosserat::physics::OneEndFixedBoundaryCondition clamp_base(
    const BodyVariantPtr& body
)
{
    const CosseratRod& rod = const_rod_of(body);
    return cosserat::physics::OneEndFixedBoundaryCondition(
        rod.positions().row(0).transpose(), rod.frames()[0]
    );
}

/**
 * @brief Angle of the apex tangent against a reference direction.
 *
 * The paper tracks the organ through the tip angle @f$ \theta^{tip} @f$, so the
 * examples report it as they run.
 *
 * @param body The shared body.
 * @param reference Unit vector to measure against.
 * @return The angle in radians, in [0, pi].
 */
[[nodiscard]] inline double tip_angle(
    const BodyVariantPtr& body, const Eigen::Vector3d& reference
)
{
    const CosseratRod& rod = const_rod_of(body);
    const Eigen::Vector3d tangent =
        rod.tangents().row(rod.num_elements() - 1).transpose();
    return std::acos(std::clamp(tangent.dot(reference), -1.0, 1.0));
}

// ---------------------------------------------------------------------------
// Checkpointing
// ---------------------------------------------------------------------------

/**
 * @brief Everything needed to resume a run.
 *
 * A rod is not fully described by what @c CosseratRod::write emits, which is
 * only what an animation needs. Resuming also needs the rest configuration,
 * which is what growth has been accumulating, and the motion, so that a step
 * resumed mid-relaxation does not start from a jolt.
 */
struct Checkpoint
{
    /** @brief The restored body. */
    BodyVariantPtr body;

    /** @brief Growth step the checkpoint was taken after. */
    std::int64_t step;

    /** @brief Growth time the checkpoint was taken at. */
    double time;
};

namespace detail {

/**
 * @brief Reads one matrix written by @c utils::write_matrix.
 *
 * The format is a sidecar of metadata beside raw column-major doubles, so
 * reading it back needs only the shape.
 *
 * @param stem Path without an extension.
 * @return Rows, columns, batches and the raw values.
 */
[[nodiscard]] inline std::tuple<Eigen::Index, Eigen::Index, Eigen::Index, std::vector<double>>
read_blocks(const std::filesystem::path& stem)
{
    const std::filesystem::path metadata_path = stem.string() + ".md.json";
    const std::filesystem::path binary_path = stem.string() + ".bin";
    nice_assert(
        std::filesystem::exists(metadata_path),
        "Checkpoint is missing " + metadata_path.string()
    );

    std::ifstream metadata_file(metadata_path);
    nlohmann::json metadata;
    metadata_file >> metadata;
    nice_assert(
        metadata.at("scalar_type").get<std::string>() == "double",
        "Only double checkpoints can be read"
    );
    nice_assert(
        metadata.at("storage_order").get<std::string>() == "column_major",
        "Only column major checkpoints can be read"
    );

    const auto rows = metadata.at("rows").get<Eigen::Index>();
    const auto cols = metadata.at("cols").get<Eigen::Index>();
    const auto batches = metadata.at("batches").get<Eigen::Index>();
    const auto count = static_cast<std::size_t>(rows * cols * batches);

    std::vector<double> values(count);
    std::ifstream binary_file(binary_path, std::ios::binary);
    nice_assert(
        binary_file.good(), "Could not open " + binary_path.string()
    );
    binary_file.read(
        reinterpret_cast<char*>(values.data()),
        static_cast<std::streamsize>(count * sizeof(double))
    );
    nice_assert(
        binary_file.gcount()
            == static_cast<std::streamsize>(count * sizeof(double)),
        "Checkpoint file " + binary_path.string() + " is shorter than its metadata claims"
    );
    return {rows, cols, batches, std::move(values)};
}

/** @brief Reads a single matrix, failing if the file holds a batch. */
[[nodiscard]] inline Eigen::MatrixXd read_matrix(const std::filesystem::path& stem)
{
    const auto [rows, cols, batches, values] = read_blocks(stem);
    nice_assert(batches == 1, "Expected a single matrix in " + stem.string());
    Eigen::MatrixXd matrix(rows, cols);
    std::copy(values.begin(), values.end(), matrix.data());
    return matrix;
}

/** @brief Reads a batch of 3 by 3 matrices, as frames are written. */
[[nodiscard]] inline Matrix3DStack read_frames(const std::filesystem::path& stem)
{
    const auto [rows, cols, batches, values] = read_blocks(stem);
    nice_assert(rows == 3 and cols == 3, "Expected 3 by 3 frames in " + stem.string());
    Matrix3DStack frames;
    frames.reserve(static_cast<std::size_t>(batches));
    for (Eigen::Index batch = 0; batch < batches; ++batch)
    {
        Eigen::Matrix3d frame;
        std::copy(
            values.begin() + (batch * 9), values.begin() + ((batch + 1) * 9),
            frame.data()
        );
        frames.push_back(frame);
    }
    return frames;
}

} // End namespace detail

/**
 * @brief Writes everything needed to resume, into one directory.
 *
 * Uses the same binary and sidecar format the diagnostics write, so a
 * checkpoint is also readable by @c cosserat_python_tools if it is ever useful
 * to look at one directly.
 *
 * @param directory Directory to write into; created if absent.
 * @param body The shared body.
 * @param step Growth step just completed.
 * @param time Growth time just completed.
 */
inline void save_checkpoint(
    const std::filesystem::path& directory,
    const BodyVariantPtr& body,
    const std::int64_t step,
    const double time
)
{
    std::filesystem::create_directories(directory);
    const CosseratRod& rod = const_rod_of(body);

    cosserat::utils::write_matrix(directory / "positions", rod.positions());
    cosserat::utils::write_matrix(directory / "frames", rod.frames());
    cosserat::utils::write_matrix(directory / "radii", rod.radii());
    cosserat::utils::write_matrix(directory / "rest_sigmas", rod.rest_sigmas());
    cosserat::utils::write_matrix(directory / "rest_kappas", rod.rest_kappas());
    cosserat::utils::write_matrix(directory / "rest_lengths", rod.rest_lengths());
    cosserat::utils::write_matrix(directory / "densities", rod.densities());
    cosserat::utils::write_matrix(directory / "velocities", rod.velocities());
    cosserat::utils::write_matrix(
        directory / "angular_velocities", rod.angular_velocities()
    );

    // Written last, so a checkpoint interrupted midway has no state file and is
    // rejected on load rather than half restored.
    nlohmann::json state;
    state["step"] = step;
    state["time"] = time;
    state["num_elements"] = rod.num_elements();
    std::ofstream state_file(directory / "state.json");
    state_file << state.dump(4) << std::endl;
}

/**
 * @brief Restores a body from a checkpoint directory.
 *
 * The rod is rebuilt through the same constructor @c GrowingRod uses for its
 * own rebuilds, so a restored rod is indistinguishable from one that grew there
 * in a single run. Velocities are restored afterwards, since construction
 * zeroes them.
 *
 * @param directory Directory written by @ref save_checkpoint.
 * @param youngs_modulus Young's modulus to rebuild the stiffnesses from. Not
 *        stored in the checkpoint because it is a property of the run rather
 *        than of the state, and is already a command line option.
 * @return The restored body along with the step and time to resume from.
 */
[[nodiscard]] inline Checkpoint load_checkpoint(
    const std::filesystem::path& directory, const double youngs_modulus
)
{
    nice_assert(
        std::filesystem::exists(directory / "state.json"),
        "No state.json in " + directory.string()
        + "; the checkpoint is absent or was interrupted while being written"
    );
    std::ifstream state_file(directory / "state.json");
    nlohmann::json state;
    state_file >> state;

    const Eigen::MatrixXd positions = detail::read_matrix(directory / "positions");
    const Eigen::MatrixXd radii = detail::read_matrix(directory / "radii");
    const Eigen::MatrixXd rest_sigmas = detail::read_matrix(directory / "rest_sigmas");
    const Eigen::MatrixXd rest_kappas = detail::read_matrix(directory / "rest_kappas");
    const Eigen::MatrixXd rest_lengths = detail::read_matrix(directory / "rest_lengths");
    const Eigen::MatrixXd densities = detail::read_matrix(directory / "densities");
    const Eigen::MatrixXd velocities = detail::read_matrix(directory / "velocities");
    const Eigen::MatrixXd angular_velocities =
        detail::read_matrix(directory / "angular_velocities");

    auto body = std::make_shared<BodyVariant>(CosseratRod(
        Vector3DStack(positions),
        detail::read_frames(directory / "frames"),
        Vector3DStack(rest_sigmas),
        Eigen::VectorXd(densities.col(0)),
        Eigen::VectorXd(radii.col(0)),
        Eigen::VectorXd(rest_lengths.col(0)),
        Vector3DStack(rest_kappas),
        true /* respect_radii, matching make_root */,
        youngs_modulus
    ));

    CosseratRod& rod = std::get<CosseratRod>(*body);
    rod.mutable_velocities() = Vector3DStack(velocities);
    rod.mutable_angular_velocities() = Vector3DStack(angular_velocities);

    nice_assert(
        rod.num_elements() == state.at("num_elements").get<std::int64_t>(),
        "Checkpoint element count disagrees with its own state file"
    );
    return Checkpoint{
        body, state.at("step").get<std::int64_t>(), state.at("time").get<double>()
    };
}

/** @brief Adds the options every example shares. */
inline void add_common_options(cxxopts::Options& options)
{
    options.add_options()
    (
        "radius",
        "Organ radius R, in mm",
        cxxopts::value<double>()->default_value(std::to_string(default_radius))
    )
    (
        "growth_zone",
        "Growth zone length L_gz, in mm",
        cxxopts::value<double>()->default_value(std::to_string(default_growth_zone))
    )
    (
        "initial_length",
        "Initial organ length L_0, in mm",
        cxxopts::value<double>()->default_value(std::to_string(default_initial_length))
    )
    (
        "growth_rate",
        "Relative growth rate in the growth zone, per second",
        cxxopts::value<double>()->default_value(std::to_string(default_growth_rate))
    )
    (
        "youngs_modulus",
        "Young's modulus, in mm-g-s units (numerically equal to pascals)",
        cxxopts::value<double>()->default_value(std::to_string(default_youngs_modulus))
    )
    (
        "density",
        "Mass density, in g/mm^3",
        cxxopts::value<double>()->default_value(std::to_string(default_density))
    )
    (
        "gravitropic_gain",
        "Gravitropic gain beta",
        cxxopts::value<double>()->default_value(std::to_string(default_gravitropic_gain))
    )
    (
        "proprioceptive_gain",
        "Proprioceptive gain gamma, dimensionless as in PNAS Table 1",
        cxxopts::value<double>()->default_value(
            std::to_string(default_proprioceptive_gain))
    )
    (
        "growth_dt",
        "Growth timestep, in seconds",
        cxxopts::value<double>()->default_value(std::to_string(default_growth_step))
    )
    (
        "growth_steps",
        "Number of growth steps to take; the paper runs 1500 to 3000",
        cxxopts::value<int>()->default_value("3000")
    )
    (
        "relaxation_dt",
        "Timestep for the elastic relaxation, in seconds",
        cxxopts::value<double>()->default_value("1e-7")
    )
    (
        "damping_constant",
        "Translational damping during relaxation, in mass over time",
        cxxopts::value<double>()->default_value(std::to_string(default_damping))
    )
    (
        "rotational_damping",
        "Rotational damping during relaxation, in inertia over time",
        cxxopts::value<double>()->default_value(
            std::to_string(default_rotational_damping))
    )
    (
        "settle_speed",
        "Material point speed below which the rod counts as settled, in mm/s",
        cxxopts::value<double>()->default_value(std::to_string(default_settle_speed))
    )
    (
        "settle_time",
        "How long the rod must stay quiet before relaxation stops, in seconds",
        cxxopts::value<double>()->default_value(std::to_string(default_settle_time))
    )
    (
        "max_relaxation_time",
        "Cap on one relaxation, in seconds",
        cxxopts::value<double>()->default_value(
            std::to_string(default_max_relaxation_time))
    )
    (
        "checkpoint_path",
        "Directory to write the resume checkpoint into; empty disables it",
        cxxopts::value<std::string>()->default_value("")
    )
    (
        "checkpoint_steps",
        "Growth steps between checkpoints",
        cxxopts::value<int>()->default_value("50")
    )
    (
        "resume",
        "Resume from the checkpoint at --checkpoint_path instead of starting fresh",
        cxxopts::value<bool>()->default_value("false")
    )
    (
        "max_rest_length",
        "Element rest length above which an element is split, in mm",
        cxxopts::value<double>()->default_value(std::to_string(default_max_rest_length))
    )
    (
        "no_remesh",
        "Disable remeshing, letting elements grow without bound",
        cxxopts::value<bool>()->default_value("false")
    )
    (
        "s,diagnostic_steps",
        "Growth steps between animation frames",
        cxxopts::value<int>()->default_value("1")
    )
    (
        "log_level",
        "Logging level (lower case), e.g. debug, info, error",
        cxxopts::value<std::string>()->default_value("info")
    )
    (
        "log_directory",
        "Logging directory - only specify if you want logs saved as .log files",
        cxxopts::value<std::string>()->default_value("")
    )
    (
        "log_name",
        "Name of logging file - only specify if log_directory is specified",
        cxxopts::value<std::string>()->default_value("")
    )
    ("h,help", "Show command line argument options");
}


/** @brief Reads the relaxation settings from the parsed arguments. */
[[nodiscard]] inline RelaxationSettings relaxation_settings(
    const cxxopts::ParseResult& parsed
)
{
    return RelaxationSettings{
        parsed["relaxation_dt"].as<double>(),
        parsed["damping_constant"].as<double>(),
        parsed["rotational_damping"].as<double>(),
        parsed["settle_speed"].as<double>(),
        parsed["settle_time"].as<double>(),
        parsed["max_relaxation_time"].as<double>()
    };
}

/** @brief Sets up logging from the parsed arguments. */
inline void setup_logging_from(const cxxopts::ParseResult& parsed)
{
    const auto directory = parsed["log_directory"].as<std::string>();
    const auto name = parsed["log_name"].as<std::string>();
    const auto level = parsed["log_level"].as<std::string>();
    if (directory.empty())
    {
        cosserat::simulation::setup_logging(level);
        return;
    }
    if (name.empty()) cosserat::simulation::setup_logging(level, directory);
    else cosserat::simulation::setup_logging(level, directory, name);
}

/**
 * @brief Tracks how the relaxations across a run are going.
 *
 * A run where most steps hit the relaxation cap has quietly stopped being
 * quasi-static, and the shapes it produces are not the paper's. Counting is
 * cheap and turns that from something to notice into something reported.
 */
class RelaxationReport
{
private: // Members
    std::int64_t m_total;
    std::int64_t m_settled;
    double m_worst_residual;

public: // Methods
    /** @brief Builds an empty report. */
    RelaxationReport() : m_total(0), m_settled(0), m_worst_residual(0.0) {}

    /** @brief Records one relaxation. */
    void record(const RelaxationResult& result)
    {
        ++m_total;
        if (result.settled) ++m_settled;
        m_worst_residual = std::max(m_worst_residual, result.residual_speed);
    }

    /** @brief Logs the summary, warning if too many steps failed to settle. */
    void log() const
    {
        if (m_total == 0) return;
        const double fraction =
            static_cast<double>(m_settled) / static_cast<double>(m_total);
        spdlog::info(
            "Relaxation: {} of {} growth steps settled ({:.1f} percent), "
            "worst residual speed {:.4f} mm/s",
            m_settled, m_total, 100.0 * fraction, m_worst_residual
        );
        if (fraction < 0.9)
        {
            spdlog::warn(
                "More than a tenth of the growth steps hit the relaxation cap. "
                "The quasi-static assumption is being strained: raise "
                "--max_relaxation_time, or raise --settle_speed if the residual "
                "above is acceptable."
            );
        }
    }
};

} // End namespace pnas
