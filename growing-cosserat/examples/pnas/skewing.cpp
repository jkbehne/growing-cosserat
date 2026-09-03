/**
 * @file skewing.cpp
 * @brief A twisting root skewing on an inclined substrate, reproducing Fig. 4A.
 *
 * The same inclined plate as @c waving_coiling.cpp, with one thing added: the
 * material frame twists as it grows, the intrinsic twist of Eq. 20 that stands
 * in for the rotating cell files seen in skewing mutants (Fig. 4B). The waving
 * pattern then acquires a systematic lean, the skewing angle, and as the twist
 * rate rises the waving washes out altogether.
 *
 * The paper organises this by @f$ \omega T_0 @f$, the ratio of the apex
 * twisting rate @f$ \omega = \tau\dot{\varepsilon}_g L_{gz} @f$ (Eq. 5) to
 * the gravitropic turning time. At @f$ \omega T_0 \ll 1 @f$ the twist merely
 * perturbs the waving and @f$ \sin\langle\theta\rangle \approx \omega T_0
 * \tan\alpha @f$ (Eq. 14); at @f$ \omega T_0 \gg 1 @f$ it dominates and
 * @f$ \sin\langle\theta\rangle \approx \tan\alpha @f$ (Eq. 15).
 *
 * Table 1 gives @f$ R\tau @f$ from 0 to 0.8, so @c --r_tau is specified that
 * way and converted to @f$ \tau @f$ here.
 *
 * Note this example needs no elastic instability to break symmetry: the twist
 * does it directly and smoothly, which is why Fig. 4D-F shows no sharp jump
 * where Fig. 2C-E does.
 *
 * @section waving_geometry Geometry
 *
 * The substrate is kept horizontal and gravity is tilted instead, which is the
 * same problem in a rotated frame and is how SI Appendix 6 sets it up. The
 * plate is the plane @f$ z = 0 @f$ and
 * @f$ \hat{g} = -\cos\alpha\,\hat{y} - \sin\alpha\,\hat{z} @f$, so the tilt
 * @p alpha is measured from the vertical exactly as in the paper. Tilting the
 * mesh instead would mean building a rotated box and pinning it, for no gain.
 *
 * @verbatim
 *      z
 *      ^          g = -cos(a) y - sin(a) z
 *      |         /
 *      |        v
 *      |   root lying on the plate, growing along -y
 *      +==========================================> y
 *          substrate, top face at z = 0
 * @endverbatim
 *
 * The root starts lying on the plate, pointing downhill along @c -y, so the
 * in-plane part of the stimulus is already satisfied and the out-of-plane part
 * presses the tip into the plate. That is the state Fig. 2B labels (i): bending
 * energy accumulates until it becomes cheaper to twist than to bend, symmetry
 * breaks, and the waving cycle begins.
 *
 * @section waving_substrate The two substrate effects
 *
 * - **Contact.** The plate pushes back on anything penetrating it. The paper
 *   uses a normal restoring spring with dissipative damping. Here that is a
 *   @c RodMeshContact against a box mesh, since @c Plane is not a
 *   @c BodyVariant and so cannot be registered with the simulation graph.
 * - **Adhesion.** Material that leaves the growth zone is fixed in place by
 *   root hairs and lignification, so only the growth zone is free to move. That
 *   is a @c GeneralConstraint pinning every matured node at wherever it
 *   currently sits. It is rebuilt each growth step because the set of matured
 *   nodes grows, which is the reason the simulation graph is rebuilt rather
 *   than reused. Only positions are pinned, leaving the mature zone free to
 *   twist about its own axis as the paper describes.
 *
 * @section waving_running Running it
 *
 * @verbatim
 *   ./pnas_skewing --r_tau 0.0     # no twist, reduces to waving_coiling
 *   ./pnas_skewing --r_tau 0.3     # skewed waving
 *   ./pnas_skewing --r_tau 0.8     # twist dominated, waving washed out
 *   ./pnas_skewing --help
 * @endverbatim
 */

#include <cstdlib>
#include <iostream>

#include <spdlog/spdlog.h>

#include <cosserat/math/triangle_mesh_field.hpp>
#include <cosserat/physics/contacts.hpp>
#include <cosserat/physics/mesh_body.hpp>
#include <cosserat/simulation/logging.hpp>

#include "pnas_common.hpp"

using namespace pnas;
using cosserat::physics::GeneralConstraint;
using cosserat::physics::MeshBody;
using cosserat::physics::RodMeshContact;
using growing_cosserat::rods::ConstantAttractor;
using growing_cosserat::rods::DifferentialGrowth;
using growing_cosserat::rods::GrowingRod;
using growing_cosserat::rods::make_delta_manager;
using growing_cosserat::rods::Proprioception;

namespace {

using ParseReturnType = std::pair<cxxopts::ParseResult, cxxopts::Options>;

/** @brief Substrate contact stiffness, the paper's 100 kg/s^2 in mm-g-s. */
constexpr double default_contact_stiffness = 1.0e5;

/** @brief Substrate contact damping, the paper's 0.01 kg/s in mm-g-s. */
constexpr double default_contact_damping = 10.0;

/** @brief Half width of the substrate slab, in mm. */
constexpr double default_plate_half_width = 40.0;

/** @brief Half thickness of the substrate slab, in mm. */
constexpr double default_plate_half_thickness = 1.0;

/**
 * @brief Pins a rigid body exactly where it currently sits.
 *
 * A rigid body has one node and one element, so both index lists hold only
 * zero. Holds the plate still, since nothing else would.
 *
 * @param mesh The body to hold still.
 * @return A constraint fixing its current position and orientation.
 */
[[nodiscard]] cosserat::physics::FixedConstraint pin_in_place(
    const cosserat::physics::RigidBody& mesh
)
{
    return cosserat::physics::FixedConstraint(
        std::vector<std::int64_t>{0}, mesh.positions(),
        std::vector<std::int64_t>{0}, mesh.frames()
    );
}

/** @brief Declares the command line options and parses the arguments. */
ParseReturnType parse_arguments(int argc, char* argv[])
{
    cxxopts::Options options(
        "pnas.skewing", "A twisting gravitropic root skewing on an inclined plate"
    );
    add_common_options(options);
    options.add_options()
    (
        "a,tilt_degrees",
        "Substrate tilt alpha from the vertical, in degrees",
        cxxopts::value<double>()->default_value("40.0")
    )
    (
        "contact_stiffness",
        "Substrate contact spring constant",
        cxxopts::value<double>()->default_value(
            std::to_string(default_contact_stiffness))
    )
    (
        "contact_damping",
        "Substrate contact damping constant",
        cxxopts::value<double>()->default_value(
            std::to_string(default_contact_damping))
    )
    (
        "contact_friction",
        "Substrate friction coefficient; the paper assumes a frictionless plate",
        cxxopts::value<double>()->default_value("0.0")
    )
    (
        "plate_half_width",
        "Half width of the substrate slab, in mm",
        cxxopts::value<double>()->default_value(
            std::to_string(default_plate_half_width))
    )
    (
        "no_adhesion",
        "Disable mature zone adhesion, leaving the whole organ free to move",
        cxxopts::value<bool>()->default_value("false")
    )
    (
        "r_tau",
        "Intrinsic twist as R*tau, dimensionless; PNAS Table 1 sweeps 0 to 0.8",
        cxxopts::value<double>()->default_value("0.3")
    )
    (
        "d,diagnostic_base_path",
        "Directory to write animation frames beneath",
        cxxopts::value<std::string>()->default_value(
            "/tmp/cosserat_logs/pnas/skewing")
    );
    return std::make_pair(options.parse(argc, argv), options);
}

/**
 * @brief Pins every node that has left the growth zone at its current position.
 *
 * Emulates the root hairs and lignification that fix the mature zone to the
 * plate. Positions only: no director index is given, so the mature zone keeps
 * its rotational freedom and can twist about its own axis, which is what
 * carries accumulated twist out of the growth zone in Fig. 2B.
 *
 * @param body The shared body.
 * @param growth_zone Length of the growth zone.
 * @return A constraint over the matured nodes, empty if none have matured.
 */
[[nodiscard]] GeneralConstraint adhere_mature_zone(
    const BodyVariantPtr& body, const double growth_zone
)
{
    const CosseratRod& rod = const_rod_of(body);
    const Eigen::VectorXd& rest_lengths = rod.rest_lengths();
    const Eigen::Index num_elements = rest_lengths.size();

    // Walk back from the tip accumulating rest arc-length. Node i + 1 closes
    // element i, so once the accumulation passes the growth zone every node
    // from there to the base has matured.
    double beyond = 0.0;
    Eigen::Index first_free_node = 0;
    for (Eigen::Index idx = num_elements - 1; idx >= 0; --idx)
    {
        beyond += rest_lengths(idx);
        if (beyond > growth_zone)
        {
            first_free_node = idx;
            break;
        }
    }

    std::vector<std::int64_t> indices;
    indices.reserve(static_cast<std::size_t>(first_free_node));
    for (Eigen::Index idx = 0; idx < first_free_node; ++idx)
    {
        indices.push_back(static_cast<std::int64_t>(idx));
    }

    Vector3DStack pinned(static_cast<Eigen::Index>(indices.size()), 3);
    for (std::size_t idx = 0; idx < indices.size(); ++idx)
    {
        pinned.row(static_cast<Eigen::Index>(idx)) =
            rod.positions().row(static_cast<Eigen::Index>(idx));
    }

    return GeneralConstraint(
        std::move(indices), std::move(pinned),
        {} /* no director indices: the mature zone may still twist */,
        {true, true, true} /* pinned in all three translational axes */,
        {false, false, false}
    );
}

/** @brief Builds the scenario and runs the growth loop. */
int run_simulation(
    const cxxopts::ParseResult& parsed, const cxxopts::Options& options
)
{
    if (parsed.count("help") != 0)
    {
        std::cout << options.help() << std::endl;
        return 0;
    }

    setup_logging_from(parsed);

    const auto radius = parsed["radius"].as<double>();
    const auto growth_zone = parsed["growth_zone"].as<double>();
    const auto initial_length = parsed["initial_length"].as<double>();
    const auto growth_rate = parsed["growth_rate"].as<double>();
    const auto youngs_modulus = parsed["youngs_modulus"].as<double>();
    const auto density = parsed["density"].as<double>();
    const auto beta = parsed["gravitropic_gain"].as<double>();
    const auto gamma = parsed["proprioceptive_gain"].as<double>();
    const auto growth_dt = parsed["growth_dt"].as<double>();
    const auto growth_steps = parsed["growth_steps"].as<int>();
    const auto checkpoint_path = parsed["checkpoint_path"].as<std::string>();
    const auto checkpoint_steps = parsed["checkpoint_steps"].as<int>();
    const auto resume = parsed["resume"].as<bool>();
    const RelaxationSettings settings = relaxation_settings(parsed);
    const auto max_rest_length = parsed["max_rest_length"].as<double>();
    const auto no_remesh = parsed["no_remesh"].as<bool>();
    const auto no_adhesion = parsed["no_adhesion"].as<bool>();
    const auto frame_skip = parsed["diagnostic_steps"].as<int>();
    const auto tilt_degrees = parsed["tilt_degrees"].as<double>();
    const auto contact_stiffness = parsed["contact_stiffness"].as<double>();
    const auto contact_damping = parsed["contact_damping"].as<double>();
    const auto contact_friction = parsed["contact_friction"].as<double>();
    const auto plate_half_width = parsed["plate_half_width"].as<double>();
    const auto r_tau = parsed["r_tau"].as<double>();

    nice_assert(growth_steps > 0, "growth_steps must be positive");
    nice_assert(checkpoint_steps > 0, "checkpoint_steps must be at least one");
    nice_assert(
        not resume or not checkpoint_path.empty(),
        "--resume needs a --checkpoint_path to resume from"
    );
    nice_assert(frame_skip > 0, "diagnostic_steps must be at least one");
    nice_assert(
        tilt_degrees >= 0.0 and tilt_degrees <= 90.0,
        "tilt_degrees runs from 0, a vertical plate, to 90, a horizontal one"
    );

    const double tilt = tilt_degrees * std::numbers::pi / 180.0;
    const Eigen::Vector3d gravity = tilted_gravity(tilt);

    const auto num_elements = static_cast<std::int64_t>(
        std::llround(initial_length / (0.25 * radius))
    );

    // Lying on the plate, one radius above its face, pointing downhill.
    const Eigen::Vector3d direction{0.0, -1.0, 0.0};
    const Eigen::Vector3d normal{0.0, 0.0, 1.0};
    const Eigen::Vector3d start{0.0, 0.0, radius};

    // A resumed run restores the rod that was saved; a fresh one builds it.
    std::int64_t first_step = 0;
    BodyVariantPtr body;
    if (resume)
    {
        const Checkpoint checkpoint =
            load_checkpoint(std::filesystem::path(checkpoint_path), youngs_modulus);
        body = checkpoint.body;
        first_step = checkpoint.step + 1;
        spdlog::info(
            "Resumed from {} at growth step {}, t = {} s, {} elements",
            checkpoint_path, checkpoint.step, checkpoint.time,
            const_rod_of(body).num_elements()
        );
    }
    else
    {
        body = make_root(
            num_elements, start, direction, normal,
            initial_length, radius, density, youngs_modulus
        );
    }
    const std::string root_name = "root";
    const std::string plate_name = "plate";

    // The plate, as a slab whose top face is exactly z = 0. The field margin
    // has to exceed the rod radius or a rod touching the face falls off the
    // edge of the signed distance field's domain.
    const double field_margin = 4.0 * radius;
    const BodyVariantPtr plate = std::make_shared<BodyVariant>(MeshBody(
        cosserat::math::make_box_mesh(
            Eigen::Vector3d(0.0, 0.0, -default_plate_half_thickness),
            Eigen::Vector3d(
                plate_half_width, plate_half_width, default_plate_half_thickness
            )
        ),
        density, field_margin, true
    ));

    DifferentialGrowth mechanisms;
    mechanisms.constant_attractor = ConstantAttractor{gravity, beta};
    mechanisms.proprioception =
        Proprioception{proprioception_gain(gamma, radius)};

    GrowthFrameWriter writer(
        std::filesystem::path(parsed["diagnostic_base_path"].as<std::string>()),
        root_name,
        static_cast<std::uint64_t>(frame_skip)
    );

    // Table 1 quotes the twist as the dimensionless R*tau, so recover tau.
    const double tau = r_tau / radius;
    auto twist = [tau](double) {return tau;};

    auto rate = [growth_rate](double) {return growth_rate;};
    GrowingRod<decltype(rate)> organ(
        body, growth_zone, rate, make_delta_manager(mechanisms),
        nullptr, twist, nullptr, std::ref(writer)
    );

    // Eq. 5 for the apex twisting rate, and Eq. 7 for the turning time it is
    // compared against; their product is what Fig. 4G is organised by.
    const double omega = tau * growth_rate * growth_zone;
    const double turning_time = (std::numbers::pi / (2.0 * growth_rate))
        * std::pow(growth_zone * beta / radius, -3.0 / 5.0);
    spdlog::info(
        "Skewing: tilt {} deg, R*tau {}, beta {}, gamma {}",
        tilt_degrees, r_tau, beta, gamma
    );
    spdlog::info(
        "omega {} rad/s, T0 {} s, omega*T0 = {}",
        omega, turning_time, omega * turning_time
    );
    spdlog::info(
        "{} growth steps of {} s; relaxation capped at {} s at dt {} s",
        growth_steps, growth_dt, settings.max_time, settings.dt
    );

    RelaxationReport report;
    for (std::int64_t step = first_step; step < growth_steps; ++step)
    {
        const double time = static_cast<double>(step) * growth_dt;
        writer.advance(time, static_cast<std::uint64_t>(step));
        organ.update(time, growth_dt, youngs_modulus);
        if (not no_remesh)
        {
            static_cast<void>(organ.remesh(max_rest_length, youngs_modulus));
        }

        report.record(relax(
            body, root_name,
            [&](cosserat::simulation::SimulationGraph& sim, const std::string& name)
            {
                sim.add_body(plate_name, cosserat::physics::BodyVariantWrapper(plate));
                sim.add_constraint(
                    plate_name, pin_in_place(std::get<MeshBody>(*plate))
                );
                sim.add_constraint(name, clamp_base(body));
                if (not no_adhesion)
                {
                    sim.add_constraint(name, adhere_mature_zone(body, growth_zone));
                }
                sim.add_contact(
                    name, plate_name,
                    RodMeshContact(
                        contact_stiffness, contact_damping,
                        settings.damping, contact_friction
                    )
                );
            },
            settings
        ));

        if (not checkpoint_path.empty() and (step % checkpoint_steps) == 0)
        {
            save_checkpoint(
                std::filesystem::path(checkpoint_path), body, step, time
            );
        }

        if (step % 10 == 0)
        {
            const CosseratRod& rod = const_rod_of(body);
            const Eigen::Vector3d tip =
                rod.positions().row(rod.positions().rows() - 1).transpose();
            spdlog::info(
                "step {:5d}  t {:9.1f} s  length {:7.3f} mm  elements {:4d}  "
                "tip ({:7.3f}, {:7.3f}, {:7.3f})",
                step, time, rod.rest_lengths().sum(), rod.num_elements(),
                tip.x(), tip.y(), tip.z()
            );
        }
    }

    report.log();
    if (not checkpoint_path.empty())
    {
        const std::int64_t last = growth_steps - 1;
        save_checkpoint(
            std::filesystem::path(checkpoint_path), body, last,
            static_cast<double>(last) * growth_dt
        );
    }
    const CosseratRod& rod = const_rod_of(body);
    spdlog::info(
        "Finished: length {} mm from {} mm, {} elements",
        rod.rest_lengths().sum(), initial_length, rod.num_elements()
    );
    return 0;
}

} // End anonymous namespace

/** @brief Entry point. */
int main(int argc, char* argv[])
{
    try
    {
        const auto parsed = parse_arguments(argc, argv);
        return run_simulation(parsed.first, parsed.second);
    }
    catch (const cxxopts::exceptions::exception& error)
    {
        std::cerr << "Could not parse the command line: " << error.what() << "\n"
                  << "Run with --help to see the available options." << std::endl;
        return EXIT_FAILURE;
    }
}
