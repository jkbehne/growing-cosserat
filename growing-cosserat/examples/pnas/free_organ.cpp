/**
 * @file free_organ.cpp
 * @brief A gravitropic root growing with nothing to push against.
 *
 * The simplest of the PNAS scenarios and the one that exercises the growth
 * model on its own: no substrate, no contact, just an organ tilted away from
 * gravity that grows its way back toward it. This is the "free organ" the paper
 * compares its waving roots against, the pink curve in Fig. 2C.
 *
 * @section free_organ_physics What it should do
 *
 * With gravitropism and proprioception acting together the tip angle behaves
 * like a damped oscillator. It swings toward gravity, overshoots, and settles.
 * The paper characterises this by the gravitropic turning time @f$ T_0 @f$, the
 * time to the first maximum of @f$ \theta^{tip} @f$, and predicts
 *
 * @f[ \dot{\varepsilon}_g T_0 \sim \frac{\pi}{2}
 *     \left(\frac{L_{gz}\beta}{R}\right)^{-3/5} @f]
 *
 * for local sensing (Eq. 7), with a maximal intrinsic curvature
 * @f$ \max\kappa^0_f \sim T_0 \dot{\varepsilon}_g \beta \sin\alpha / R @f$
 * (Eq. 8). The example prints the tip angle as it goes and reports the first
 * maximum it sees, so the two can be compared directly.
 *
 * Note @f$ T_0 @f$ is a growth timescale, so it is reached after
 * @f$ T_0 / \Delta t @f$ growth steps. At the defaults that is a few tens of
 * steps, well within a short run.
 *
 * @section free_organ_setup The setup
 *
 * The root starts horizontal, along @c +x, with gravity along @c -z, which is
 * the paper's initial tilt of 90 degrees from gravity. Its base is clamped.
 * Nothing else acts on it: gravitational loading is deliberately absent, since
 * gravity here is a stimulus the organ senses rather than a force pulling on
 * it, and the paper's own free organ is weightless.
 *
 * @section free_organ_running Running it
 *
 * @verbatim
 *   ./pnas_free_organ
 *   ./pnas_free_organ --gravitropic_gain 0.5 --growth_steps 400
 *   ./pnas_free_organ --proprioceptive_gain 0.0   # undamped, keeps swinging
 *   ./pnas_free_organ --help
 * @endverbatim
 */

#include <cstdlib>
#include <iostream>

#include <spdlog/spdlog.h>

#include <cosserat/simulation/logging.hpp>

#include "pnas_common.hpp"

using namespace pnas;
using growing_cosserat::rods::ConstantAttractor;
using growing_cosserat::rods::DifferentialGrowth;
using growing_cosserat::rods::GrowingRod;
using growing_cosserat::rods::make_delta_manager;
using growing_cosserat::rods::Proprioception;

namespace {

using ParseReturnType = std::pair<cxxopts::ParseResult, cxxopts::Options>;

/** @brief Declares the command line options and parses the arguments. */
ParseReturnType parse_arguments(int argc, char* argv[])
{
    cxxopts::Options options(
        "pnas.free_organ", "A freely growing gravitropic organ"
    );
    add_common_options(options);
    options.add_options()
    (
        "d,diagnostic_base_path",
        "Directory to write animation frames beneath",
        cxxopts::value<std::string>()->default_value(
            "/tmp/cosserat_logs/pnas/free_organ")
    );
    return std::make_pair(options.parse(argc, argv), options);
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
    const auto frame_skip = parsed["diagnostic_steps"].as<int>();

    nice_assert(growth_steps > 0, "growth_steps must be positive");
    nice_assert(checkpoint_steps > 0, "checkpoint_steps must be at least one");
    nice_assert(
        not resume or not checkpoint_path.empty(),
        "--resume needs a --checkpoint_path to resume from"
    );
    nice_assert(frame_skip > 0, "diagnostic_steps must be at least one");

    // The initial discretisation is R/4, as in SI Appendix 3A.
    const auto num_elements = static_cast<std::int64_t>(
        std::llround(initial_length / (0.25 * radius))
    );

    // Horizontal, so the stimulus is at 90 degrees to the organ and the
    // gravitropic response is at its strongest.
    const Eigen::Vector3d direction{1.0, 0.0, 0.0};
    const Eigen::Vector3d normal{0.0, 0.0, 1.0};
    const Eigen::Vector3d gravity{0.0, 0.0, -1.0};

    // A resumed run restores the rod that was saved; a fresh one builds it.
    std::int64_t first_step = 0;
    double resume_time = 0.0;
    BodyVariantPtr body;
    if (resume)
    {
        const Checkpoint checkpoint =
            load_checkpoint(std::filesystem::path(checkpoint_path), youngs_modulus);
        body = checkpoint.body;
        first_step = checkpoint.step + 1;
        resume_time = checkpoint.time + growth_dt;
        spdlog::info(
            "Resumed from {} at growth step {}, t = {} s, {} elements",
            checkpoint_path, checkpoint.step, checkpoint.time,
            const_rod_of(body).num_elements()
        );
    }
    else
    {
        body = make_root(
            num_elements, Eigen::Vector3d::Zero(), direction, normal,
            initial_length, radius, density, youngs_modulus
        );
    }
    const std::string name = "root";

    DifferentialGrowth mechanisms;
    mechanisms.constant_attractor = ConstantAttractor{gravity, beta};
    mechanisms.proprioception =
        Proprioception{proprioception_gain(gamma, radius)};

    GrowthFrameWriter writer(
        std::filesystem::path(parsed["diagnostic_base_path"].as<std::string>()),
        name,
        static_cast<std::uint64_t>(frame_skip)
    );

    auto rate = [growth_rate](double) {return growth_rate;};
    GrowingRod<decltype(rate)> organ(
        body, growth_zone, rate, make_delta_manager(mechanisms),
        nullptr /* radii manager: the radius is held */,
        nullptr /* twist manager: no cell file rotation here */,
        nullptr /* pre-growth callback */,
        std::ref(writer)
    );

    spdlog::info(
        "Free organ: {} elements, beta {}, gamma {}, {} growth steps of {} s",
        num_elements, beta, gamma, growth_steps, growth_dt
    );
    spdlog::info(
        "Predicted turning time T0 ~ {} s ({} growth steps)",
        (std::numbers::pi / (2.0 * growth_rate))
            * std::pow(growth_zone * beta / radius, -3.0 / 5.0),
        (std::numbers::pi / (2.0 * growth_rate * growth_dt))
            * std::pow(growth_zone * beta / radius, -3.0 / 5.0)
    );

    // The tip starts perpendicular to gravity, so the angle to gravity begins
    // at pi/2 and falls as the organ turns downward.
    double previous_angle = tip_angle(body, gravity);
    double best_angle = previous_angle;
    std::int64_t best_step = 0;
    bool reported = false;

    RelaxationReport report;
    for (std::int64_t step = first_step; step < growth_steps; ++step)
    {
        const double time = static_cast<double>(step) * growth_dt;
        static_cast<void>(resume_time);
        writer.advance(time, static_cast<std::uint64_t>(step));
        organ.update(time, growth_dt, youngs_modulus);
        if (not no_remesh)
        {
            static_cast<void>(organ.remesh(max_rest_length, youngs_modulus));
        }

        report.record(relax(
            body, name,
            [&](cosserat::simulation::SimulationGraph& sim, const std::string& body_name)
            {
                sim.add_constraint(body_name, clamp_base(body));
            },
            settings
        ));

        if (not checkpoint_path.empty() and (step % checkpoint_steps) == 0)
        {
            save_checkpoint(
                std::filesystem::path(checkpoint_path), body, step, time
            );
        }

        const double angle = tip_angle(body, gravity);
        if (angle < best_angle)
        {
            best_angle = angle;
            best_step = step;
        }
        // The first minimum of the angle to gravity is the first maximum of the
        // tip angle the paper plots, which is what defines T0.
        else if (not reported and step > 0 and angle > previous_angle)
        {
            spdlog::info(
                "First turning point at growth step {}, t = {} s, "
                "closest approach to gravity {} degrees",
                best_step, static_cast<double>(best_step) * growth_dt,
                best_angle * 180.0 / std::numbers::pi
            );
            reported = true;
        }
        previous_angle = angle;

        if (step % 10 == 0)
        {
            spdlog::info(
                "step {:5d}  t {:9.1f} s  length {:6.3f} mm  elements {:4d}  "
                "tip angle to gravity {:6.2f} deg",
                step, time, const_rod_of(body).rest_lengths().sum(),
                const_rod_of(body).num_elements(),
                angle * 180.0 / std::numbers::pi
            );
        }
    }

    if (not reported)
    {
        spdlog::info(
            "No turning point reached in {} steps; closest approach was {} "
            "degrees at step {}. Try more growth steps.",
            growth_steps, best_angle * 180.0 / std::numbers::pi, best_step
        );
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
    spdlog::info(
        "Finished: length {} mm from {} mm",
        const_rod_of(body).rest_lengths().sum(), initial_length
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
