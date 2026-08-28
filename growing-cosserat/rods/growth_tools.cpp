#include <growing-cosserat/rods/growth_tools.hpp>

#include <cmath>
#include <format>

namespace growing_cosserat::rods {

// ===========================================================================
// Sensitivity laws
// ===========================================================================

Eigen::Vector3d perpendicular_stimulus(
    const Eigen::Vector3d& stimulus, const Eigen::Vector3d& tangent
)
{
    nice_assert(
        std::abs(tangent.norm() - 1.0) < 1e-9,
        "perpendicular_stimulus: the tangent must be a unit vector"
    );
    return tangent.cross(stimulus.cross(tangent));
}

double weber_fechner_sensitivity(
    const double intensity, const double offset, const double slope,
    const double reference
)
{
    nice_assert(
        intensity > 0.0,
        std::format(
            "weber_fechner_sensitivity: intensity must be positive, got {}.", intensity
        )
    );
    nice_assert(
        reference > 0.0,
        std::format(
            "weber_fechner_sensitivity: reference must be positive, got {}.", reference
        )
    );
    return offset + (slope * std::log(intensity / reference));
}

double stevens_sensitivity(
    const double intensity, const double scale, const double exponent
)
{
    nice_assert(
        intensity >= 0.0,
        std::format(
            "stevens_sensitivity: intensity must not be negative, got {}.", intensity
        )
    );
    return scale * std::pow(intensity, exponent);
}

// ===========================================================================
// Growth mechanisms
// ===========================================================================

Eigen::Vector3d constant_attractor_delta(const ConstantAttractor& attractor)
{
    const double length = attractor.direction.norm();
    nice_assert(
        length > direction_tolerance,
        "constant_attractor_delta: the direction must not be degenerate"
    );
    return attractor.gain * (attractor.direction / length);
}

Eigen::Vector3d point_attractor_delta(
    const PointAttractor& attractor, const Eigen::Vector3d& position
)
{
    const Eigen::Vector3d offset = attractor.location - position;
    const double distance = offset.norm();
    nice_assert(
        distance > direction_tolerance,
        "point_attractor_delta: the organ coincides with the point source"
    );
    return attractor.gain * (offset / distance);
}

Eigen::Vector3d line_attractor_delta(
    const LineAttractor& attractor, const Eigen::Vector3d& position
)
{
    const double length = attractor.direction.norm();
    nice_assert(
        length > direction_tolerance,
        "line_attractor_delta: the line direction must not be degenerate"
    );
    const Eigen::Vector3d axis = attractor.direction / length;

    // Reject the axial part of the offset to get the shortest vector from the
    // line to the organ, Eq. 43. It points away from the line, so the radial
    // term is subtracted to pull the organ in.
    const Eigen::Vector3d offset = position - attractor.location;
    const Eigen::Vector3d radial = offset - (axis * offset.dot(axis));
    const double distance = radial.norm();
    nice_assert(
        distance > direction_tolerance,
        "line_attractor_delta: the organ lies on the line, so there is no radial direction"
    );

    return (attractor.axial_gain * axis) - (attractor.radial_gain * (radial / distance));
}

Eigen::Vector3d circumnutation_delta(
    const double gain, const std::pair<double, double>& phase,
    const Eigen::Matrix3d& bishop
)
{
    // The two cross-section directors of the Bishop frame, so the result is
    // orthogonal to the tangent by construction.
    return gain * (
        (phase.first * bishop.row(0).transpose())
        + (phase.second * bishop.row(1).transpose())
    );
}

Eigen::Vector3d proprioception_delta(
    const Proprioception& proprioception,
    const Eigen::Matrix3d& material_frame,
    const Eigen::Vector3d& kappa
)
{
    return -proprioception.gain * curvature_normal(material_frame, kappa);
}

// ===========================================================================
// Superposition
// ===========================================================================

DifferentialGrowthManager::DifferentialGrowthManager(DifferentialGrowth mechanisms)
    : m_mechanisms(std::move(mechanisms))
{
    nice_assert(
        not m_mechanisms.circumnutation.has_value()
            or m_mechanisms.circumnutation->phase != nullptr,
        "DifferentialGrowthManager: a circumnutation needs a phase function"
    );
}

Vector3DStack DifferentialGrowthManager::operator()(
    const CosseratRod& rod, const Eigen::Index num_updates, const double time
) const
{
    nice_assert(std::isfinite(time), "DifferentialGrowthManager: time must be finite");
    const Eigen::Index num_voronoi = rod.num_voronoi();
    nice_assert(
        num_updates > 0 and num_updates <= num_voronoi,
        "DifferentialGrowthManager: the update count must fit within the rod"
    );
    const Eigen::Index first = num_voronoi - num_updates;

    // The interior vertex frames and register angles are only built when a
    // mechanism needs them, since both walk the whole rod.
    const bool needs_frames =
        m_mechanisms.circumnutation.has_value()
        or m_mechanisms.proprioception.has_value();
    const Matrix3DStack frames =
        needs_frames ? interior_vertex_frames(rod) : Matrix3DStack{};
    const Eigen::VectorXd angles = m_mechanisms.circumnutation.has_value()
        ? register_angles(rod, m_mechanisms.circumnutation->base_register_angle)
        : Eigen::VectorXd{};

    // The oscillator phase depends on time alone, so it is evaluated once for
    // the whole organ rather than once per station.
    const std::pair<double, double> phase = m_mechanisms.circumnutation.has_value()
        ? m_mechanisms.circumnutation->phase(time)
        : std::pair<double, double>{0.0, 0.0};

    const Eigen::Vector3d constant_term = m_mechanisms.constant_attractor.has_value()
        ? constant_attractor_delta(*m_mechanisms.constant_attractor)
        : Eigen::Vector3d::Zero();

    Vector3DStack deltas(num_updates, 3);
    for (Eigen::Index idx = 0; idx < num_updates; ++idx)
    {
        const Eigen::Index voronoi = first + idx;
        // Voronoi region j sits at node j + 1, so the position is exact here
        // rather than interpolated.
        const Eigen::Vector3d position = rod.positions().row(voronoi + 1);

        Eigen::Vector3d delta = constant_term;

        if (m_mechanisms.point_attractor.has_value())
        {
            delta += point_attractor_delta(*m_mechanisms.point_attractor, position);
        }
        if (m_mechanisms.line_attractor.has_value())
        {
            delta += line_attractor_delta(*m_mechanisms.line_attractor, position);
        }
        if (m_mechanisms.circumnutation.has_value())
        {
            const Eigen::Matrix3d frame = bishop_frame(
                frames[static_cast<std::size_t>(voronoi)], angles(voronoi)
            );
            delta += circumnutation_delta(
                m_mechanisms.circumnutation->gain, phase, frame
            );
        }
        if (m_mechanisms.proprioception.has_value())
        {
            delta += proprioception_delta(
                *m_mechanisms.proprioception,
                frames[static_cast<std::size_t>(voronoi)],
                rod.kappas().row(voronoi).transpose()
            );
        }

        deltas.row(idx) = delta.transpose();
    }

    return deltas;
}

const DifferentialGrowth& DifferentialGrowthManager::mechanisms() const
{
    return m_mechanisms;
}

DeltaManager make_delta_manager(DifferentialGrowth mechanisms)
{
    return DifferentialGrowthManager(std::move(mechanisms));
}

} // End namespace growing_cosserat::rods
