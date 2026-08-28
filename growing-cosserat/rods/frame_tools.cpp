#include <growing-cosserat/rods/frame_tools.hpp>

#include <cmath>

namespace growing_cosserat::rods {

using cosserat::math::rotation_matrix;
using cosserat::math::rotation_tolerance;

Eigen::Matrix3d propagated_frame(
    const Eigen::Matrix3d& frame, const Eigen::Vector3d& kappa, const double arc
)
{
    if (kappa.norm() <= rotation_tolerance) return frame;
    return rotation_matrix(arc, kappa) * frame;
}

Matrix3DStack interior_vertex_frames(const CosseratRod& rod)
{
    const Matrix3DStack& frames = rod.frames();
    const Vector3DStack& rest_kappas = rod.rest_kappas();
    const Eigen::VectorXd& rest_lengths = rod.rest_lengths();
    const Eigen::Index num_voronoi = rod.num_voronoi();

    Matrix3DStack interior;
    interior.reserve(static_cast<std::size_t>(num_voronoi));
    for (Eigen::Index idx = 0; idx < num_voronoi; ++idx)
    {
        interior.push_back(propagated_frame(
            frames[static_cast<std::size_t>(idx)],
            rest_kappas.row(idx).transpose(),
            0.5 * rest_lengths(idx)
        ));
    }
    return interior;
}

Eigen::VectorXd register_angles(
    const CosseratRod& rod, const double base_register_angle
)
{
    nice_assert(
        std::isfinite(base_register_angle),
        "register_angles: the base register angle must be finite"
    );

    const Vector3DStack& kappas = rod.kappas();
    const Eigen::VectorXd& rest_lengths = rod.rest_lengths();
    const Eigen::Index num_voronoi = rod.num_voronoi();

    Eigen::VectorXd angles(num_voronoi);
    if (num_voronoi == 0) return angles;

    angles(0) = base_register_angle;
    for (Eigen::Index idx = 1; idx < num_voronoi; ++idx)
    {
        // Vertex idx - 1 sits at node idx and vertex idx at node idx + 1, so
        // element idx is what separates them. Trapezoid over that span.
        const double twist_rate = 0.5 * (kappas(idx - 1, 2) + kappas(idx, 2));
        angles(idx) = angles(idx - 1) + (twist_rate * rest_lengths(idx));
    }
    return angles;
}

Eigen::Matrix3d bishop_frame(
    const Eigen::Matrix3d& material_frame, const double register_angle
)
{
    const double cosine = std::cos(register_angle);
    const double sine = std::sin(register_angle);

    Eigen::Matrix3d frame;
    frame.row(0) = (cosine * material_frame.row(0)) - (sine * material_frame.row(1));
    frame.row(1) = (sine * material_frame.row(0)) + (cosine * material_frame.row(1));
    frame.row(2) = material_frame.row(2);
    return frame;
}

std::optional<Eigen::Matrix3d> frenet_serret_frame(
    const Eigen::Matrix3d& material_frame, const Eigen::Vector3d& kappa
)
{
    const double bending = std::hypot(kappa(0), kappa(1));
    if (bending <= curvature_tolerance) return std::nullopt;

    // In material components d(d3)/ds = (kappa_2, -kappa_1, 0), so Nhat is that
    // direction and Bhat = That x Nhat = (kappa_1, kappa_2, 0) / kappa.
    Eigen::Matrix3d material_to_frenet;
    material_to_frenet.row(0) = Eigen::RowVector3d{kappa(1), -kappa(0), 0.0} / bending;
    material_to_frenet.row(1) = Eigen::RowVector3d{kappa(0), kappa(1), 0.0} / bending;
    material_to_frenet.row(2) = Eigen::RowVector3d{0.0, 0.0, 1.0};

    return Eigen::Matrix3d(material_to_frenet * material_frame);
}

Eigen::Vector3d curvature_normal(
    const Eigen::Matrix3d& material_frame, const Eigen::Vector3d& kappa
)
{
    const Eigen::Vector3d material{kappa(1), -kappa(0), 0.0};
    return material_frame.transpose() * material;
}

} // End namespace growing_cosserat::rods
