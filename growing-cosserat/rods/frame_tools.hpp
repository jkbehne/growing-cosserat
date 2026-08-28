#pragma once

/**
 * @file frame_tools.hpp
 * @brief Frames along a Cosserat rod, and conversions between them.
 *
 * Three frames appear in the growth literature, and this header supplies all of
 * them in one layout so they can be used interchangeably. Bare equation numbers
 * refer to Porat, Tedone, Palladino, Marcati and Meroz, "A General 3D Model for
 * Growth Dynamics of Sensory-Growth Systems: From Plants to Robotics", Front.
 * Robot. AI 7:89 (2020); numbers prefixed PNAS refer to Porat et al., PNAS
 * 121(11) e2312761121 (2024).
 *
 * @section frame_tools_layout One layout for every frame
 *
 * Every frame is returned as a rotation matrix in the layout @c CosseratRod
 * already uses: rows are the local directors in lab components, the matrix maps
 * a lab vector to local components, and row 2 is always the tangent. Note this
 * puts the tangent last rather than first, so a Frenet-Serret frame here has
 * rows @f$ (\hat{N}, \hat{B}, \hat{T}) @f$ rather than the textbook
 * @f$ (\hat{T}, \hat{N}, \hat{B}) @f$. Paying that one-off cost makes all three
 * frames drop-in replacements for one another.
 *
 * - The @b material frame @f$ (d_1, d_2, d_3) @f$ is what the rod stores. It is
 *   carried by the tissue and so accumulates real twist.
 * - The @b Bishop frame, the paper's natural frame
 *   @f$ (\hat{m}_1, \hat{m}_2, \hat{T}) @f$ of Eqs. 18 to 20, is parallel
 *   transported and carries no twist. It is defined everywhere, which is why
 *   the paper adopts it for its numerical scheme in section 3.1, and it is the
 *   fixed reference an internal oscillator turns against.
 * - The @b Frenet-Serret frame @f$ (\hat{N}, \hat{B}, \hat{T}) @f$ of Eqs. 1 to
 *   4 is undefined where the centre-line is straight, which is why
 *   @ref growing_cosserat::rods::frenet_serret_frame returns an optional and
 *   why @ref growing_cosserat::rods::curvature_normal exists.
 *
 * @section frame_tools_curvature A warning about kappa
 *
 * The two papers write @f$ \kappa_1, \kappa_2 @f$ for different things. In the
 * Frontiers paper they are components of @f$ \partial\hat{T}/\partial s @f$ in
 * the @e Bishop frame (its Eq. 18). In the PNAS paper, and in @c CosseratRod,
 * they are components of the Darboux vector in the @e material frame. The two
 * are related by a rotation through the register angle and a swap: in material
 * components @f$ \partial d_3/\partial s = (\kappa_2, -\kappa_1, 0) @f$.
 * Everything here takes and returns the material-frame convention, matching the
 * rod.
 */

#include <optional>

#include <Eigen/Core>

#include <cosserat/math/linalg.hpp>
#include <cosserat/math/types.hpp>
#include <cosserat/physics/rods.hpp>
#include <cosserat/utils/assertions.hpp>

namespace growing_cosserat::rods {

using cosserat::Matrix3DStack;
using cosserat::Vector3DStack;
using cosserat::physics::CosseratRod;
using cosserat::utils::nice_assert;

/**
 * @brief Below this bending curvature the centre-line is treated as straight.
 *
 * The Frenet-Serret normal is the direction of a vector whose length is the
 * bending curvature, so it has no meaning once that length reaches zero.
 */
inline constexpr double curvature_tolerance = 1e-12;

/**
 * @brief Propagates a frame along the rod by @p arc of rest arc-length.
 *
 * Curvature in @c CosseratRod is normalised per unit rest arc-length, so the
 * rotation angle is @p kappa times a @e rest length rather than an actual one.
 * The library's @c rotation_matrix asserts a non-degenerate axis before it
 * checks the angle, so an unguarded call on a straight rod would abort; the
 * identity is the right answer there.
 *
 * @param frame Frame to propagate, rows being directors in lab components.
 * @param kappa Curvature in material components, per unit rest arc-length.
 * @param arc Rest arc-length to travel.
 *
 * @return The propagated frame, in the same layout as @p frame.
 */
[[nodiscard]] Eigen::Matrix3d propagated_frame(
    const Eigen::Matrix3d& frame, const Eigen::Vector3d& kappa, double arc
);

/**
 * @brief Material frame at each interior vertex, PNAS Eq. S26.
 *
 * Voronoi quantities live on the interior vertices, but frames live on element
 * centres, so the base-side element's frame is carried half an element forward.
 * Uses the intrinsic curvature rather than the actual one, matching the paper,
 * so that a differential growth vector built from these frames is expressed in
 * exactly the frame the curvature update will cross it with.
 *
 * @param rod The rod to read.
 *
 * @return One frame per voronoi region, base first.
 */
[[nodiscard]] Matrix3DStack interior_vertex_frames(const CosseratRod& rod);

/**
 * @brief Register angle @f$ \xi @f$ at each interior vertex.
 *
 * The angle between the material frame and the Bishop frame, obtained by
 * integrating the twist @f$ \kappa_3 @f$ along the rod: the material frame is
 * the Bishop frame turned by @f$ \xi @f$ about the tangent, and
 * @f$ \partial\xi/\partial s = \kappa_3 @f$. Integrated with the trapezoid rule
 * over the rest length separating consecutive vertices.
 *
 * @param rod The rod to read.
 * @param base_register_angle @f$ \xi @f$ at the base-most vertex. Must be
 *        finite. The Bishop frame is only fixed up to this constant, which is
 *        the paper's "arbitrarily chosen fixed direction" for
 *        @f$ \hat{m}_1 @f$; changing it rotates the whole frame field about the
 *        organ without changing its shape.
 *
 * @return One angle per voronoi region, base first.
 */
[[nodiscard]] Eigen::VectorXd register_angles(
    const CosseratRod& rod, double base_register_angle
);

/**
 * @brief Converts a material frame to the Bishop frame, Eqs. 18 to 20.
 *
 * Rotates the two cross-section directors backwards through the register angle,
 * leaving the tangent alone:
 * @f$ \hat{m}_1 = \cos\xi\, d_1 - \sin\xi\, d_2 @f$ and
 * @f$ \hat{m}_2 = \sin\xi\, d_1 + \cos\xi\, d_2 @f$.
 *
 * Unlike the Frenet-Serret frame this is defined everywhere, including on a
 * perfectly straight rod.
 *
 * @param material_frame The rod's frame, rows @f$ (d_1, d_2, d_3) @f$.
 * @param register_angle @f$ \xi @f$ at the same station, from
 *        @ref growing_cosserat::rods::register_angles.
 *
 * @return The Bishop frame, rows @f$ (\hat{m}_1, \hat{m}_2, \hat{T}) @f$.
 */
[[nodiscard]] Eigen::Matrix3d bishop_frame(
    const Eigen::Matrix3d& material_frame, double register_angle
);

/**
 * @brief Converts a material frame to the Frenet-Serret frame, Eqs. 2 to 4.
 *
 * In material components
 * @f$ \partial d_3/\partial s = (\kappa_2, -\kappa_1, 0) @f$, whose direction is
 * @f$ \hat{N} @f$ and whose magnitude is the bending curvature, so no
 * derivative has to be taken numerically.
 *
 * @param material_frame The rod's frame, rows @f$ (d_1, d_2, d_3) @f$.
 * @param kappa Curvature in material components at the same station.
 *
 * @return The Frenet-Serret frame, rows @f$ (\hat{N}, \hat{B}, \hat{T}) @f$, or
 *         @c std::nullopt where the bending curvature falls below
 *         @ref growing_cosserat::rods::curvature_tolerance and
 *         @f$ \hat{N} @f$ is undefined, as the paper notes below its Eq. 2.
 */
[[nodiscard]] std::optional<Eigen::Matrix3d> frenet_serret_frame(
    const Eigen::Matrix3d& material_frame, const Eigen::Vector3d& kappa
);

/**
 * @brief The curvature-normal vector @f$ \kappa\hat{N} @f$ in lab components.
 *
 * The product is well defined even where @f$ \hat{N} @f$ separately is not,
 * because in material components it is just @f$ (\kappa_2, -\kappa_1, 0) @f$.
 * Anything needing only the product, proprioception in particular, should route
 * through here rather than through
 * @ref growing_cosserat::rods::frenet_serret_frame, which removes the
 * straight-rod singularity from the model entirely.
 *
 * @param material_frame The rod's frame, rows @f$ (d_1, d_2, d_3) @f$.
 * @param kappa Curvature in material components at the same station.
 *
 * @return @f$ \kappa\hat{N} @f$ in lab components; the zero vector on a
 *         straight rod.
 */
[[nodiscard]] Eigen::Vector3d curvature_normal(
    const Eigen::Matrix3d& material_frame, const Eigen::Vector3d& kappa
);

} // End namespace growing_cosserat::rods
