#include <growing-cosserat/rods/growing_rod.hpp>

namespace growing_cosserat::rods {

GrowthZoneManager::GrowthZoneManager(double growth_zone) : growth_zone(growth_zone)
{
    nice_assert(growth_zone > 0.0, "Growth zone must be greater than zero");
}

Eigen::Index GrowthZoneManager::operator()(const Eigen::VectorXd& rest_lengths) const
{
    Eigen::Index num_growth_elements = 0;
    double cumulative_length = 0.0;
    for (Eigen::Index idx = rest_lengths.size() - 1; idx >= 0; --idx)
    {
        if (cumulative_length > growth_zone) break;
        else ++num_growth_elements;
        cumulative_length += rest_lengths(idx);
    }
    return num_growth_elements;
}
} // End namespace cosserat::rods
