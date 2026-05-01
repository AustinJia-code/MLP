/**
 * @file types.hpp
 * @brief Various types and aliases.
 */

#include <vector>

/**
 * One sample.
 */
struct Sample
{
    std::vector<float> features;
    std::vector<float> labels;
};