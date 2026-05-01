/**
 * @file types.hpp
 * @brief Various types and aliases.
 */

#include <vector>

using data_t = float;
using weight_t = float;

/**
 * One sample.
 */
struct Sample
{
    std::vector<data_t> features;
    std::vector<data_t> labels;
};