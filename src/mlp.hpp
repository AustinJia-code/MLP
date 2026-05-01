/**
 * @file mlp.hpp
 * @brief MLP interface.
 */

#include <vector>

#include "types.hpp"

/**
 * Multi-layer Perceptron
 */
class MLP
{
public:
    /**
     * Constructor
     */
    MLP (const std::vector<size_t>& layer_sizes);

    /**
     * Train the MLP
     */
    void train (const std::vector <Sample>& samples);

    /**
     * Predict a sample in place
     */
    std::vector<float> predict (const std::vector<float>& features) const;

private:
    std::vector<size_t> layer_sizes;
    std::vector<float> weights;
    std::vector<float> biases;
};