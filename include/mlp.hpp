/**
 * @file mlp.hpp
 * @brief MLP interface.
 */

#include "types.hpp"

#include <vector>

/**
 * Multi-layer Perceptron
 */
class MLP
{
public:
    /**
     * Constructor
     */
    MLP (const std::vector<size_t>& layer_sizes,
         const size_t in_dim, const size_t out_dim);

    /**
     * Train the MLP
     */
    void train (const std::vector<Sample>& samples);

    /**
     * Predict a sample in place
     */
    std::vector<data_t> predict (const std::vector<data_t>& features) const;

private:
    struct Layer
    {
        std::vector<weight_t> weights;
        std::vector<weight_t> biases;
    };

    std::vector<Layer> layers_;

    const size_t in_dim_;
    const size_t out_dim_;
};
