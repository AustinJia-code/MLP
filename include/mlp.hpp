/**
 * @file mlp.hpp
 * @brief MLP interface.
 */

#include "types.hpp"

#include <cstdint>
#include <vector>

/**
 * Multi-Layer Perceptron
 */
class MLP
{
public:
    /**
     * Activation Functions
     */
    enum class ActivationFunction : uint8_t
    {
        LINEAR  = 0,
        RELU    = 1,
        TANH    = 2,
        SIGMOID = 3
    };

    /**
     * MLP Params
     */
    struct Params
    {
        const std::vector<size_t> layer_sizes;
        const size_t in_dim     = 0;
        const size_t out_dim    = 0;
        const weight_t alpha    = 0;
        const ActivationFunction ac_func = ActivationFunction::LINEAR;
        const unsigned int seed = 0;
    };

    /**
     * Constructor
     */
    MLP (const Params& params);

    /**
     * Train the MLP
     * @return MSE of the epoch
     */
    data_t train (const std::vector<Sample>& samples);

    /**
     * Predict a sample in place
     * @return a vector of predictions
     */
    std::vector<data_t> predict (const std::vector<data_t>& features) const;

private:
    struct Layer
    {
        // weights from previous layer
        std::vector<weight_t> weights;

        // biases per node in this layer
        std::vector<data_t> biases;

        // number of nodes in this layer
        const size_t size () const
        {
            return biases.size ();
        }
    };

    const Params params_;
    std::vector<Layer> layers_;

    size_t largest_layer_size_;
};
