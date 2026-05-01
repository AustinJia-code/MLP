/**
 * @file mlp.hpp
 * @brief MLP interface.
 */

#include "types.hpp"

#include <vector>

/**
 * Multi-Layer Perceptron
 */
class MLP
{
public:
    /**
     * MLP Params
     */
    struct Params
    {
        const std::vector<size_t> layer_sizes;
        const size_t in_dim     = 0;
        const size_t out_dim    = 0;
        const weight_t alpha    = 0;
    };

    /**
     * Constructor
     */
    MLP (const Params& params);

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
