/**
 * @file mlp.cpp
 * @brief MLP implementation.
 */

#include "mlp.hpp"

MLP::MLP (const std::vector<size_t>& layer_sizes,
          const size_t in_dim, const size_t out_dim)
    : in_dim_ (in_dim), out_dim_ (out_dim), layers_ (layer_sizes.size () + 1)
{
    size_t n_layers = layer_sizes.size () + 1;

    for (size_t i = 0; i < n_layers; ++i)
    {
        size_t cur_size = (i == 0)
            ? in_dim
            : layer_sizes[i - 1];

        size_t next_size = (i == n_layers - 1)
            ? out_dim
            : layer_sizes[i];

        layers_[i].weights = std::vector<weight_t> (cur_size * next_size);
        layers_[i].biases  = std::vector<weight_t> (cur_size);
    }
}
