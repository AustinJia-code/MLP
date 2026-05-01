/**
 * @file mlp.cpp
 * @brief MLP implementation.
 */

#include "mlp.hpp"

#include <algorithm>

MLP::MLP (const Params& params)
    : params_ (params), layers_ (params.layer_sizes.size () + 1),
      largest_layer_size_ (std::max (params_.in_dim, params_.out_dim))
{
    size_t n_layers = layers_.size ();

    // layer 0 is immediately after input
    for (size_t i = 0; i < n_layers; ++i)
    {
        size_t prev_size = (i == 0)
            ? params_.in_dim
            : params_.layer_sizes[i - 1];

        size_t cur_size = (i == n_layers - 1)
            ? params_.out_dim
            : params_.layer_sizes[i];

        layers_[i].weights = std::vector<weight_t> (cur_size * prev_size);
        layers_[i].biases  = std::vector<data_t> (cur_size);

        largest_layer_size_ = std::max (cur_size, largest_layer_size_);
    }
}

std::vector<data_t> MLP::predict (const std::vector<data_t>& features) const
{
    if (features.size () != params_.in_dim)
        return {};

    // Forward pass
    std::vector<data_t> prev_vals (largest_layer_size_);
    std::copy (features.begin (), features.end (), prev_vals.begin ());
    std::vector<data_t> cur_vals (largest_layer_size_);  
 
    // Layer loop
    for (size_t layer_i = 0; layer_i < layers_.size (); ++layer_i)
    {
        const Layer& cur_layer = layers_[layer_i];
        size_t prev_layer_size = layer_i == 0 
                                    ? params_.in_dim
                                    : layers_[layer_i - 1].size ();

        std::copy (cur_layer.biases.begin (), cur_layer.biases.end (),
                   cur_vals.begin ());

        // Node loop
        for (size_t node_i = 0; node_i < cur_layer.size (); ++node_i)
        {
            size_t weight_offset = node_i * prev_layer_size;
            for (size_t weight_i = 0; weight_i < prev_layer_size; ++weight_i)
            {
                cur_vals[node_i] += prev_vals[weight_i]
                                  * cur_layer.weights[weight_offset + weight_i];
            }

            // TODO: Activation Function
        }
       
        std::swap (cur_vals, prev_vals);
    }

    // ret
    std::vector<data_t> labels (params_.out_dim);
    std::copy (cur_vals.begin (), cur_vals.begin () + params_.out_dim,
               labels.begin ());

    return labels;
}