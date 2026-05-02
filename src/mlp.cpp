/**
 * @file mlp.cpp
 * @brief MLP implementation.
 */

#include "mlp.hpp"

#include <algorithm>
#include <cmath>
#include <random>

/**
 * Apply an activation function
 */
static data_t activate (const data_t val, const MLP::ActivationFunction ac_func)
{
    switch (ac_func)
    {
        case MLP::ActivationFunction::RELU:
            return std::max (0.0f, val);
        case MLP::ActivationFunction::TANH:
            return std::tanh (val);
        case MLP::ActivationFunction::SIGMOID:
            return 1.0f / (1.0f + std::exp (-val));
        case MLP::ActivationFunction::LINEAR:
        default:
            return val;
    }
}

MLP::MLP (const Params& params)
    : params_ (params), layers_ (params.layer_sizes.size () + 1),
      largest_layer_size_ (std::max (params_.in_dim, params_.out_dim))
{
    size_t n_layers = layers_.size ();

    std::mt19937 rng (params_.seed);

    // layer 0 is immediately after input
    for (size_t i = 0; i < n_layers; ++i)
    {
        size_t prev_size = (i == 0)
            ? params_.in_dim
            : params_.layer_sizes[i - 1];

        size_t cur_size = (i == n_layers - 1)
            ? params_.out_dim
            : params_.layer_sizes[i];

        // Glorot random init
        float limit = std::sqrt (6.0f / (prev_size + cur_size));
        std::uniform_real_distribution<float> dist (-limit, limit);
        layers_[i].weights.resize (cur_size * prev_size);
        for (auto& w : layers_[i].weights)
            w = dist (rng);

        layers_[i].biases = std::vector<data_t> (cur_size, 0.0f);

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

            cur_vals[node_i] = activate (cur_vals[node_i], params_.ac_func);
        }
       
        std::swap (cur_vals, prev_vals);
    }

    // ret
    std::vector<data_t> labels (params_.out_dim);
    std::copy (prev_vals.begin (), prev_vals.begin () + params_.out_dim,
               labels.begin ());

    return labels;
}

data_t MLP::train (const std::vector<Sample>& samples)
{
    size_t n_layers = layers_.size ();

    // activations[0] = input
    // activations[layer_i+1] = post-activation output of layer i
    std::vector<std::vector<data_t>> activations (n_layers + 1);
    std::vector<std::vector<data_t>> pre_acts (n_layers);
    std::vector<std::vector<data_t>> deltas (n_layers);

    activations[0].resize (params_.in_dim);
    for (size_t layer_i = 0; layer_i < n_layers; ++layer_i)
    {
        size_t layer_size = layers_[layer_i].size ();
        activations[layer_i + 1].resize (layer_size);
        pre_acts[layer_i].resize (layer_size);
        deltas[layer_i].resize (layer_size);
    }

    // derivative of ac func via pre and post ac vals
    auto d_ac = [&](data_t pre, data_t post) -> data_t
    {
        switch (params_.ac_func)
        {
            case ActivationFunction::RELU:
                return pre > 0.0f ? 1.0f : 0.0f;
            case ActivationFunction::TANH:
                return 1.0f - post * post;
            case ActivationFunction::SIGMOID:
                return post * (1.0f - post);
            case ActivationFunction::LINEAR:
            default:
                return 1.0f;
        }
    };

    data_t mse        = 0.0f;
    size_t n_valid    = 0;

    for (const Sample& sample : samples)
    {
        // Invalid Sample
        if (sample.features.size () != params_.in_dim
         || sample.labels.size () != params_.out_dim)
            continue;

        ++n_valid;

        // Forward pass
        std::copy (sample.features.begin (), sample.features.end (),
                   activations[0].begin ());

        for (size_t layer_i = 0; layer_i < n_layers; ++layer_i)
        {
            const Layer& cur_layer = layers_[layer_i];
            size_t prev_layer_size = activations[layer_i].size ();
            size_t cur_layer_size = cur_layer.size ();

            std::copy (cur_layer.biases.begin (), cur_layer.biases.end (),
                       pre_acts[layer_i].begin ());

            for (size_t node_i = 0; node_i < cur_layer_size; ++node_i)
            {
                size_t weight_offset = node_i * prev_layer_size;
                for (size_t weight_i = 0; weight_i < prev_layer_size; ++weight_i)
                {
                    pre_acts[layer_i][node_i]
                        += (activations[layer_i][weight_i]
                          * cur_layer.weights[weight_offset + weight_i]);
                }

                activations[layer_i + 1][node_i] = 
                    activate (pre_acts[layer_i][node_i], params_.ac_func);
            }
        }

        // Output deltas: dL/dz = (a - y) * ac'(z)
        // (MSE loss, factor of 2 absorbed into alpha)
        size_t output_layer_i = n_layers - 1;
        for (size_t node_i = 0; node_i < layers_[output_layer_i].size (); ++node_i)
        {
            data_t error = activations[output_layer_i + 1][node_i] - sample.labels[node_i];
            mse += error * error;
            deltas[output_layer_i][node_i] =
                error * d_ac (pre_acts[output_layer_i][node_i],
                              activations[output_layer_i + 1][node_i]);
        }

        // Hidden layer deltas
        for (size_t layer_i = output_layer_i; layer_i-- > 0;)
        {
            const Layer& next_layer = layers_[layer_i + 1];
            size_t cur_layer_size = layers_[layer_i].size ();
            size_t next_layer_size = next_layer.size ();

            for (size_t node_i = 0; node_i < cur_layer_size; ++node_i)
            {
                data_t weighted_delta_sum = 0.0f;
                for (size_t next_node_i = 0; next_node_i < next_layer_size; ++next_node_i)
                {
                    weighted_delta_sum
                        += next_layer.weights[next_node_i * cur_layer_size + node_i]
                         * deltas[layer_i + 1][next_node_i];
                }

                deltas[layer_i][node_i]
                    = weighted_delta_sum
                    * d_ac (pre_acts[layer_i][node_i],
                            activations[layer_i + 1][node_i]);
            }
        }

        // Weight and bias update
        for (size_t layer_i = 0; layer_i < n_layers; ++layer_i)
        {
            Layer& cur_layer = layers_[layer_i];
            size_t prev_layer_size = activations[layer_i].size ();
            size_t cur_layer_size  = cur_layer.size ();

            for (size_t node_i = 0; node_i < cur_layer_size; ++node_i)
            {
                size_t weight_offset = node_i * prev_layer_size;
                for (size_t weight_i = 0; weight_i < prev_layer_size; ++weight_i)
                    cur_layer.weights[weight_offset + weight_i]
                        -= params_.alpha * deltas[layer_i][node_i]
                         * activations[layer_i][weight_i];

                cur_layer.biases[node_i] -= params_.alpha * deltas[layer_i][node_i];
            }
        }
    }

    return n_valid > 0 ? mse / (n_valid * params_.out_dim) : 0.0f;
}