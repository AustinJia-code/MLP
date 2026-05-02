/**
 * @file mlp_basic.cpp
 * @brief Basic use of MLP: learn 2D Euclidean distance formula.
 */

#include <mlp.hpp>

#include <cstdio>
#include <cmath>
#include <random>
#include <limits>

int main ()
{
    const MLP::Params params =
    {
        .layer_sizes    = {16, 16, 16},
        .in_dim         = 4,
        .out_dim        = 1,
        .alpha          = 0.005f,
        .ac_func        = MLP::ActivationFunction::TANH,
        .seed           = 42
    };

    MLP mlp (params);

    // Generate training samples
    std::mt19937 rng (0);
    std::uniform_real_distribution<float> coord (0.0f, 1.0f);

    // Normalize dists by sqrt(2) to fit TANH range [0, 1]
    static constexpr float MAX_DIST = 1.41421356f;

    auto make_sample = [&]() -> Sample
    {
        float x1 = coord (rng), y1 = coord (rng);
        float x2 = coord (rng), y2 = coord (rng);
        float dx = x2 - x1, dy = y2 - y1;
        float dist = std::sqrt (dx * dx + dy * dy);

        return
        {
            .features = {x1, y1, x2, y2},
            .labels = {dist / MAX_DIST}
        };
    };

    std::vector<Sample> train_samples;
    train_samples.reserve (5000);
    for (int i = 0; i < 5000; ++i)
        train_samples.push_back (make_sample ());

    std::vector<Sample> test_samples;
    test_samples.reserve (100);
    for (int i = 0; i < 100; ++i)
        test_samples.push_back (make_sample ());

    // Train
    printf ("Training: predict Euclidean distance between two 2D points\n\n");
    printf ("%-10s %s\n", "Epoch", "MSE");
    printf ("%-10s %s\n", "-----", "-------");

    const int epochs = 20000;
    const int print_every = 1000;
    float prev_mse = std::numeric_limits<float>::max();

    for (int epoch = 1; epoch <= epochs; ++epoch)
    {
        float mse = mlp.train (train_samples);
        if (epoch == 1 || epoch % print_every == 0)
            printf ("%-10d %.6f\n", epoch, mse);

        if (mse > prev_mse)
            break;
        
        prev_mse = mse;
    }

    // Test
    printf ("\nTest results:\n\n");
    printf ("%-24s  %-24s  %-10s  %-10s  %s\n",
            "Point A", "Point B", "Predicted", "Actual", "Error");
    printf ("%-24s  %-24s  %-10s  %-10s  %s\n",
            "------------------------", "------------------------",
            "----------", "----------", "----------");

    float total_err = 0.0f;
    for (const auto& s : test_samples)
    {
        auto pred = mlp.predict (s.features);
        float p = pred[0] * MAX_DIST;
        float a = s.labels[0] * MAX_DIST;
        float err = std::abs (p - a);
        total_err += err;

        printf ("(%.3f, %.3f)             (%.3f, %.3f)             %.4f      %.4f      %.4f\n",
                s.features[0], s.features[1],
                s.features[2], s.features[3],
                p, a, err);
    }

    printf ("\nMean absolute error: %.4f\n", total_err / test_samples.size ());

    return 0;
}
