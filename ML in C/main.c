#include "ml.h"

int main() {
    // Define the XOR problem data
    int num_samples = 4;
    double X_data[4][2] = {
        {0.0, 0.0},
        {0.0, 1.0},
        {1.0, 0.0},
        {1.0, 1.0}
    };
    double y_data[4][1] = {
        {0.0},
        {1.0},
        {1.0},
        {0.0}
    };
    
    // Create pointer arrays for the training function
    double *X_ptr[num_samples];
    double *y_ptr[num_samples];
    for (int i = 0; i < num_samples; ++i) {
        X_ptr[i] = X_data[i];
        y_ptr[i] = y_data[i];
    }
    
    // Define the network architecture
    // 2 inputs -> 2 neurons in hidden layer -> 1 output neuron
    NeuralNetwork network;
    network.num_layers = 2;
    network.layers = (Layer*)malloc(network.num_layers * sizeof(Layer));
    if (network.layers == NULL) {
        fprintf(stderr, "Failed to allocate memory for network layers.\n");
        return 1;
    }
    
    // Create the hidden layer
    network.layers[0] = *create_layer(2, 2);
    
    // Create the output layer
    network.layers[1] = *create_layer(2, 1);
    
    // Set hyperparameters
    double learning_rate = 0.1;
    int epochs = 10000;
    
    // Train the network
    train_neural_network(&network, X_ptr, y_ptr, num_samples, learning_rate, epochs);
    
    // Save the trained model to a CSV file
    save_model_to_csv(&network, "model_output.csv");
    
    // Perform predictions with the trained model
    printf("\nPredictions after training:\n");
    for (int i = 0; i < num_samples; ++i) {
        double* prediction = forward_propagate(&network, X_ptr[i]);
        printf("Input: [%.1f, %.1f] -> Predicted Output: %.4f (Actual: %.1f)\n", 
               X_data[i][0], X_data[i][1], prediction[0], y_data[i][0]);
    }
    
    // Clean up allocated memory
    free_network(&network);

    return 0;
}
