#include "ml.h"
#include <time.h>

// A simple random number generator
double rand_double() {
    return (double)rand() / (double)RAND_MAX;
}

// Sigmoid activation function
double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

// Derivative of the sigmoid function
double sigmoid_derivative(double x) {
    return x * (1.0 - x);
}

// Creates and initializes a layer with random weights and zero biases
Layer* create_layer(int num_inputs, int num_outputs) {
    Layer *layer = (Layer*)malloc(sizeof(Layer));
    if (layer == NULL) {
        fprintf(stderr, "Memory allocation failed for Layer.\n");
        exit(1);
    }
    
    layer->num_inputs = num_inputs;
    layer->num_outputs = num_outputs;
    
    // Allocate memory for weights (a 2D array)
    layer->weights = (double**)malloc(num_outputs * sizeof(double*));
    if (layer->weights == NULL) {
        fprintf(stderr, "Memory allocation failed for Layer weights.\n");
        exit(1);
    }
    for (int i = 0; i < num_outputs; ++i) {
        layer->weights[i] = (double*)malloc(num_inputs * sizeof(double));
        if (layer->weights[i] == NULL) {
            fprintf(stderr, "Memory allocation failed for Layer weights row.\n");
            exit(1);
        }
    }
    
    // Allocate memory for biases
    layer->biases = (double*)malloc(num_outputs * sizeof(double));
    if (layer->biases == NULL) {
        fprintf(stderr, "Memory allocation failed for Layer biases.\n");
        exit(1);
    }
    
    // Initialize weights with small random values and biases to zero
    for (int i = 0; i < num_outputs; ++i) {
        for (int j = 0; j < num_inputs; ++j) {
            layer->weights[i][j] = rand_double() * 0.1;
        }
        layer->biases[i] = 0.0;
    }

    // Allocate memory for the output
    layer->output = (double*)malloc(num_outputs * sizeof(double));
    if (layer->output == NULL) {
        fprintf(stderr, "Memory allocation failed for Layer output.\n");
        exit(1);
    }
    
    return layer;
}

// Frees the memory for a layer
void free_layer(Layer* layer) {
    if (layer == NULL) return;
    for (int i = 0; i < layer->num_outputs; ++i) {
        free(layer->weights[i]);
    }
    free(layer->weights);
    free(layer->biases);
    free(layer->output);
    free(layer);
}

// Performs a forward pass through the network
double* forward_propagate(NeuralNetwork *network, double *input) {
    double *current_input = input;
    
    for (int l = 0; l < network->num_layers; ++l) {
        Layer *layer = &network->layers[l];
        double *new_output = (double*)malloc(layer->num_outputs * sizeof(double));
        if (new_output == NULL) {
            fprintf(stderr, "Memory allocation failed during forward pass.\n");
            exit(1);
        }
        
        for (int i = 0; i < layer->num_outputs; ++i) {
            double activation = layer->biases[i];
            for (int j = 0; j < layer->num_inputs; ++j) {
                activation += layer->weights[i][j] * current_input[j];
            }
            new_output[i] = sigmoid(activation);
        }
        
        // Update the layer's output
        if (layer->output) free(layer->output);
        layer->output = new_output;
        
        // The output of this layer becomes the input for the next layer
        current_input = layer->output;
    }
    
    return current_input;
}

// Trains the neural network using backpropagation
void train_neural_network(NeuralNetwork *network, double **X, double **y, int num_samples, double learning_rate, int epochs) {
    srand(time(NULL));
    printf("Starting neural network training with %d samples...\n", num_samples);

    for (int epoch = 0; epoch < epochs; ++epoch) {
        double total_loss = 0.0;
        for (int i = 0; i < num_samples; ++i) {
            // Forward pass
            double *output = forward_propagate(network, X[i]);
            
            // Calculate error for the output layer
            Layer *output_layer = &network->layers[network->num_layers - 1];
            double *errors = (double*)malloc(output_layer->num_outputs * sizeof(double));
            if (errors == NULL) {
                fprintf(stderr, "Memory allocation failed for errors.\n");
                exit(1);
            }
            for (int k = 0; k < output_layer->num_outputs; ++k) {
                errors[k] = y[i][k] - output[k];
                total_loss += 0.5 * errors[k] * errors[k];
            }
            
            // Backpropagation
            for (int l = network->num_layers - 1; l >= 0; --l) {
                Layer *current_layer = &network->layers[l];
                double *next_errors = NULL;
                if (l > 0) {
                    next_errors = (double*)calloc(current_layer->num_inputs, sizeof(double));
                    if (next_errors == NULL) {
                        fprintf(stderr, "Memory allocation failed for next_errors.\n");
                        exit(1);
                    }
                }
                
                double *input_to_layer;
                if (l > 0) {
                    input_to_layer = network->layers[l - 1].output;
                } else {
                    input_to_layer = X[i];
                }
                
                // Update weights and biases for the current layer
                for (int j = 0; j < current_layer->num_outputs; ++j) {
                    double delta = errors[j] * sigmoid_derivative(current_layer->output[j]);
                    current_layer->biases[j] += learning_rate * delta;
                    for (int k = 0; k < current_layer->num_inputs; ++k) {
                        current_layer->weights[j][k] += learning_rate * delta * input_to_layer[k];
                        if (next_errors != NULL) {
                            next_errors[k] += errors[j] * current_layer->weights[j][k];
                        }
                    }
                }
                
                free(errors);
                errors = next_errors;
            }
            if (errors) free(errors);
        }
        
        // Print loss every 100 epochs
        if ((epoch + 1) % 100 == 0) {
            printf("Epoch %d/%d, Loss: %.6f\n", epoch + 1, epochs, total_loss / num_samples);
        }
    }
    printf("Training complete.\n");
}

// Frees all memory allocated for the neural network
void free_network(NeuralNetwork *network) {
    if (network == NULL) return;
    for (int i = 0; i < network->num_layers; ++i) {
        free_layer(&network->layers[i]);
    }
    free(network->layers);
    free(network);
}

// Saves the trained model to a CSV file
void save_model_to_csv(NeuralNetwork *network, const char* filename) {
    FILE *fp = fopen(filename, "w");
    if (fp == NULL) {
        perror("Failed to open file for writing");
        return;
    }
    
    fprintf(fp, "# This file contains the trained parameters of the neural network model.\n");
    fprintf(fp, "# Each row represents a weight or bias value.\n");
    fprintf(fp, "layer_index,type,index,value\n");

    for (int l = 0; l < network->num_layers; ++l) {
        Layer *layer = &network->layers[l];
        // Save weights
        for (int i = 0; i < layer->num_outputs; ++i) {
            for (int j = 0; j < layer->num_inputs; ++j) {
                fprintf(fp, "%d,weight,%d_to_%d,%.6f\n", l, j, i, layer->weights[i][j]);
            }
        }
        // Save biases
        for (int i = 0; i < layer->num_outputs; ++i) {
            fprintf(fp, "%d,bias,%d,%.6f\n", l, i, layer->biases[i]);
        }
    }

    fclose(fp);
    printf("Model parameters saved to %s\n", filename);
}
