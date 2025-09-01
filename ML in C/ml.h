#ifndef ML_H
#define ML_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/**
 * @struct Layer
 * @brief Represents a single layer in a neural network.
 * * Contains weights, biases, and a pointer to the previous layer's output.
 */
typedef struct {
    int num_inputs;
    int num_outputs;
    double **weights;
    double *biases;
    double *output; // The output of this layer after activation
} Layer;

/**
 * @struct NeuralNetwork
 * @brief Represents the entire neural network model.
 * * Stores an array of layers and the number of layers.
 */
typedef struct {
    int num_layers;
    Layer *layers;
} NeuralNetwork;

/**
 * @brief Creates and initializes a single layer.
 *
 * @param num_inputs The number of neurons in the previous layer.
 * @param num_outputs The number of neurons in this layer.
 * @return A pointer to the newly created Layer.
 */
Layer* create_layer(int num_inputs, int num_outputs);

/**
 * @brief Performs forward propagation through the network.
 *
 * @param network A pointer to the NeuralNetwork struct.
 * @param input The input data for the network.
 * @return A pointer to the final output of the network.
 */
double* forward_propagate(NeuralNetwork *network, double *input);

/**
 * @brief Trains the neural network using backpropagation.
 *
 * @param network A pointer to the NeuralNetwork struct.
 * @param X A 2D array of training data features.
 * @param y A 2D array of training data labels.
 * @param num_samples The number of training samples.
 * @param learning_rate The learning rate for gradient descent.
 * @param epochs The number of training epochs.
 */
void train_neural_network(NeuralNetwork *network, double **X, double **y, int num_samples, double learning_rate, int epochs);

/**
 * @brief Saves the trained neural network's parameters to a CSV file.
 *
 * @param network A pointer to the NeuralNetwork struct.
 * @param filename The name of the file to save the model to.
 */
void save_model_to_csv(NeuralNetwork *network, const char* filename);

/**
 * @brief Frees all memory allocated for the neural network.
 *
 * @param network A pointer to the NeuralNetwork struct.
 */
void free_network(NeuralNetwork *network);

#endif // ML_H
