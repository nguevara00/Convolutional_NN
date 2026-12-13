#include <algorithm>
#include <cmath>
#include <cstddef>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int imageSide = 28;
constexpr int filterSide = 9;
constexpr int outputSide = imageSide - filterSide + 1;
constexpr int filterCount = 20;
constexpr int featureCount = outputSide * outputSide * filterCount;
constexpr int classCount = 10;
constexpr float fixedLearningRate = 0.05f;

struct Example {
    std::vector<unsigned char> pixels;
    int label;
};

struct DataSet {
    std::vector<Example> examples;
};

struct Network {
    int hiddenCount;
    std::vector<float> inputWeights;
    std::vector<float> hiddenBiases;
    std::vector<float> outputWeights;
    std::vector<float> outputBiases;
};

using Filters = std::vector<float>;
using Features = std::vector<float>;

std::size_t checkedProduct(std::size_t a, std::size_t b, const std::string& description) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::runtime_error(description + " is too large");
    }
    return a * b;
}

DataSet loadDataSet(const std::filesystem::path& directory, const std::string& prefix,
                    int examplesPerDigit) {
    DataSet data;
    data.examples.reserve(static_cast<std::size_t>(classCount) * examplesPerDigit);

    for (int digit = 0; digit < classCount; ++digit) {
        const std::filesystem::path path = directory / (prefix + std::to_string(digit) + ".csv");
        std::ifstream file(path);
        if (!file) {
            throw std::runtime_error("Could not open " + path.string());
        }

        std::string line;
        int rowNumber = 0;
        while (std::getline(file, line)) {
            if (line.empty()) {
                continue;
            }
            ++rowNumber;
            std::stringstream row(line);
            std::string field;
            Example example;
            example.label = -1;
            example.pixels.reserve(imageSide * imageSide);
            int column = 0;

            while (std::getline(row, field, ',')) {
                if (column == 0) {
                    if (rowNumber == 1 && field.size() >= 3 &&
                        static_cast<unsigned char>(field[0]) == 0xEF &&
                        static_cast<unsigned char>(field[1]) == 0xBB &&
                        static_cast<unsigned char>(field[2]) == 0xBF) {
                        field.erase(0, 3);
                    }
                    try {
                        example.label = std::stoi(field);
                    } catch (...) {
                        throw std::runtime_error("Invalid label in " + path.string() +
                                                 " at row " + std::to_string(rowNumber));
                    }
                    if (example.label != digit) {
                        throw std::runtime_error("Label does not match filename in " +
                                                 path.string() + " at row " +
                                                 std::to_string(rowNumber));
                    }
                } else {
                    int pixel = -1;
                    try {
                        pixel = std::stoi(field);
                    } catch (...) {
                        throw std::runtime_error("Invalid pixel in " + path.string() +
                                                 " at row " + std::to_string(rowNumber));
                    }
                    if (pixel < 0 || pixel > 255) {
                        throw std::runtime_error("Pixel value outside [0,255] in " +
                                                 path.string() + " at row " +
                                                 std::to_string(rowNumber));
                    }
                    example.pixels.push_back(static_cast<unsigned char>(pixel));
                }
                ++column;
            }

            if (column != imageSide * imageSide + 1) {
                throw std::runtime_error("Expected 785 comma-separated values in " +
                                         path.string() + " at row " +
                                         std::to_string(rowNumber));
            }
            data.examples.push_back(std::move(example));
        }

        if (rowNumber != examplesPerDigit) {
            throw std::runtime_error("Expected " + std::to_string(examplesPerDigit) +
                                     " rows in " + path.string() + ", found " +
                                     std::to_string(rowNumber));
        }
    }

    return data;
}

Filters loadFilters(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("Could not open " + path.string());
    }

    std::vector<std::vector<std::vector<float>>> slices;
    std::vector<std::vector<float>> currentSlice;
    std::string line;

    while (std::getline(file, line)) {
        const std::size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) {
            continue;
        }
        if (line[first] == '#') {
            if (!currentSlice.empty()) {
                slices.push_back(currentSlice);
                currentSlice.clear();
            }
            continue;
        }

        std::istringstream values(line);
        std::vector<float> row;
        float value = 0.0f;
        while (values >> value) {
            row.push_back(value);
        }
        if (row.size() != filterCount) {
            throw std::runtime_error("Each filter coefficient row must contain 20 values");
        }
        currentSlice.push_back(std::move(row));
    }
    if (!currentSlice.empty()) {
        slices.push_back(currentSlice);
    }

    if (slices.size() != filterSide) {
        throw std::runtime_error("Expected 9 filter slices, found " +
                                 std::to_string(slices.size()));
    }
    for (const auto& slice : slices) {
        if (slice.size() != filterSide) {
            throw std::runtime_error("Each filter slice must contain 9 rows");
        }
    }

    Filters filters(static_cast<std::size_t>(filterCount) * filterSide * filterSide);
    for (int filter = 0; filter < filterCount; ++filter) {
        for (int row = 0; row < filterSide; ++row) {
            for (int column = 0; column < filterSide; ++column) {
                const std::size_t index =
                    (static_cast<std::size_t>(filter) * filterSide + row) * filterSide + column;
                filters[index] = slices[row][column][filter];
            }
        }
    }
    return filters;
}

Features makeFeatures(const DataSet& data, const Filters& filters) {
    const std::size_t featureTotal = checkedProduct(data.examples.size(), featureCount,
                                                    "feature data");
    Features features(featureTotal, 0.0f);

    for (std::size_t exampleIndex = 0; exampleIndex < data.examples.size(); ++exampleIndex) {
        const auto& pixels = data.examples[exampleIndex].pixels;
        float* output = features.data() + exampleIndex * featureCount;

        for (int outputRow = 0; outputRow < outputSide; ++outputRow) {
            for (int outputColumn = 0; outputColumn < outputSide; ++outputColumn) {
                const int outputPosition = outputRow * outputSide + outputColumn;
                for (int filter = 0; filter < filterCount; ++filter) {
                    float sum = 0.0f;
                    const std::size_t filterOffset =
                        static_cast<std::size_t>(filter) * filterSide * filterSide;
                    for (int filterRow = 0; filterRow < filterSide; ++filterRow) {
                        const int imageOffset =
                            (outputRow + filterRow) * imageSide + outputColumn;
                        const std::size_t weightsOffset = filterOffset + filterRow * filterSide;
                        for (int filterColumn = 0; filterColumn < filterSide; ++filterColumn) {
                            const float pixel = pixels[imageOffset + filterColumn] / 255.0f;
                            sum += pixel * filters[weightsOffset + filterColumn];
                        }
                    }
                    const std::size_t index =
                        static_cast<std::size_t>(filter) * outputSide * outputSide + outputPosition;
                    output[index] = std::max(0.0f, sum);
                }
            }
        }
    }
    return features;
}

Network makeNetwork(int hiddenCount, std::mt19937& generator) {
    Network network;
    network.hiddenCount = hiddenCount;
    network.inputWeights.resize(checkedProduct(featureCount, hiddenCount, "input weights"));
    network.hiddenBiases.assign(hiddenCount, 0.0f);
    network.outputWeights.resize(checkedProduct(hiddenCount, classCount, "output weights"));
    network.outputBiases.assign(classCount, 0.0f);

    const float inputScale = std::sqrt(2.0f / featureCount);
    const float outputScale = std::sqrt(1.0f / hiddenCount);
    std::normal_distribution<float> inputDistribution(0.0f, inputScale);
    std::normal_distribution<float> outputDistribution(0.0f, outputScale);

    for (float& weight : network.inputWeights) {
        weight = inputDistribution(generator);
    }
    for (float& weight : network.outputWeights) {
        weight = outputDistribution(generator);
    }
    return network;
}

int forward(const Network& network, const float* features,
            std::vector<float>& hiddenValues, std::vector<float>& outputProbabilities) {
    std::vector<float> hiddenPreActivations(static_cast<std::size_t>(network.hiddenCount));
    for (int hidden = 0; hidden < network.hiddenCount; ++hidden) {
        const float* weights = network.inputWeights.data() +
                               static_cast<std::size_t>(hidden) * featureCount;
        float sum = network.hiddenBiases[hidden];
        for (int feature = 0; feature < featureCount; ++feature) {
            sum += weights[feature] * features[feature];
        }
        hiddenPreActivations[hidden] = sum;
        hiddenValues[hidden] = std::max(0.0f, sum);
    }

    float maximumScore = -std::numeric_limits<float>::infinity();
    for (int digit = 0; digit < classCount; ++digit) {
        float score = network.outputBiases[digit];
        for (int hidden = 0; hidden < network.hiddenCount; ++hidden) {
            score += hiddenValues[hidden] *
                     network.outputWeights[static_cast<std::size_t>(hidden) * classCount + digit];
        }
        outputProbabilities[digit] = score;
        maximumScore = std::max(maximumScore, score);
    }

    float denominator = 0.0f;
    for (float& probability : outputProbabilities) {
        probability = std::exp(probability - maximumScore);
        denominator += probability;
    }

    int predicted = 0;
    float largestProbability = -1.0f;
    for (int digit = 0; digit < classCount; ++digit) {
        outputProbabilities[digit] /= denominator;
        if (outputProbabilities[digit] > largestProbability) {
            largestProbability = outputProbabilities[digit];
            predicted = digit;
        }
    }
    return predicted;
}

void trainEpoch(Network& network, const Features& features, const DataSet& data,
                std::vector<std::size_t>& order, int batchSize, float learningRate,
                std::mt19937& generator,
                std::vector<float>& hiddenValues, std::vector<float>& outputProbabilities,
                std::vector<float>& hiddenDeltas, std::vector<float>& inputWeightGradients,
                std::vector<float>& hiddenBiasGradients,
                std::vector<float>& outputWeightGradients,
                std::vector<float>& outputBiasGradients) {
    std::shuffle(order.begin(), order.end(), generator);

    for (std::size_t batchStart = 0; batchStart < order.size(); batchStart += batchSize) {
        const std::size_t batchEnd = std::min(order.size(), batchStart + batchSize);
        const std::size_t currentBatchSize = batchEnd - batchStart;
        std::fill(inputWeightGradients.begin(), inputWeightGradients.end(), 0.0f);
        std::fill(hiddenBiasGradients.begin(), hiddenBiasGradients.end(), 0.0f);
        std::fill(outputWeightGradients.begin(), outputWeightGradients.end(), 0.0f);
        std::fill(outputBiasGradients.begin(), outputBiasGradients.end(), 0.0f);

        for (std::size_t position = batchStart; position < batchEnd; ++position) {
            const std::size_t exampleIndex = order[position];
            const float* exampleFeatures =
                features.data() + exampleIndex * featureCount;
            const int label = data.examples[exampleIndex].label;
            forward(network, exampleFeatures, hiddenValues, outputProbabilities);

            for (int hidden = 0; hidden < network.hiddenCount; ++hidden) {
                hiddenDeltas[hidden] = 0.0f;
            }
            for (int digit = 0; digit < classCount; ++digit) {
                const float outputDelta = outputProbabilities[digit] - (digit == label ? 1.0f : 0.0f);
                outputBiasGradients[digit] += outputDelta;
                for (int hidden = 0; hidden < network.hiddenCount; ++hidden) {
                    const std::size_t weightIndex =
                        static_cast<std::size_t>(hidden) * classCount + digit;
                    outputWeightGradients[weightIndex] += hiddenValues[hidden] * outputDelta;
                    hiddenDeltas[hidden] += network.outputWeights[weightIndex] * outputDelta;
                }
            }

            for (int hidden = 0; hidden < network.hiddenCount; ++hidden) {
                if (hiddenValues[hidden] <= 0.0f) {
                    continue;
                }
                const float delta = hiddenDeltas[hidden];
                hiddenBiasGradients[hidden] += delta;
                const std::size_t weightsOffset =
                    static_cast<std::size_t>(hidden) * featureCount;
                for (int feature = 0; feature < featureCount; ++feature) {
                    inputWeightGradients[weightsOffset + feature] +=
                        delta * exampleFeatures[feature];
                }
            }
        }

        const float step = learningRate / static_cast<float>(currentBatchSize);
        for (std::size_t i = 0; i < network.inputWeights.size(); ++i) {
            network.inputWeights[i] -= step * inputWeightGradients[i];
        }
        for (std::size_t i = 0; i < network.hiddenBiases.size(); ++i) {
            network.hiddenBiases[i] -= step * hiddenBiasGradients[i];
        }
        for (std::size_t i = 0; i < network.outputWeights.size(); ++i) {
            network.outputWeights[i] -= step * outputWeightGradients[i];
        }
        for (std::size_t i = 0; i < network.outputBiases.size(); ++i) {
            network.outputBiases[i] -= step * outputBiasGradients[i];
        }
    }
}

struct Evaluation {
    double errorRate;
    std::vector<std::vector<int>> confusion;
};

Evaluation evaluate(const Network& network, const Features& features, const DataSet& data,
                   std::vector<float>& hiddenValues,
                   std::vector<float>& outputProbabilities) {
    Evaluation result;
    result.confusion.assign(classCount, std::vector<int>(classCount, 0));
    std::size_t incorrect = 0;

    for (std::size_t i = 0; i < data.examples.size(); ++i) {
        const int actual = data.examples[i].label;
        const int predicted = forward(network, features.data() + i * featureCount,
                                      hiddenValues, outputProbabilities);
        ++result.confusion[actual][predicted];
        if (actual != predicted) {
            ++incorrect;
        }
    }
    result.errorRate = static_cast<double>(incorrect) / data.examples.size();
    return result;
}

int parsePositiveInt(const char* text, const std::string& name) {
    try {
        std::size_t consumed = 0;
        const long value = std::stol(text, &consumed);
        if (consumed != std::string(text).size() || value <= 0 ||
            value > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("invalid");
        }
        return static_cast<int>(value);
    } catch (...) {
        throw std::runtime_error(name + " must be a positive integer");
    }
}

std::string readInput(const std::string& prompt) {
    std::cout << prompt;
    std::string value;
    if (!std::getline(std::cin, value)) {
        throw std::runtime_error("Could not read input");
    }
    return value;
}

}

int main() {
    try {
        std::cout << "MNIST CNN Classifier\n";
        const int epochs = parsePositiveInt(
            readInput("Number of epochs, e: ").c_str(), "epochs");
        const int hiddenCount = parsePositiveInt(
            readInput("Number of hidden-layer neurons, k: ").c_str(), "hidden_neurons");
        const int batchSize = parsePositiveInt(
            readInput("Minibatch size, m: ").c_str(), "minibatch_size");
        std::string directoryText = readInput("Data directory (blank for current directory): ");
        if (directoryText.empty()) {
            directoryText = ".";
        }
        const std::filesystem::path dataDirectory(directoryText);
        const std::clock_t startTime = std::clock();

        std::cout << "Loading training and validation data...\n";
        const DataSet trainingData = loadDataSet(dataDirectory, "train", 1000);
        const DataSet validationData = loadDataSet(dataDirectory, "valid", 250);
        const Filters filters = loadFilters(dataDirectory / "filters.txt");

        std::cout << "Computing fixed convolution features...\n";
        const Features trainingFeatures = makeFeatures(trainingData, filters);
        const Features validationFeatures = makeFeatures(validationData, filters);

        std::mt19937 generator(std::random_device{}());
        Network network = makeNetwork(hiddenCount, generator);
        std::vector<std::size_t> order(trainingData.examples.size());
        std::iota(order.begin(), order.end(), 0);

        std::vector<float> hiddenValues(hiddenCount);
        std::vector<float> outputProbabilities(classCount);
        std::vector<float> hiddenDeltas(hiddenCount);
        std::vector<float> inputWeightGradients(network.inputWeights.size());
        std::vector<float> hiddenBiasGradients(hiddenCount);
        std::vector<float> outputWeightGradients(network.outputWeights.size());
        std::vector<float> outputBiasGradients(classCount);

        double bestError = std::numeric_limits<double>::infinity();
        int bestEpoch = 0;
        std::vector<std::vector<int>> bestConfusion;

        for (int epoch = 1; epoch <= epochs; ++epoch) {
            trainEpoch(network, trainingFeatures, trainingData, order, batchSize,
                       fixedLearningRate, generator, hiddenValues, outputProbabilities, hiddenDeltas,
                       inputWeightGradients, hiddenBiasGradients, outputWeightGradients,
                       outputBiasGradients);

            const Evaluation evaluation = evaluate(network, validationFeatures, validationData,
                                                   hiddenValues, outputProbabilities);
            std::cout << "Epoch " << epoch << ": validation error = "
                      << std::fixed << std::setprecision(4) << evaluation.errorRate * 100.0
                      << "%\n";
            if (evaluation.errorRate < bestError) {
                bestError = evaluation.errorRate;
                bestEpoch = epoch;
                bestConfusion = evaluation.confusion;
            }
        }

        const double cpuSeconds = static_cast<double>(std::clock() - startTime) / CLOCKS_PER_SEC;
        std::cout << "\nBest validation error: " << std::fixed << std::setprecision(4)
                  << bestError * 100.0 << "% (epoch " << bestEpoch << ")\n";
        std::cout << "Confusion matrix (rows = actual digit, columns = predicted digit):\n";
        constexpr int rowWidth = 12;
        constexpr int columnWidth = 8;
        std::cout << std::setw(rowWidth) << "actual\\pred";
        for (int digit = 0; digit < classCount; ++digit) {
            std::cout << std::setw(columnWidth) << digit;
        }
        std::cout << '\n';
        for (int actual = 0; actual < classCount; ++actual) {
            std::cout << std::setw(rowWidth) << actual;
            for (int predicted = 0; predicted < classCount; ++predicted) {
                std::cout << std::setw(columnWidth) << bestConfusion[actual][predicted];
            }
            std::cout << '\n';
        }
        std::cout << "Total CPU time: " << std::setprecision(2) << cpuSeconds << " seconds\n";
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
