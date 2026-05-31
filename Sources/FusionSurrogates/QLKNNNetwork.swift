import Foundation
import MLX
import MLXNN

/// QLKNN neural network implemented in MLX
///
/// Architecture: 5 hidden layers (133 units each) + output layer (8 outputs)
/// Activation: ReLU
/// Input: 10 parameters [Ati, Ate, Ane, Ani, q, smag, x, Ti_Te, LogNuStar, normni]
/// Output: 8 fluxes [efiITG, efeITG, pfeITG, efeTEM, efiTEM, pfeTEM, efeETG, gamma_max]
public class QLKNNNetwork: Module, UnaryLayer {

    static let weightMappings: [(parameterName: String, weightName: String)] = [
        ("layer0.weight", "_network.model.0.weight"),
        ("layer0.bias", "_network.model.0.bias"),
        ("layer2.weight", "_network.model.2.weight"),
        ("layer2.bias", "_network.model.2.bias"),
        ("layer4.weight", "_network.model.4.weight"),
        ("layer4.bias", "_network.model.4.bias"),
        ("layer6.weight", "_network.model.6.weight"),
        ("layer6.bias", "_network.model.6.bias"),
        ("layer8.weight", "_network.model.8.weight"),
        ("layer8.bias", "_network.model.8.bias"),
        ("layer10.weight", "_network.model.10.weight"),
        ("layer10.bias", "_network.model.10.bias")
    ]

    // Network layers
    @ModuleInfo var layer0: Linear
    @ModuleInfo var layer2: Linear
    @ModuleInfo var layer4: Linear
    @ModuleInfo var layer6: Linear
    @ModuleInfo var layer8: Linear
    @ModuleInfo var layer10: Linear

    /// Initialize network with random weights (for testing)
    public init(inputDimensions: Int = 10, outputDimensions: Int = 8, hiddenDimensions: Int = 133) {
        self.layer0 = Linear(inputDimensions, hiddenDimensions)
        self.layer2 = Linear(hiddenDimensions, hiddenDimensions)
        self.layer4 = Linear(hiddenDimensions, hiddenDimensions)
        self.layer6 = Linear(hiddenDimensions, hiddenDimensions)
        self.layer8 = Linear(hiddenDimensions, hiddenDimensions)
        self.layer10 = Linear(hiddenDimensions, outputDimensions)
        super.init()
    }

    /// Load default network from bundled resources
    public static func loadDefault() throws -> QLKNNNetwork {
        guard let resourceURL = Bundle.module.url(forResource: "qlknn_7_11_weights", withExtension: "safetensors") else {
            throw QLKNNError.modelNotFound("Default model weights not found in bundle")
        }

        return try load(weightsURL: resourceURL)
    }

    /// Load network from SafeTensors weights file path
    public static func load(weightsPath: String) throws -> QLKNNNetwork {
        let url = URL(fileURLWithPath: weightsPath)
        return try load(weightsURL: url)
    }

    /// Load network from SafeTensors weights URL
    public static func load(weightsURL: URL) throws -> QLKNNNetwork {
        // Preserve a typed, actionable error when a local weights file is missing,
        // mirroring ModelLoader.loadSafeTensors instead of surfacing an opaque MLX error.
        if weightsURL.isFileURL, !FileManager.default.fileExists(atPath: weightsURL.path) {
            throw QLKNNError.modelNotFound("Weights file not found: \(weightsURL.path)")
        }

        // Load weights directly using MLX
        let loadedWeights: [String: MLXArray]
        do {
            loadedWeights = try MLX.loadArrays(url: weightsURL)
        } catch {
            throw QLKNNError.invalidWeights("Failed to load weights from \(weightsURL.path): \(error)")
        }

        let network = QLKNNNetwork()
        let params = try makeParameters(from: loadedWeights)

        // Update network with loaded parameters
        network.update(parameters: ModuleParameters.unflattened(params))

        return network
    }

    static func makeParameters(from loadedWeights: [String: MLXArray]) throws -> [String: MLXArray] {
        var params: [String: MLXArray] = [:]

        for mapping in weightMappings {
            guard let weight = loadedWeights[mapping.weightName] else {
                throw QLKNNError.invalidWeights("Missing required weight: \(mapping.weightName)")
            }
            params[mapping.parameterName] = weight
        }

        return params
    }

    /// Forward pass
    public func callAsFunction(_ input: MLXArray) -> MLXArray {
        var x = input

        // Layer 0: Dense(10 → 133) + ReLU
        x = layer0(x)
        x = relu(x)

        // Layer 2: Dense(133 → 133) + ReLU
        x = layer2(x)
        x = relu(x)

        // Layer 4: Dense(133 → 133) + ReLU
        x = layer4(x)
        x = relu(x)

        // Layer 6: Dense(133 → 133) + ReLU
        x = layer6(x)
        x = relu(x)

        // Layer 8: Dense(133 → 133) + ReLU
        x = layer8(x)
        x = relu(x)

        // Layer 10: Dense(133 → 8) - no activation (linear output)
        x = layer10(x)

        return x
    }

    /// Predict outputs from inputs
    /// - Parameter inputs: Dictionary of input arrays [String: MLXArray]
    /// - Returns: Dictionary of output arrays [String: MLXArray]
    public func predict(_ inputs: [String: MLXArray]) throws -> [String: MLXArray] {
        // Convert inputs to 2D array [batch_size, 10]
        let batchInput = try Self.batchToInputArray(inputs)

        // Forward pass
        let outputs = self(batchInput)  // [batch_size, 8]

        // Split outputs into individual fluxes
        let outputNames = QLKNN.outputParameterNames
        var result: [String: MLXArray] = [:]

        for (idx, name) in outputNames.enumerated() {
            // Extract column idx from outputs: [batch_size, 8] -> [batch_size]
            let column = outputs[0..., idx]
            // column is already 1D, no need to squeeze
            result[name] = column
        }

        return result
    }

    /// Convert dictionary inputs to 2D array for network input
    static func batchToInputArray(_ inputs: [String: MLXArray]) throws -> MLXArray {
        let inputNames = QLKNN.inputParameterNames

        var columns: [MLXArray] = []
        for name in inputNames {
            guard let array = inputs[name] else {
                throw QLKNNError.missingParameter(name)
            }
            // Ensure shape is [batch_size, 1] for stacking
            let reshaped = reshaped(array, [-1, 1])
            columns.append(reshaped)
        }

        // Stack columns: [batch, features]
        return concatenated(columns, axis: 1)
    }
}

// MARK: - Error Types

public enum QLKNNError: Error {
    case modelNotFound(String)
    case invalidWeights(String)
    case missingParameter(String)
}
