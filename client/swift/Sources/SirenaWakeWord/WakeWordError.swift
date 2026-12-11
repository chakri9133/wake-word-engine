// Copyright 2026 Sirena, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

import Foundation

/// Errors raised by ``WakeWordModel`` and ``WakeWordListener``.
public enum WakeWordError: Error, LocalizedError, Sendable {
    /// No model file at the given URL.
    case classifierNotFound(url: URL)
    /// The file is not a streaming wake word model (v1 classifiers are not supported).
    case notStreamingModel(url: URL)
    /// The model did not return an expected output.
    case modelOutputMissing(key: String)
    /// The sample rate cannot be resampled to 16 kHz.
    case unsupportedSampleRate(rate: UInt32)
    /// Resampling failed.
    case resamplingFailed(underlying: Error?)
    /// ONNX Runtime failed.
    case runtimeFailure(underlying: Error)
    /// The listener is not running (stopped, or never started).
    case listenerStopped

    public var errorDescription: String? {
        switch self {
        case .classifierNotFound(let url):
            return "SirenaWakeWord: model not found at \(url.path)."
        case .notStreamingModel(let url):
            return "SirenaWakeWord: \(url.lastPathComponent) is not a streaming wake word model "
                + "(v1 classifier models are not supported; retrain with sirena-wakeword train)."
        case .modelOutputMissing(let key):
            return "SirenaWakeWord: model output '\(key)' missing."
        case .unsupportedSampleRate(let rate):
            return "SirenaWakeWord: sample rate \(rate) Hz cannot be resampled to 16 kHz."
        case .resamplingFailed(let underlying):
            return "SirenaWakeWord: resampling failed\(underlying.map { " (\($0))" } ?? "")."
        case .runtimeFailure(let underlying):
            return "SirenaWakeWord: ONNX Runtime error (\(underlying))."
        case .listenerStopped:
            return "SirenaWakeWord: the listener is not running."
        }
    }
}
