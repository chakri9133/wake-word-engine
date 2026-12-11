# Sirena Wake Word

Train and run custom wake-word detectors locally, from a desktop application to an ESP32. Sirena Wake Word includes a Python training and inference toolkit, a browser-based training studio, a Swift client, and an ESP-IDF component.

## Highlights

- **Local detection:** streaming ONNX inference without sending microphone audio to a server.
- **Custom phrases:** train a standard model and optionally export a compact micro model.
- **Multiple platforms:** Python, iOS and macOS with Swift, and ESP32 with TensorFlow Lite Micro.
- **Training studio:** use a local browser interface to prepare and train a wake word.
- **Ready-made models:** start with the included Sirena and Namaste models.

## Included models

| Model | Format | Purpose |
| --- | --- | --- |
| [hey_sirena.onnx](models/hey_sirena.onnx) | ONNX | Standard Sirena detector for Python and Swift |
| [hey_sirena_micro.tflite](models/hey_sirena_micro.tflite) | TFLite | Compact Sirena detector for ESP32 |
| [namaste.onnx](models/namaste.onnx) | ONNX | Standard Namaste detector |
| [namaste_micro.onnx](models/namaste_micro.onnx) | ONNX | Compact Namaste model |
| [namaste_micro.tflite](models/namaste_micro.tflite) | TFLite | Compact Namaste model for ESP32 |

Model thresholds should be evaluated and adjusted for your microphone and environment. Training also uses pretrained encoders and other resources that are downloaded separately; see the [training guide](client/python/TRAINING.md).

## Get started

Install [uv](https://docs.astral.sh/uv/) and Python 3.11 or later. From the project directory:

```powershell
uv sync
uv run python client/web/server.py
```

Open **http://127.0.0.1:8765/**. The studio page can start without training dependencies. Training requires the training extra and local voice models:

```powershell
uv sync --extra train
uv run python client/web/server.py
```

For TFLite export, install the `tflite` extra instead. Training requires suitable compute and additional resources; see the [training guide](client/python/TRAINING.md) for requirements and options.

## Python inference

Use the included standard ONNX model with the Python client:

```python
from sirena.wakeword import WakeWordModel

model = WakeWordModel(models=["models/hey_sirena.onnx"])

# Feed mono audio chunks at 16 kHz (int16 or float32).
scores = model.predict(audio_chunk)
if scores["hey_sirena"] > 0.5:
    print("Wake word detected")
    model.reset()
```

See the [Python client guide](client/python/README.md) for microphone listening, audio clips, and multiple models. `audio_chunk` is supplied by your audio input.

## Train a custom phrase

From the project directory, with the training dependencies and required resources installed:

```powershell
uv run sirena-wakeword setup --wakeword "hey robot" --eval
uv run sirena-wakeword train --wakeword "hey robot" --type standard
uv run sirena-wakeword eval --wakeword "hey robot"
```

To train a micro model, use `--type micro`. See the [training guide](client/python/TRAINING.md) for speech samples, configuration, multilingual phrases, evaluation, and export.

## Platform guides

| Platform | Guide |
| --- | --- |
| Python | [Client and examples](client/python/README.md) · [Training](client/python/TRAINING.md) |
| Swift | [Swift client](client/swift/README.md) · [iOS and macOS demo](client/swift/Example/README.md) |
| ESP32 | [ESP-IDF component and microphone example](client/esp32/README.md) |

## Project structure

```text
client/python/   Python inference, training, tests, and examples
client/web/      Local browser-based training studio
client/swift/    Swift client and example application
client/esp32/    ESP-IDF component and microphone example
models/          Included wake-word models
```

## Development

```powershell
uv sync --extra tflite
uv run pytest
uv run ruff check .
uv run mypy -p sirena.wakeword -p sirena.wakeword_train
swift test
```

## License and attribution

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution and third-party notices.
