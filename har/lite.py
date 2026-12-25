"""Adapted from Gollapalli's iomt_pipeline.py builder, export and host loop.
See docs/provenance.md for changes and redistribution status.
"""

import time
import numpy as np
import tensorflow as tf


def convert(weights, calibration=None):
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(40,), batch_size=1),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(6, activation="softmax"),
        ]
    )
    model.set_weights(weights)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if calibration is not None:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = lambda: ([row[None]] for row in calibration)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = converter.inference_output_type = tf.int8
    return converter.convert()


def run(blob, x, integer):
    interpreter = tf.lite.Interpreter(model_content=blob, num_threads=1)
    interpreter.allocate_tensors()
    (inp,) = interpreter.get_input_details()
    (out,) = interpreter.get_output_details()
    details = interpreter.get_tensor_details()
    types = [d["dtype"].__name__ for d in details]
    dtype = np.int8 if integer else np.float32
    if inp["dtype"] != dtype or out["dtype"] != dtype:
        raise ValueError("Incorrect boundary dtype")
    if integer and (
        set(types) - {"int8", "int32"}
        or any(
            d["dtype"] != (np.int32 if len(d["shape"]) == 1 else np.int8)
            for d in details
        )
    ):
        raise ValueError("Expected INT8 matrices and integer biases")
    if integer:
        scale, zero = inp["quantization"]
        x = np.clip(np.rint(x / scale) + zero, -128, 127).astype("int8")

    def invoke(row):
        interpreter.set_tensor(inp["index"], row)
        interpreter.invoke()
        return interpreter.get_tensor(out["index"])

    prepared = [row[None] for row in x]
    for row in prepared[:50]:
        invoke(row)
    times = []
    for i in range(1000):
        row = prepared[i % len(x)]
        start = time.perf_counter_ns()
        invoke(row)
        times.append(time.perf_counter_ns() - start)
    probabilities = np.vstack([invoke(row) for row in prepared])
    if integer:
        scale, zero = out["quantization"]
        probabilities = (probabilities.astype("f") - zero) * scale
    return probabilities, dict(
        bytes=len(blob),
        tensors=types,
        input=inp["quantization"],
        output=out["quantization"],
        median_us=np.median(times) / 1000,
        p95_us=np.percentile(times, 95) / 1000,
    )
