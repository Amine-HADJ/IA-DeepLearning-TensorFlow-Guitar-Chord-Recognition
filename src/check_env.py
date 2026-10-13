"""Environment check. Run from the repository root:  python -m src.check_env"""

import platform


def main() -> None:
    print("Python:", platform.python_version())

    import numpy
    import tensorflow as tf
    import librosa
    import mirdata

    print("NumPy:", numpy.__version__)
    print("TensorFlow:", tf.__version__,
          "| devices:", [d.device_type for d in tf.config.list_physical_devices()])
    print("librosa:", librosa.__version__)
    print("mirdata:", mirdata.__version__)

    # Initialise the GuitarSet loader without downloading anything yet.
    from src.config import GUITARSET_DIR
    guitarset = mirdata.initialize("guitarset", data_home=str(GUITARSET_DIR))
    print("GuitarSet downloadable parts:", list(guitarset.remotes))

    # Check the Python <-> SWI-Prolog bridge with a trivial query.
    from pyswip import Prolog
    prolog = Prolog()
    print("Prolog: 2 + 3 =", list(prolog.query("X is 2 + 3"))[0]["X"])

    # List audio inputs: the Focusrite should appear here when plugged in.
    import sounddevice as sd
    print("Audio input devices:")
    for index, device in enumerate(sd.query_devices()):
        if device["max_input_channels"] > 0:
            print(f"  [{index}] {device['name']} ({device['max_input_channels']} inputs)")

    print("Environment OK.")


if __name__ == "__main__":
    main()
