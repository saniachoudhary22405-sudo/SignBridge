# Hand Gesture Recognition System for Deaf and Mute People

A real-time AI-assisted hand gesture recognition system focused on
temporal stability, confidence-aware decision making, unknown gesture
rejection, personalization, and reliability measurement.

## Development auto-reload

Run the Flask app with `python app.py`; it restarts automatically when Python
files change.

The standalone webcam runner needs a process watcher instead. Install the
development-only watcher and run it from the project root:

```powershell
python -m pip install watchfiles
python -m watchfiles --filter python "python -m src.main" src
```