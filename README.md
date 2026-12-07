# G.U.N: Gesture User Navigation

Control the mouse cursor with a finger gun and a normal webcam. Point your index finger to aim, fold your thumb to click. The real mouse keeps working at the same time.

SEA710 Advanced Computer Vision, Project Milestone 3, Group 6: Karim Sarif and Raghav Nareshkumar Jha (Seneca Polytechnic, Fall 2026).

## How it works

1. MediaPipe Hand Landmarker gives 21 hand points per camera frame.
2. Aim: 6 features (fingertip, direction, ray point) are mapped to a screen position by a ridge map fitted to 17 calibration targets, then smoothed with a median of 3, a One Euro filter and a dead zone.
3. Click: 16 thumb features go into a logistic regression trained on the user's own two 10 second recordings. A click needs the probability to stay above the press level for a short hold time.
4. An aim lock holds the cursor still while the click starts, and a driver thread moves the cursor about 250 times a second.

Every finished setup is saved as a labelled dataset session, and `--evaluate` recomputes all metrics offline.

## What is in this repository

| Path | What it is |
|---|---|
| `gesture_mouse.py` | The program (Windows) |
| `setup.bat`, `run.bat`, `evaluate.bat` | Windows setup and launchers |
| `mac/` | macOS port used for the evaluation runs, with double click launchers |
| `dataset/` | The 5 recorded sessions (`session_*.npz`) and labelled camera snapshots (`samples/`) |
| `results/` | `evaluation_report.txt`, `training_report.txt` and the result charts |

## Run on Windows

1. Install Python 3.12 for 64 bit Windows.
2. Double click `setup.bat` once. It creates the `gesture_env` environment and installs the packages in `requirements.txt`.
3. Double click `run.bat`. The first run opens the full screen setup. Later runs start the mouse straight away.

Options for `run.bat`: `--setup` to redo the setup, `--condition "dim light"` to label the session, `--evaluate` to compute all results from the `dataset` folder, `--camera N`, `--no-log`, `--no-preview`.

## Run on macOS

Needs Python 3.9 to 3.12 with tkinter, or conda. Open the `mac` folder and double click:

1. `1 Record - normal light.command`
2. `2 Record - dim light.command`
3. `3 Record - window behind.command`
4. `4 Evaluate.command`
5. `5 Use as mouse.command` to use it with the last setup

If the launchers do not open after downloading from GitHub, run `chmod +x mac/*.command mac/_run.sh` once in Terminal. Allow Terminal under System Settings, Privacy and Security, for both Camera and Accessibility.

The port only replaces the Windows cursor, keyboard and camera calls with macOS equivalents (Quartz events in place of SendInput). The pipeline, features, models and evaluation code are the same.

## Keys

W and S sensitivity, A and D dead zone, Q and E thumb press level, Shift start or stop, R recenter, Ctrl recalibrate aim, Space train thumb, Esc cancel (hold 2 seconds to quit).

## Results

Five sessions, one user, MacBook built in camera at 640 by 480 and 30 fps, 1512 by 982 screen, about 58 cm from the camera.

| Condition | Sessions | Click F1, ours | Click F1, distance rule | False clicks per min | Aim error px, ours | Aim error px, tip only | Targets hit |
|---|---|---|---|---|---|---|---|
| Normal room light | 2 | 48.3% | 54.8% | 15.2 | 153 | 211 | 60% |
| Dim light | 2 | 97.0% | 72.8% | 0.0 | 175 | 241 | 93% |
| Window behind | 1 | 95.5% | 95.5% | 0.0 | 128 | 203 | 87% |

The normal room light row includes one failed session where the trained detector came out inverted (F1 0.0%, 3 of 15 targets). The other normal light session alone gave F1 96.6% against 44.2% for the distance rule and 15 of 15 targets. The One Euro filter barely changed hold still shake at the tuned settings. Full numbers are in `results/evaluation_report.txt`.

## Limitations

Needs good light and the whole hand in view. All data is from one user. Left click and drag only. Long use tires the arm.

## AI use

The code was written with heavy AI assistance (Perplexity Computer, based on Claude models), and the macOS port was made with Claude. We set the requirements, tested every version on our own webcams and recorded all the data ourselves. The full disclosure is in our project report.

## Credits

MediaPipe Hands (Zhang et al., 2020), the One Euro filter (Casiez, Roussel and Vogel, 2012), OpenCV and NumPy.
