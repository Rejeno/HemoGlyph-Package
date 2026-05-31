# HemoGlyph 🩸

**A Portable Device for Non-Invasive Fingerprint-Based Blood Group Classification Using Machine Learning**

> Balogo Jr., Regino Z. • Gumacal, Rhazel Jay V. • Panique, Christian Angelo R. • Torre, Jephone Israel Jireh S.
> 
> College of Information and Communications Technology
> West Visayas State University, La Paz, Iloilo City, Philippines | June 2026

---

## Table of Contents

- [Introduction](#introduction)
- [System Architecture](#system-architecture)
- [Hardware Components](#hardware-components)
- [Software Requirements](#software-requirements)
- [Dependencies](#dependencies)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Running the Program](#running-the-program)
- [How It Works](#how-it-works)
- [Model Performance](#model-performance)
- [Known Limitations](#known-limitations)
- [Disclaimer](#disclaimer)
- [Contact](#contact)

---

## Introduction

Traditional ABO blood group determination relies on invasive serological procedures requiring trained personnel, laboratory infrastructure, and blood extraction. These methods are impractical in emergency scenarios, rural healthcare, and resource-limited settings where speed and accessibility are critical.

**HemoGlyph** addresses this challenge by leveraging the unique **dermatoglyphic patterns** of human fingerprints as a non-invasive proxy for blood group classification. The device combines a **Raspberry Pi 4**, a **Secugen HU22 Pro 20** fingerprint scanner, and an **OLED display** within a battery-powered protective casing.

A **Convolutional Neural Network (CNN)** trained on localized fingerprint data processes each scan and predicts the user's ABO blood group (A, B, AB, or O) in real time — **no blood sample required.**

The system achieved **89% accuracy** on public dataset testing, and approximately **79% accuracy** on a localized dataset using the left thumb.

---

## System Architecture

```
Fingerprint Scanner (Secugen HU22 Pro 20)
        │
        ▼
  Image Capture (RAW 300×400 px)
        │
        ▼
  Quality Check (SGFPLib)
        │
        ▼
  Preprocessing Pipeline
  ├── Grayscale Conversion
  ├── Gaussian Blur (noise reduction)
  ├── Adaptive Thresholding
  ├── Masked Processing
  └── Fingerprint Enhancement
        │
        ▼
  CNN Model Inference (TFLite)
        │
        ▼
  OLED Display → Blood Group Result (A / B / AB / O)
```

---

## Hardware Components

| Component | Model | Purpose |
|---|---|---|
| Single-board Computer | Raspberry Pi 4 Model B | Main processing unit; runs CNN model and manages all operations |
| Fingerprint Scanner | Secugen HU22 Pro 20 | Captures high-quality biometric fingerprint images via USB |
| Display | SSD1306 OLED (128×64, I2C) | Shows prompts and predicted blood group result |
| Buzzer | Active Buzzer (GPIO 27) | Provides audio feedback at each stage |
| Power Supply | Battery-powered protective case | Enables portable, off-grid operation |

### GPIO Pin Configuration

| Pin (BCM) | Component |
|---|---|
| GPIO 27 | Active Buzzer |
| I2C (SDA/SCL) | SSD1306 OLED Display (address `0x3C`) |
| USB Port | Secugen HU22 Pro 20 |

---

## Software Requirements

- **Operating System:** Raspberry Pi OS (64-bit recommended)
- **Python:** 3.9+
- **Model File:** `model.tflite` (pre-trained CNN, must be placed in the project root)

---

## Dependencies

Install all Python dependencies with:

```bash
pip install -r requirements.txt
```

### `requirements.txt`

```
numpy
opencv-python
tflite-runtime
fingerprint-enhancer
luma.oled
Pillow
RPi.GPIO
pysgfplib
```

> **Note:** `pysgfplib` is the Python binding for the SecuGen SGFPLIB SDK. You must separately install the SecuGen Linux SDK and ensure the device driver is loaded before running the program. Refer to the [SecuGen developer documentation](https://secugen.com/products/sdk/) for setup instructions.

---

## Project Structure

```
hemoglyph/
├── main.py                  # Main program entry point
├── model.tflite             # Pre-trained CNN model (not included in repo — see note)
├── requirements.txt         # Python dependencies
├── README.md                # This file
├── DISCLAIMER.md            # Usage disclaimer
└── docs/
    ├── HemoGlyph_User_Manual.pdf
    └── hardware_setup.md    # (optional: wiring diagram notes)
```

> **Important:** The `model.tflite` file is **not included** in this repository due to file size. Contact the development team to obtain the trained model file.

---

## Setup & Installation

### 1. Clone or copy the project

```bash
git clone https://github.com/your-repo/hemoglyph.git
cd hemoglyph
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Install the SecuGen SGFPLIB SDK

Follow the SecuGen Linux SDK installation guide. Ensure the Secugen HU22 Pro 20 is recognized:

```bash
lsusb  # Should list the SecuGen device
```

### 4. Place the model file

Copy `model.tflite` into the project root directory.

### 5. Verify I2C is enabled

```bash
sudo raspi-config
# Navigate to: Interface Options → I2C → Enable
```

Confirm the OLED is detected:

```bash
i2cdetect -y 1
# Should show address 0x3C
```

---

## Running the Program

```bash
python main.py
```

The device will:
1. Beep once and display the **HemoGlyph splash screen**
2. Prompt `"Place Finger"` on the OLED
3. Wait for a valid fingerprint (quality > 50, 30-second timeout)
4. Process the fingerprint through the CNN pipeline
5. Display the predicted **blood group (A, B, AB, or O)** for 3.5 seconds
6. Loop back for the next scan

Press `Ctrl+C` to terminate the program safely.

---

## How It Works

### Fingerprint Preprocessing Pipeline

1. **Grayscale Conversion** — Ensures consistent single-channel input.
2. **Resizing** — Scales the captured image to the CNN's expected input dimensions.
3. **Masked Processing (`applymaskedprocessing`)** — Applies adaptive Gaussian thresholding and a binary mask to isolate the fingerprint region from the background.
4. **Fingerprint Enhancement (`enhancefingerprint`)** — Uses `fingerprint_enhancer` to sharpen ridge details. Falls back to the original image if enhancement fails or produces invalid output.
5. **Normalization** — Pixel values scaled to `[0.0, 1.0]`.
6. **Tensor Formatting** — Image reshaped to `(1, H, W, 1)` for TFLite inference.

### CNN Inference

The TFLite model outputs a probability distribution over four classes:

| Index | Class |
|---|---|
| 0 | A |
| 1 | AB |
| 2 | B |
| 3 | O |

The class with the highest probability is returned as the predicted blood group.

---

## Model Performance

| Evaluation | Accuracy |
|---|---|
| Public dataset testing | ~89% |
| Localized dataset (left thumb) | ~79% |

- The model was primarily validated using **left thumb** fingerprints.
- Using other fingers may produce less reliable predictions.
- The ISO 9241-11 usability evaluation yielded a user rating of **4.1 / 5.0**.

---

## Known Limitations

- **ABO only** — Rh factor (positive/negative) is not detected in this version.
- **Left thumb optimized** — Model accuracy is highest for left thumb scans.
- **Screening tool only** — Results must be confirmed with certified laboratory blood typing before any clinical or medical decision.
- **Not CE/FDA approved** — This is a research prototype and has not undergone regulatory approval for clinical deployment.

---

## Disclaimer

> This device is a **research prototype** developed as an undergraduate thesis project. It is **not intended for clinical use** and should **not** replace certified laboratory blood typing procedures. See [DISCLAIMER.md](DISCLAIMER.md) for full terms.

---

## Contact

| Name | Email | Role |
|---|---|---|
| Balogo Jr., Regino Z. | Regino.Balogo@wvsu.edu.ph | Lead Developer |
| Gumacal, Rhazel Jay V. | RhazelJay.Gumacal@wvsu.edu.ph | ML Engineer |
| Panique, Christian Angelo R. | ChristianAngelo.Panique@wvsu.edu.ph | Hardware Engineer |
| Torre, Jephone Israel Jireh S. | JephoneIsrael.Torre@wvsu.edu.ph | Software Engineer |

**Adviser:** Dr. Frank I. Elijorde
College of Information and Communications Technology
West Visayas State University, La Paz, Iloilo City, Philippines
