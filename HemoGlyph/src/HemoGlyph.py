import time
import numpy as np
import cv2
from ctypes import create_string_buffer, c_uint32, byref
from pysgfplib import PYSGFPLib, SGFDxErrorCode, SGFDxDeviceName
import tflite_runtime.interpreter as tflite
import fingerprint_enhancer
from luma.core.interface.serial import i2c
from luma.oled.device import ssd1306
from PIL import Image, ImageDraw, ImageFont
import RPi.GPIO as GPIO

# ----------- Constants and Configs -----------

I2C_ADDRESS = 0x3C
BUZZER_PIN = 27

IMG_WIDTH = 300
IMG_HEIGHT = 400
IMG_SIZE = IMG_WIDTH * IMG_HEIGHT

CLASSES = ['A', 'AB', 'B', 'O']

font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
font_prompt = ImageFont.truetype(font_path, 20)
font_large = ImageFont.truetype(font_path, 40)
font_splash_line1 = ImageFont.truetype(font_path, 22)
font_splash_line2 = ImageFont.truetype(font_path, 24)
font_processing = ImageFont.truetype(font_path, 18)

# ----------- Setup OLED & Buzzer -----------

serial = i2c(port=1, address=I2C_ADDRESS)
device = ssd1306(serial)

GPIO.setwarnings(False)
GPIO.setmode(GPIO.BCM)
GPIO.setup(BUZZER_PIN, GPIO.OUT, initial=GPIO.HIGH)  # Buzzer off initially

def beep(times=1, low_ms=150, gap_ms=150):
    for _ in range(times):
        GPIO.output(BUZZER_PIN, GPIO.LOW)
        time.sleep(low_ms / 1000.0)
        GPIO.output(BUZZER_PIN, GPIO.HIGH)
        time.sleep(gap_ms / 1000.0)
    GPIO.output(BUZZER_PIN, GPIO.HIGH)

def display_center_lines(lines, font, spacing_scale=1.4):
    image = Image.new('1', (device.width, device.height))
    draw = ImageDraw.Draw(image)
    bboxA = draw.textbbox((0, 0), "A", font=font)
    base_h = bboxA[3] - bboxA[1]
    line_h = int(base_h * spacing_scale)
    total_h = line_h * len(lines)
    y = (device.height - total_h) // 2
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        w = bbox[2] - bbox[0]
        x = (device.width - w) // 2
        draw.text((x, y), line, font=font, fill=255)
        y += line_h
    device.display(image)

def display_center(text, font):
    image = Image.new('1', (device.width, device.height))
    draw = ImageDraw.Draw(image)
    bbox = draw.textbbox((0, 0), text, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = (device.width - w) // 2
    y = (device.height - h) // 2
    draw.text((x, y), text, font=font, fill=255)
    device.display(image)

def display_splash():
    display_center_lines(["Hemo", "Glyph"], font_splash_line1, spacing_scale=1.2)

def display_processing():
    display_center_lines(["Processing..."], font_processing, spacing_scale=1.1)

# ----------- Load TFLite Model -----------

interpreter = tflite.Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# ----------- Fingerprint Image Processing -----------

def applymaskedprocessing(image):
    ret, binarymask = cv2.threshold(image, 180, 255, cv2.THRESH_BINARY_INV)
    blurred = cv2.GaussianBlur(image, (3,3), 0.5)
    threshold = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 15, 😎
    enhancedfingerprint = cv2.bitwise_and(threshold, threshold, mask=binarymask)
    background = cv2.bitwise_and(image, image, mask=cv2.bitwise_not(binarymask))
    finalimage = cv2.add(enhancedfingerprint, background)
    if np.std(finalimage) < 5:
        print("⚠️ Masked processing resulted in low variation, using original")
        return image
    return finalimage

def enhancefingerprint(image):
    try:
        enhanced = fingerprint_enhancer.enhance_fingerprint(image)
        if enhanced is not None and np.std(enhanced) > 0:
            return (enhanced * 255).astype(np.uint8)
        else:
            print("⚠️ Enhancement returned invalid result, using original")
            return image
    except Exception as e:
        print(f"⚠️ Error during fingerprint enhancement: {e}")
        return image

def preprocessfingerprint(imagearray):
    if len(imagearray.shape) == 3:
        imagearray = cv2.cvtColor(imagearray, cv2.COLOR_BGR2GRAY)

    input_shape = interpreter.get_input_details()[0]['shape']
    expected_height = input_shape[1]
    expected_width = input_shape[2]
    print(f"Model expects input shape: {input_shape}")

    imageresized = cv2.resize(imagearray, (expected_width, expected_height))
    print(f"Resized image shape: {imageresized.shape}")

    maskedprocessed = applymaskedprocessing(imageresized)
    enhancedimage = enhancefingerprint(maskedprocessed)
    normalized = enhancedimage.astype(np.float32) / 255.0

    inputimage = np.expand_dims(normalized, axis=0)  # batch dim
    inputimage = np.expand_dims(inputimage, axis=-1)  # channel dim
    print(f"Model input tensor shape: {inputimage.shape}")
    return inputimage, enhancedimage

def classifyfingerprint(inputtensor):
    interpreter.set_tensor(input_details[0]['index'], inputtensor)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])
    pred_index = np.argmax(output_data)
    confidence = output_data[0][pred_index] * 100
    return CLASSES[pred_index], confidence

def get_fingerprint_quality(sgfplib, img):
    quality = c_uint32()
    result = sgfplib.GetImageQuality(IMG_WIDTH, IMG_HEIGHT, img, byref(quality))
    if result != SGFDxErrorCode.SGFDX_ERROR_NONE:
        return 0
    return quality.value

# ----------- Main Program Loop -----------

def main():
    sgfplib = PYSGFPLib()

    if sgfplib.Create() != SGFDxErrorCode.SGFDX_ERROR_NONE:
        print("Failed to create SecuGen library")
        return
    if sgfplib.Init(SGFDxDeviceName.SG_DEV_FDU08) != SGFDxErrorCode.SGFDX_ERROR_NONE:
        print("Failed to initialize device")
        return
    if sgfplib.OpenDevice(0) != SGFDxErrorCode.SGFDX_ERROR_NONE:
        print("Failed to open device")
        return

    # Startup beep and display device name with smaller font
    beep(times=1)
    display_splash()
    time.sleep(2)

    try:
        while True:
            # Show prompt on OLED
            display_center_lines(["Place", "Finger"], font_prompt, spacing_scale=1.4)

            sgfplib.SetLedOn(True)
            print("Please put your finger on the scanner...")

            finger_detected = False
            timeout = time.time() + 30
            img_buffer = create_string_buffer(IMG_SIZE)

            while time.time() < timeout and not finger_detected:
                result = sgfplib.GetImage(img_buffer)
                if result == SGFDxErrorCode.SGFDX_ERROR_NONE:
                    img_np = np.frombuffer(img_buffer, dtype=np.uint8).reshape((IMG_HEIGHT, IMG_WIDTH))
                    quality = get_fingerprint_quality(sgfplib, img_buffer)
                    if quality > 50:
                        finger_detected = True
                    else:
                        time.sleep(0.2)
                else:
                    time.sleep(0.2)

            sgfplib.SetLedOn(False)

            if not finger_detected:
                print("No valid fingerprint detected, please try again.")
                continue

            # Show processing on OLED while preprocessing
            display_processing()
            beep(times=1)  # beep after capture
            print("Fingerprint captured. Processing...")

            input_tensor, _ = preprocessfingerprint(img_np)
            blood_group, confidence = classifyfingerprint(input_tensor)

            beep(times=1)  # beep after result
            print(f"Detected Blood Group: {blood_group} with confidence {confidence:.2f}%")

            display_center(blood_group, font_large)
            time.sleep(3.5)  # display result on OLED

            beep(times=1)  # beep before next loop

    except KeyboardInterrupt:
        print("Program terminated by user.")

    finally:
        GPIO.output(BUZZER_PIN, GPIO.HIGH)  # Ensure buzzer off
        GPIO.cleanup()
        sgfplib.CloseDevice()
        sgfplib.Terminate()

if _name_ == "_main_":
    main()