#!/usr/bin/env python3

import time
import cv2
import numpy as np
import mediapipe as mp
from multiprocessing import shared_memory
import struct

# shared memory with drone control process
# enable/disable vision
CTRL_FORMAT = "i"
CTRL_SIZE = struct.calcsize(CTRL_FORMAT)
ctrl_shm = shared_memory.SharedMemory(name="vision_ctrl")

# Struct for Distance and velocity
DIST_VEL_FORMAT = "i f f f f"
DIST_VEL_SIZE = struct.calcsize(DIST_VEL_FORMAT)
dist_vel_shm = shared_memory.SharedMemory(name="dist_vel_shm")
struct.pack_into(DIST_VEL_FORMAT, dist_vel_shm.buf, 0, 0, 0.0, 0.0, 0.0, 0.0)  # Initialize
# -----------------------------
# Performance knobs
# -----------------------------
CAMERA_INDEX = 0
WIDTH, HEIGHT = 320, 240   # lower (e.g. 320x240) for Pi
FRAME_SKIP = 1             # 0 = no skip, 1 = use every 2nd frame, etc.
PIXEL_TO_METER_SCALE_X = 0.5/(WIDTH//2) # 0.5m from center to edge of frame
PIXEL_TO_METER_SCALE_Y = 0.5/(HEIGHT//2)

# -----------------------------
# Gesture / command hook
# -----------------------------


def landmarks_to_pixels(hand_landmark, image_width = WIDTH, image_height = HEIGHT):
    points = []
    x = int(hand_landmark.x * image_width)
    y = int(hand_landmark.y * image_height)
    z = int(hand_landmark.z * image_height)
    return (x, y, z)

def pixel_to_meter(pixel_coord):
    x_m = pixel_coord[0] * PIXEL_TO_METER_SCALE_X
    y_m = pixel_coord[1] * PIXEL_TO_METER_SCALE_Y
    # z_m = pixel_coord[2] * PIXEL_TO_METER_SCALE_Y  # Assuming same scale for z
    return (x_m, y_m, 0)  # Return z as 0 since we're not using it


def hand_to_coord(hand_landmarks):
    """
    hand_landmarks: list of normalized landmarks (detection_result.hand_landmarks[0])
    Replace this with your gesture/drone logic later.
    """
    # Example:
    palm_middle = hand_landmarks[9]
    pixels_XY = landmarks_to_pixels(palm_middle)
    # Convert to cartesian coords with origin at center
    pixels_XY_cart = (pixels_XY[0] - WIDTH // 2, HEIGHT // 2 - pixels_XY[1], pixels_XY[2])
    pixels_XY_cart_M = pixel_to_meter(pixels_XY_cart)
    # print(f"Palm middle at pixel: ({pixels_XY[0]},{pixels_XY[1]},{pixels_XY[2]})")
    return pixels_XY_cart,pixels_XY_cart_M


def calculate_dist_velocity(prev_coords, curr_coords, dt):
    if dt <= 0:
        return (0, 0, 0)  # avoid division by zero

    distance = (( curr_coords[0] - prev_coords[0]), curr_coords[1] - prev_coords[1], 0)  # distance in x and y, ignoring z
    velocity = (
        (distance[0] / dt),
        (distance[1] / dt),
        0  # Assuming no velocity in z direction
    )
    # print(f"Velocity: ({velocity[0]:.2f}, {velocity[1]:.2f}) \n \
    #        Distance: ({distance[0]:.2f}, {distance[1]:.2f})")
    return velocity,distance

def send_to_drone(cmdXY, prev_cmdXY, velocity):
    """
    cmdXY: tuple of (x, y, z) coordinates or commands derived from hand landmarks
    Replace this with your actual drone communication code.
    """
    print(f"Sending command to drone: {cmdXY}")
    print(f"Previous command: {prev_cmdXY}")
    print(f"Velocity: {velocity}")
# -----------------------------
# Drawing helpers (from the Colab, slightly tweaked)
# -----------------------------
mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles

MARGIN = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (88, 205, 54)  # vibrant green



def draw_landmarks_on_image(rgb_image, detection_result):
    """Draws hand landmarks + handedness text on a copy of rgb_image."""
    hand_landmarks_list = detection_result.hand_landmarks
    handedness_list = detection_result.handedness
    annotated_image = np.copy(rgb_image)

    for idx, hand_landmarks in enumerate(hand_landmarks_list):
        handedness = handedness_list[idx]

        # Draw the hand landmarks & connections.
        mp_drawing.draw_landmarks(
            annotated_image,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style(),
        )

        # Text position based on min x/y of the hand.
        height, width, _ = annotated_image.shape
        x_coordinates = [lm.x for lm in hand_landmarks]
        y_coordinates = [lm.y for lm in hand_landmarks]
        text_x = int(min(x_coordinates) * width)
        text_y = int(min(y_coordinates) * height) - MARGIN

        cv2.putText(
            annotated_image,
            handedness[0].category_name,  # "Left"/"Right"
            (text_x, text_y),
            cv2.FONT_HERSHEY_DUPLEX,
            FONT_SIZE,
            HANDEDNESS_TEXT_COLOR,
            FONT_THICKNESS,
            cv2.LINE_AA,
        )

    return annotated_image


def main():

    while True:
        # Checks for enable signal from drone control process
        print("Waiting for enable signal from drone control process...")
        enable, = struct.unpack_from(CTRL_FORMAT, ctrl_shm.buf,0)

        if not enable:
            time.sleep(0.1)
            continue

        struct.pack_into(CTRL_FORMAT, ctrl_shm.buf, 0, 0)  # reset enable signal

        cap = cv2.VideoCapture(CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

        if not cap.isOpened():
            raise RuntimeError("Could not open webcam")

        BaseOptions = mp.tasks.BaseOptions
        Vision = mp.tasks.vision
        HandLandmarker = Vision.HandLandmarker
        HandLandmarkerOptions = Vision.HandLandmarkerOptions
        RunningMode = Vision.RunningMode

        # TODO: set this to your actual .task model path
        MODEL_PATH = "hand_landmarker.task"

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=RunningMode.VIDEO,
            num_hands=1,                  # limit to 1 hand (performance)
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        landmarker = HandLandmarker.create_from_options(options)

        prev_t = time.time()
        frame_id = 0

        print("Press 'q' to quit.")

        cmdXY = (0, 0) 
        cmdXY_M = (0, 0) 
        prev_cmdXY = (0, 0)

        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                print("Failed to read frame")
                break

            frame_id += 1
            if FRAME_SKIP and (frame_id % (FRAME_SKIP + 1)):
                continue

            # Convert BGR -> RGB for MediaPipe
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=frame_rgb,
            )

            timestamp_ms = int(time.time() * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            

            if result.hand_landmarks:
                # Use the first hand for now
                first_hand = result.hand_landmarks[0]
                cmdXY,cmdXY_M = hand_to_coord(first_hand)
                current_time = time.time()
                dt = current_time - prev_t
                prev_t = current_time
                velocity, distance = calculate_dist_velocity(prev_cmdXY, cmdXY_M, dt)
                # send_to_drone(cmdXY_M,prev_cmdXY, velocity)
                struct.pack_into(DIST_VEL_FORMAT, dist_vel_shm.buf, 0, 1, velocity[0], velocity[1], distance[0], distance[1])

                # Draw landmarks & handedness on the RGB image
                frame_rgb_annot = draw_landmarks_on_image(frame_rgb, result)
            else:
                struct.pack_into(DIST_VEL_FORMAT, dist_vel_shm.buf, 0, 0, 0.0, 0.0, 0.0, 0.0)  # No hand detected
                frame_rgb_annot = frame_rgb

            # FPS overlay
            now = time.time()
            fps = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now

            cv2.putText(
                frame_rgb_annot,
                f"CMD: {cmdXY_M[0]:.2f},{cmdXY_M[1]:.2f}  FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            # Convert back to BGR for OpenCV display
            frame_bgr_annot = cv2.cvtColor(frame_rgb_annot, cv2.COLOR_RGB2BGR)
            cv2.imshow("HandLandmarker + drawing_utils", frame_bgr_annot)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            
            prev_cmdXY = cmdXY_M

        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
