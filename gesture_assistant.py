
import cv2
import mediapipe as mp
import csv
import os
import time
from datetime import datetime
import pyttsx3


# =========================================================
# CONFIGURATION
# =========================================================

CAMERA_ID = 0

CSV_FILE = "gesture_logs.csv"

COOLDOWN = 5

CONFIRMATION_FRAMES = 8

MAX_HISTORY = 6


# =========================================================
# MEDIAPIPE INITIALIZATION
# =========================================================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)


# =========================================================
# TEXT TO SPEECH
# =========================================================

engine = pyttsx3.init()

engine.setProperty("rate", 150)


# =========================================================
# CAMERA
# =========================================================

cap = cv2.VideoCapture(CAMERA_ID)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


# =========================================================
# CSV LOGGING
# =========================================================

if not os.path.exists(CSV_FILE):

    with open(CSV_FILE, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                "Time",
                "Gesture",
                "Confidence",
                "Message"
            ]
        )


# =========================================================
# GLOBAL VARIABLES
# =========================================================

last_action_time = 0

previous_gesture = ""

gesture_counter = 0

gesture_history = []


# =========================================================
# GESTURE INFORMATION
# =========================================================

GESTURE_MESSAGES = {

    "OPEN PALM":
        "Emergency assistance requested",

    "THUMBS UP":
        "I am safe",

    "TWO FINGERS":
        "Please assist me",

    "INDEX FINGER":
        "I need help",

    "THREE FINGERS":
        "I need water or food",

    "OK SIGN":
        "Confirmed",

    "FIST":
        "Alert cancelled",

    "UNKNOWN":
        "Unknown gesture"
}


# =========================================================
# SPEAK FUNCTION
# =========================================================

def speak(message):

    try:

        engine.say(message)

        engine.runAndWait()

    except Exception as e:

        print("Voice error:", e)


# =========================================================
# LOG FUNCTION
# =========================================================

def log_gesture(gesture, confidence, message):

    current_time = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    with open(
        CSV_FILE,
        "a",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                current_time,
                gesture,
                f"{confidence:.0f}%",
                message
            ]
        )


# =========================================================
# DISTANCE FUNCTION
# =========================================================

def distance(point1, point2):

    return (
        (point1.x - point2.x) ** 2
        +
        (point1.y - point2.y) ** 2
    ) ** 0.5


# =========================================================
# GESTURE DETECTION
# =========================================================

def detect_gesture(hand_landmarks):

    landmarks = hand_landmarks.landmark


    # -----------------------------------------------------
    # LANDMARKS
    # -----------------------------------------------------

    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]

    index_tip = landmarks[8]
    index_pip = landmarks[6]

    middle_tip = landmarks[12]
    middle_pip = landmarks[10]

    ring_tip = landmarks[16]
    ring_pip = landmarks[14]

    pinky_tip = landmarks[20]
    pinky_pip = landmarks[18]


    # -----------------------------------------------------
    # FINGER STATES
    # -----------------------------------------------------

    index_up = index_tip.y < index_pip.y

    middle_up = middle_tip.y < middle_pip.y

    ring_up = ring_tip.y < ring_pip.y

    pinky_up = pinky_tip.y < pinky_pip.y


    # Thumb condition

    thumb_up = thumb_tip.y < thumb_ip.y


    # Count fingers

    fingers_up = sum(
        [
            index_up,
            middle_up,
            ring_up,
            pinky_up
        ]
    )


    # =====================================================
    # OPEN PALM
    # =====================================================

    if fingers_up == 4:

        return "OPEN PALM", 95


    # =====================================================
    # THREE FINGERS
    # =====================================================

    if (
        index_up
        and middle_up
        and ring_up
        and not pinky_up
    ):

        return "THREE FINGERS", 90


    # =====================================================
    # TWO FINGERS
    # =====================================================

    if (
        index_up
        and middle_up
        and not ring_up
        and not pinky_up
    ):

        return "TWO FINGERS", 92


    # =====================================================
    # INDEX FINGER
    # =====================================================

    if (
        index_up
        and not middle_up
        and not ring_up
        and not pinky_up
    ):

        return "INDEX FINGER", 90


    # =====================================================
    # THUMBS UP
    # =====================================================

    if (
        thumb_up
        and fingers_up == 0
    ):

        return "THUMBS UP", 90


    # =====================================================
    # OK SIGN
    # =====================================================

    thumb_index_distance = distance(
        thumb_tip,
        index_tip
    )

    if (
        thumb_index_distance < 0.08
        and middle_up
        and ring_up
        and pinky_up
    ):

        return "OK SIGN", 90


    # =====================================================
    # FIST
    # =====================================================

    if fingers_up == 0 and not thumb_up:

        return "FIST", 90


    return "UNKNOWN", 40


# =========================================================
# ADD HISTORY
# =========================================================

def add_history(gesture, confidence):

    current_time = datetime.now().strftime(
        "%H:%M:%S"
    )

    history_item = (
        f"{current_time}  "
        f"{gesture}  "
        f"{confidence:.0f}%"
    )

    gesture_history.insert(
        0,
        history_item
    )

    if len(gesture_history) > MAX_HISTORY:

        gesture_history.pop()


# =========================================================
# DRAW DASHBOARD
# =========================================================

def draw_dashboard(
    frame,
    gesture,
    confidence,
    message,
    status
):

    height, width, _ = frame.shape


    # -----------------------------------------------------
    # TOP BAR
    # -----------------------------------------------------

    cv2.rectangle(
        frame,
        (0, 0),
        (width, 115),
        (30, 30, 30),
        -1
    )


    cv2.putText(
        frame,
        "AI GESTURE ASSISTANT",
        (25, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Gesture: {gesture}",
        (25, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Confidence: {confidence:.0f}%",
        (25, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


    # -----------------------------------------------------
    # RIGHT INFORMATION PANEL
    # -----------------------------------------------------

    panel_x = width - 370

    cv2.rectangle(
        frame,
        (panel_x, 130),
        (width - 15, height - 20),
        (40, 40, 40),
        -1
    )


    cv2.putText(
        frame,
        "STATUS",
        (panel_x + 20, 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        status,
        (panel_x + 20, 200),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        "MESSAGE",
        (panel_x + 20, 245),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    # Split long message

    words = message.split()

    line = ""

    y = 280

    for word in words:

        test_line = line + word + " "

        if len(test_line) > 28:

            cv2.putText(
                frame,
                line,
                (panel_x + 20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            y += 28

            line = word + " "

        else:

            line = test_line


    if line:

        cv2.putText(
            frame,
            line,
            (panel_x + 20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )


    # -----------------------------------------------------
    # HISTORY
    # -----------------------------------------------------

    y = 380

    cv2.putText(
        frame,
        "RECENT EVENTS",
        (panel_x + 20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


    y += 30

    for item in gesture_history:

        cv2.putText(
            frame,
            item,
            (panel_x + 20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (220, 220, 220),
            1
        )

        y += 24


    # -----------------------------------------------------
    # BOTTOM HELP
    # -----------------------------------------------------

    cv2.putText(
        frame,
        "Q = Quit",
        (25, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )


# =========================================================
# MAIN LOOP
# =========================================================

while True:

    ret, frame = cap.read()


    if not ret:

        print("Could not access camera.")

        break


    # Mirror image

    frame = cv2.flip(frame, 1)


    # RGB conversion

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # MediaPipe

    result = hands.process(
        rgb_frame
    )


    # Default values

    current_gesture = "NO HAND"

    confidence = 0

    message = "Show a hand gesture"

    status = "READY"


    # =====================================================
    # HAND DETECTED
    # =====================================================

    if result.multi_hand_landmarks:

        detected_gestures = []


        for hand_landmarks in result.multi_hand_landmarks:


            # Draw landmarks

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )


            # Detect gesture

            detected_gesture, detected_confidence = (
                detect_gesture(hand_landmarks)
            )


            detected_gestures.append(
                (
                    detected_gesture,
                    detected_confidence
                )
            )


        # -------------------------------------------------
        # USE FIRST HAND
        # -------------------------------------------------

        current_gesture = detected_gestures[0][0]

        confidence = detected_gestures[0][1]


        # -------------------------------------------------
        # TWO HANDS
        # -------------------------------------------------

        if len(detected_gestures) == 2:

            current_gesture = "TWO HANDS"

            confidence = 95

            message = "Two hands detected"

            status = "MULTI-HAND MODE"


        else:

            message = GESTURE_MESSAGES.get(
                current_gesture,
                "Unknown gesture"
            )


        # =================================================
        # GESTURE CONFIRMATION
        # =================================================

        if current_gesture == previous_gesture:

            gesture_counter += 1

        else:

            previous_gesture = current_gesture

            gesture_counter = 1


        # -------------------------------------------------
        # CONFIRMED GESTURE
        # -------------------------------------------------

        if gesture_counter >= CONFIRMATION_FRAMES:

            current_time = time.time()


            # Check cooldown

            if (
                current_time - last_action_time
                > COOLDOWN
            ):

                if current_gesture != "UNKNOWN":

                    add_history(
                        current_gesture,
                        confidence
                    )


                    log_gesture(
                        current_gesture,
                        confidence,
                        message
                    )


                    # Voice feedback

                    if current_gesture == "OPEN PALM":

                        speak(
                            "Emergency assistance requested"
                        )

                        status = "EMERGENCY"


                    elif current_gesture == "THUMBS UP":

                        speak(
                            "You are marked as safe"
                        )

                        status = "SAFE"


                    elif current_gesture == "TWO FINGERS":

                        speak(
                            "Assistance requested"
                        )

                        status = "ASSISTANCE"


                    elif current_gesture == "INDEX FINGER":

                        speak(
                            "Help requested"
                        )

                        status = "HELP"


                    elif current_gesture == "THREE FINGERS":

                        speak(
                            "Water or food requested"
                        )

                        status = "REQUEST"


                    elif current_gesture == "OK SIGN":

                        speak(
                            "Confirmed"
                        )

                        status = "CONFIRMED"


                    elif current_gesture == "FIST":

                        speak(
                            "Alert cancelled"
                        )

                        status = "CANCELLED"


                    last_action_time = current_time


    else:

        previous_gesture = ""

        gesture_counter = 0


    # =====================================================
    # DRAW UI
    # =====================================================

    draw_dashboard(
        frame,
        current_gesture,
        confidence,
        message,
        status
    )


    # =====================================================
    # SHOW WINDOW
    # =====================================================

    cv2.imshow(
        "AI Gesture-Based Assistive Communication",
        frame
    )


    # =====================================================
    # QUIT
    # =====================================================

    key = cv2.waitKey(1) & 0xFF


    if key == ord("q"):

        break


# =========================================================
# CLEANUP
# =========================================================

cap.release()

cv2.destroyAllWindows()

hands.close()

try:

    engine.stop()

except:

    pass


print("\n====================================")
print("AI Gesture Assistant Closed")
print("====================================")
print("Gesture logs saved to:")

print(CSV_FILE)
