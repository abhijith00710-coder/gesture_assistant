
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

HOLD_DURATION = 4.0  # Gesture must remain stable for 4 seconds

GESTURE_CHANGE_TOLERANCE = 0.25  # Ignore very brief detection flicker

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

candidate_gesture = ""
candidate_since = 0.0
candidate_confidence = 0

pending_gesture = ""
pending_since = 0.0

action_triggered = False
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
    status,
    hold_progress=0.0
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

    cv2.putText(
        frame,
        f"Hold: {min(hold_progress, HOLD_DURATION):.1f}/{HOLD_DURATION:.0f}s",
        (330, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 220, 255),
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

STATUS_MESSAGES = {
    "OPEN PALM": "EMERGENCY",
    "THUMBS UP": "SAFE",
    "TWO FINGERS": "ASSISTANCE",
    "INDEX FINGER": "HELP",
    "THREE FINGERS": "REQUEST",
    "OK SIGN": "CONFIRMED",
    "FIST": "CANCELLED"
}

while True:

    ret, frame = cap.read()

    if not ret:
        print("Could not access camera.")
        break

    # Mirror image
    frame = cv2.flip(frame, 1)

    # RGB conversion
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # MediaPipe hand detection
    result = hands.process(rgb_frame)

    # Default dashboard values
    current_gesture = "NO HAND"
    confidence = 0
    message = "Show and hold a hand gesture"
    status = "READY"
    hold_progress = 0.0

    current_time = time.time()

    if result.multi_hand_landmarks:

        detected_gestures = []

        for hand_landmarks in result.multi_hand_landmarks:

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            detected_gesture, detected_confidence = detect_gesture(
                hand_landmarks
            )

            detected_gestures.append(
                (detected_gesture, detected_confidence)
            )

        # Use the first hand, as in the original project.
        current_gesture = detected_gestures[0][0]
        confidence = detected_gestures[0][1]

        # Treat two detected hands as a separate state.
        if len(detected_gestures) == 2:
            current_gesture = "TWO HANDS"
            confidence = 95
            message = "Two hands detected"
        else:
            message = GESTURE_MESSAGES.get(
                current_gesture,
                "Unknown gesture"
            )

        # A brief detection fluctuation should not immediately reset the timer.
        if not candidate_gesture:
            candidate_gesture = current_gesture
            candidate_since = current_time
            candidate_confidence = confidence
            pending_gesture = ""
            action_triggered = False

        elif current_gesture == candidate_gesture:
            # The same gesture is still being detected.
            pending_gesture = ""
            candidate_confidence = confidence

        else:
            # Wait briefly to confirm that this is a real gesture change,
            # rather than one unstable camera frame.
            if pending_gesture != current_gesture:
                pending_gesture = current_gesture
                pending_since = current_time

            elif current_time - pending_since >= GESTURE_CHANGE_TOLERANCE:
                candidate_gesture = current_gesture
                candidate_since = current_time
                candidate_confidence = confidence
                pending_gesture = ""
                action_triggered = False

        # Calculate how long the current candidate has remained stable.
        hold_progress = max(0.0, current_time - candidate_since)

        if pending_gesture:
            status = "CHECKING MOVEMENT"
            message = "Keep the new gesture steady..."

        elif hold_progress < HOLD_DURATION:
            status = "HOLD GESTURE"
            message = (
                f"Hold {candidate_gesture} for "
                f"{HOLD_DURATION - hold_progress:.1f} more seconds"
            )

        elif not action_triggered:

            # Only recognized commands are recorded and spoken.
            if candidate_gesture in GESTURE_MESSAGES and candidate_gesture != "UNKNOWN":

                confirmed_message = GESTURE_MESSAGES[candidate_gesture]

                add_history(candidate_gesture, candidate_confidence)

                log_gesture(
                    candidate_gesture,
                    candidate_confidence,
                    confirmed_message
                )

                # Speak an acknowledgement for EVERY recognized command.
                speak(confirmed_message)

                status = STATUS_MESSAGES.get(
                    candidate_gesture,
                    "ACTION CONFIRMED"
                )
                message = confirmed_message

            else:
                status = "NOT RECOGNIZED"
                message = "Gesture not recognized. Try again."

            # Prevent the same held pose from firing repeatedly.
            action_triggered = True

        else:
            # Keep the confirmed action visible without repeating its audio.
            status = STATUS_MESSAGES.get(
                candidate_gesture,
                "ACTION CONFIRMED"
            )
            message = GESTURE_MESSAGES.get(
                candidate_gesture,
                "Gesture confirmed"
            )

    else:
        # No hand: clear the candidate so the next gesture can be detected
        # as a fresh action, including repeating the same gesture later.
        candidate_gesture = ""
        candidate_since = 0.0
        candidate_confidence = 0
        pending_gesture = ""
        pending_since = 0.0
        action_triggered = False

    # Draw dashboard
    draw_dashboard(
        frame,
        current_gesture,
        confidence,
        message,
        status,
        hold_progress
    )

    # Show window
    cv2.imshow(
        "AI Gesture-Based Assistive Communication",
        frame
    )

    # Quit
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
