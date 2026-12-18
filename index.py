import cv2
import mediapipe as mp

# MediaPipe қолды тану модулін баптау
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Камераны қосу (0 - әдетте ноутбуктің веб-камерасы)
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Камера суретін айнадай көрсету және RGB-ға ауыстыру
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Қолды іздеу
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Қолдың нүктелерін экранға сызу
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Мысалы, сұқ саусақтың ұшы (нүкте №8)
            index_finger_tip = hand_landmarks.landmark[8]
            h, w, c = frame.shape
            cx, cy = int(index_finger_tip.x * w), int(index_finger_tip.y * h)
            
            # Саусақ ұшында 3D нысанның орны ретінде шеңбер салу
            cv2.circle(frame, (cx, cy), 15, (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, "3D Object Anchor", (cx + 20, cy), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Hand Tracking Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
