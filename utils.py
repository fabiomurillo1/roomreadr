import cv2

EMOTION_COLORS = {
    "happy":     (0, 255, 0),
    "neutral":   (255, 255, 0),
    "sad":       (255, 0, 0),
    "angry":     (0, 0, 255),
    "fear":      (128, 0, 128),
    "disgust":   (0, 128, 128),
    "surprise":  (0, 165, 255),
    "unknown":   (128, 128, 128)
}

EMOTION_EMOJI = {
    "happy": "😊 Happy",
    "neutral": "😐 Neutral",
    "sad": "😢 Sad",
    "angry": "😠 Angry",
    "fear": "😨 Fear",
    "disgust": "🤢 Disgust",
    "surprise": "😲 Surprise",
    "unknown": "❓ Unknown"
}

def get_crowd_mood(emotions):
    if not emotions:
        return "unknown", 0.0

    emotion_counts = {}
    for emotion in emotions.values():
        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1

    dominant = max(emotion_counts, key=emotion_counts.get)
    total = len(emotions)
    percentage = emotion_counts[dominant] / total

    return dominant, percentage


def draw_dashboard(frame, emotions, fps):
    h, w = frame.shape[:2]

    panel_width = 200
    overlay = frame.copy()
    cv2.rectangle(overlay, (w - panel_width, 0), (w, 180), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    cv2.putText(frame, "RoomReadr", (w - panel_width + 10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.putText(frame, f"FPS: {fps:.1f}", (w - panel_width + 10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    cv2.putText(frame, f"Faces: {len(emotions)}", (w - panel_width + 10, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    dominant, percentage = get_crowd_mood(emotions)
    mood_color = EMOTION_COLORS.get(dominant, (128, 128, 128))

    cv2.putText(frame, "Crowd Mood:", (w - panel_width + 10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.putText(frame, f"{dominant.upper()} {percentage:.0%}",
                (w - panel_width + 10, 155),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, mood_color, 2)

    bar_x = w - panel_width + 10
    bar_y = 170
    bar_w = int((panel_width - 20) * percentage)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + panel_width - 20, bar_y + 15), (60, 60, 60), -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 15), mood_color, -1)

    cv2.putText(frame, "Breakdown:", (w - panel_width + 10, 210),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    emotion_counts = {}
    for emotion in emotions.values():
        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1

    y_offset = 230
    for emotion, count in sorted(emotion_counts.items(), key=lambda x: -x[1]):
        color = EMOTION_COLORS.get(emotion, (128, 128, 128))
        cv2.putText(frame, f"{emotion}: {count}", (w - panel_width + 10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        y_offset += 20

    return frame