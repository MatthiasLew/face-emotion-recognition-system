"""
PL
Moduł implementujący system wykrywania twarzy i emocji w czasie rzeczywistym
z użyciem bibliotek OpenCV, DeepFace oraz Pillow.

EN
Module implementing a real-time face and emotion detection system
using OpenCV, DeepFace and Pillow.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Optional
from datetime import datetime

import cv2
import numpy as np
from deepface import DeepFace
from PIL import Image, ImageDraw, ImageFont

LANGUAGES: dict[str, dict[str, Any]] = {
    "pl": {
        "window_title": "Wykrywanie twarzy i emocji",
        "fps_label": "FPS",
        "faces_label": "Twarze",
        "instruction": "Q - wyjscie | S - zrzut ekranu | L - jezyk",
        "camera_error": "Nie udalo sie uruchomic kamery.",
        "cascade_error": "Nie udalo sie wczytac klasyfikatora Haar Cascade.",
        "frame_error": "Nie udalo sie odczytac klatki z kamery.",
        "screenshot_saved": "Zapisano zrzut ekranu",
        "language_changed": "Zmieniono jezyk na polski",
        "unknown": "nieznana",
        "emotion_names": {
            "angry": "zlosc",
            "disgust": "obrzydzenie",
            "fear": "strach",
            "happy": "radosc",
            "sad": "smutek",
            "surprise": "zaskoczenie",
            "neutral": "neutralna",
            "unknown": "nieznana",
        },
    },
    "en": {
        "window_title": "Face and Emotion Detection",
        "fps_label": "FPS",
        "faces_label": "Faces",
        "instruction": "Q - quit | S - screenshot | L - language",
        "camera_error": "Failed to start the camera.",
        "cascade_error": "Failed to load the Haar Cascade classifier.",
        "frame_error": "Failed to read a frame from the camera.",
        "screenshot_saved": "Screenshot saved",
        "language_changed": "Language changed to English",
        "unknown": "unknown",
        "emotion_names": {
            "angry": "angry",
            "disgust": "disgust",
            "fear": "fear",
            "happy": "happy",
            "sad": "sad",
            "surprise": "surprise",
            "neutral": "neutral",
            "unknown": "unknown",
        },
    },
}


@dataclass(slots=True)
class FaceEmotionResult:
    """
    <summary>

    PL
    Przechowuje wynik analizy pojedynczej wykrytej twarzy.

    EN
    Stores the emotion analysis result for a single detected face.

    </summary>

    <fields>

    PL
    x – pozycja X lewego gornego rogu wykrytej twarzy
    y – pozycja Y lewego gornego rogu wykrytej twarzy
    w – szerokosc obszaru twarzy
    h – wysokosc obszaru twarzy
    dominant_emotion – najbardziej prawdopodobna emocja
    confidence – pewnosc klasyfikacji w procentach

    EN
    x – X coordinate of the top-left corner of the detected face
    y – Y coordinate of the top-left corner of the detected face
    w – width of the detected face region
    h – height of the detected face region
    dominant_emotion – most probable emotion
    confidence – classification confidence in percent

    </fields>
    """

    x: int
    y: int
    w: int
    h: int
    dominant_emotion: str
    confidence: float


class EmotionDetectorApp:
    """
    <summary>

    PL
    Aplikacja do wykrywania twarzy i rozpoznawania emocji w czasie rzeczywistym
    z uzyciem OpenCV oraz biblioteki DeepFace.

    EN
    Application for real-time face detection and emotion recognition
    using OpenCV and the DeepFace library.

    </summary>
    """

    def __init__(
            self,
            camera_index: int = 0,
            scale_factor: float = 1.1,
            min_neighbors: int = 5,
            min_face_size: tuple[int, int] = (80, 80),
            analysis_interval: int = 10,
            language: str = "pl",
            font_size_small: int = 22,
            font_size_medium: int = 26,
    ) -> None:
        """
        <summary>

        PL
        Inicjalizuje aplikacje i ustawia parametry detekcji.

        EN
        Initializes the application and sets detection parameters.

        </summary>
        """
        self.camera_index = camera_index
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_face_size = min_face_size
        self.analysis_interval = analysis_interval
        self.language = language if language in LANGUAGES else "en"
        self.texts = LANGUAGES[self.language]

        # Stala nazwa okna - dzieki temu zmiana jezyka nie tworzy nowego okna.
        self.window_name = "EmotionDetectorApp"

        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if self.face_cascade.empty():
            raise RuntimeError(self.texts["cascade_error"])

        self.cap: Optional[cv2.VideoCapture] = None
        self.frame_counter: int = 0
        self.last_results: list[FaceEmotionResult] = []

        self.prev_time: float = time.time()
        self.current_fps: float = 0.0

        self.font_small = self._load_font(font_size_small)
        self.font_medium = self._load_font(font_size_medium)

    @staticmethod
    def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        """
        <summary>

        PL
        Wczytuje czcionke TrueType obslugujaca znaki Unicode.

        EN
        Loads a TrueType font supporting Unicode characters.

        </summary>
        """
        font_candidates = [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/tahoma.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/Library/Fonts/Arial Unicode.ttf",
        ]

        for font_path in font_candidates:
            if os.path.exists(font_path):
                try:
                    return ImageFont.truetype(font_path, size=size)
                except OSError:
                    continue

        return ImageFont.load_default()

    def toggle_language(self) -> None:
        """
        <summary>

        PL
        Przelacza jezyk interfejsu programu.

        EN
        Toggles the application interface language.

        </summary>
        """
        self.language = "en" if self.language == "pl" else "pl"
        self.texts = LANGUAGES[self.language]
        print(f"[INFO] {self.texts['language_changed']}")

    def translate_emotion(self, emotion_key: str) -> str:
        """
        <summary>

        PL
        Tlumaczy nazwe emocji na wybrany jezyk interfejsu.

        EN
        Translates the emotion name into the selected interface language.

        </summary>
        """
        emotion_names: dict[str, str] = self.texts["emotion_names"]
        return emotion_names.get(emotion_key, emotion_names["unknown"])

    def start_camera(self) -> None:
        """
        <summary>

        PL
        Uruchamia kamere.

        EN
        Starts the camera.

        </summary>
        """
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(self.texts["camera_error"])

    def stop_camera(self) -> None:
        """
        <summary>

        PL
        Zatrzymuje kamere i zamyka wszystkie okna OpenCV.

        EN
        Stops the camera and closes all OpenCV windows.

        </summary>
        """
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()

    def calculate_fps(self) -> float:
        """
        <summary>

        PL
        Oblicza aktualna liczbe klatek na sekunde.

        EN
        Calculates the current FPS value.

        </summary>
        """
        current_time = time.time()
        delta = current_time - self.prev_time

        if delta > 0:
            self.current_fps = 1.0 / delta

        self.prev_time = current_time
        return self.current_fps

    def detect_faces(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """
        <summary>

        PL
        Wykrywa twarze na przekazanej klatce obrazu.

        EN
        Detects faces in the provided image frame.

        </summary>
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces_raw = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_face_size,
        )

        faces: list[tuple[int, int, int, int]] = [
            (int(face[0]), int(face[1]), int(face[2]), int(face[3]))
            for face in faces_raw
        ]
        return faces

    @staticmethod
    def analyze_face_emotion(face_roi: np.ndarray) -> Optional[tuple[str, float]]:
        """
        <summary>

        PL
        Analizuje emocje na wycinku obrazu zawierajacym twarz.

        EN
        Analyzes the emotion of a detected face region.

        </summary>
        """
        try:
            analysis: Any = DeepFace.analyze(
                img_path=face_roi,
                actions=["emotion"],
                enforce_detection=False,
                detector_backend="opencv",
                silent=True,
            )

            if isinstance(analysis, list):
                if not analysis:
                    return None
                analysis = analysis[0]

            if not isinstance(analysis, dict):
                return None

            dominant_emotion = str(analysis.get("dominant_emotion", "unknown"))
            emotion_scores_raw = analysis.get("emotion", {})

            if not isinstance(emotion_scores_raw, dict):
                return dominant_emotion, 0.0

            confidence = float(emotion_scores_raw.get(dominant_emotion, 0.0))
            return dominant_emotion, confidence

        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            return None

    def analyze_frame(self, frame: np.ndarray) -> list[FaceEmotionResult]:
        """
        <summary>

        PL
        Wykrywa twarze na klatce i analizuje emocje dla kazdej z nich.

        EN
        Detects faces in a frame and analyzes emotions for each one.

        </summary>
        """
        results: list[FaceEmotionResult] = []
        faces = self.detect_faces(frame)

        for x, y, w, h in faces:
            face_roi = frame[y:y + h, x:x + w]

            if face_roi.size == 0:
                continue

            emotion_data = self.analyze_face_emotion(face_roi)

            if emotion_data is None:
                dominant_emotion = "unknown"
                confidence = 0.0
            else:
                dominant_emotion, confidence = emotion_data

            results.append(
                FaceEmotionResult(
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    dominant_emotion=dominant_emotion,
                    confidence=confidence,
                )
            )

        return results

    @staticmethod
    def _overlay_rectangle(
            frame: np.ndarray,
            x1: int,
            y1: int,
            x2: int,
            y2: int,
            color: tuple[int, int, int],
            alpha: float = 0.65,
    ) -> None:
        """
        <summary>

        PL
        Rysuje polprzezroczyste prostokatne tlo.

        EN
        Draws a semi-transparent rectangular background.

        </summary>
        """
        height, width = frame.shape[:2]

        x1 = max(0, min(int(x1), width - 1))
        y1 = max(0, min(int(y1), height - 1))
        x2 = max(0, min(int(x2), width))
        y2 = max(0, min(int(y2), height))

        if x2 <= x1 or y2 <= y1:
            return

        roi = frame[y1:y2, x1:x2]
        overlay = np.full_like(roi, color, dtype=np.uint8)
        blended = cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0)
        frame[y1:y2, x1:x2] = blended

    @staticmethod
    def draw_unicode_text(
            frame: np.ndarray,
            text: str,
            position: tuple[int, int],
            font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
            text_color: tuple[int, int, int] = (255, 255, 255),
            outline_color: tuple[int, int, int] = (0, 0, 0),
            outline_width: int = 2,
    ) -> np.ndarray:
        """
        <summary>

        PL
        Rysuje tekst Unicode na obrazie z obwodka.

        EN
        Draws Unicode text on an image with an outline.

        </summary>
        """
        pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)

        x, y = int(position[0]), int(position[1])
        draw.text(
            (x, y),
            text,
            font=font,
            fill=text_color,
            stroke_width=outline_width,
            stroke_fill=outline_color,
        )

        rgb_array = np.asarray(pil_image, dtype=np.uint8)
        return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

    def draw_text_box(
            self,
            frame: np.ndarray,
            text: str,
            position: tuple[int, int],
            font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
            text_color: tuple[int, int, int] = (255, 255, 255),
            outline_color: tuple[int, int, int] = (0, 0, 0),
            background_color: tuple[int, int, int] = (0, 0, 0),
            padding_x: int = 8,
            padding_y: int = 6,
            alpha: float = 0.55,
    ) -> np.ndarray:
        """
        <summary>

        PL
        Rysuje tekst na polprzezroczystym tle z obwodka.

        EN
        Draws text on a semi-transparent background with an outline.

        </summary>
        """
        dummy_image = Image.new("RGB", (16, 16))
        dummy_draw = ImageDraw.Draw(dummy_image)
        bbox = dummy_draw.textbbox((0, 0), text, font=font, stroke_width=2)

        text_width = int(bbox[2] - bbox[0])
        text_height = int(bbox[3] - bbox[1])

        x = int(position[0])
        y = int(position[1])

        x1 = x - padding_x
        y1 = y - padding_y
        x2 = x + text_width + padding_x
        y2 = y + text_height + padding_y

        self._overlay_rectangle(
            frame=frame,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            color=background_color,
            alpha=alpha,
        )

        return self.draw_unicode_text(
            frame=frame,
            text=text,
            position=(x, y),
            font=font,
            text_color=text_color,
            outline_color=outline_color,
            outline_width=2,
        )

    def draw_results(
            self,
            frame: np.ndarray,
            results: list[FaceEmotionResult],
    ) -> np.ndarray:
        """
        <summary>

        PL
        Rysuje na obrazie ramki wokol twarzy oraz etykiety emocji.

        EN
        Draws face bounding boxes and emotion labels on the image.

        </summary>
        """
        output = frame.copy()

        for result in results:
            x, y, w, h = result.x, result.y, result.w, result.h

            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)

            translated_emotion = self.translate_emotion(result.dominant_emotion)
            label = f"{translated_emotion} ({result.confidence:.1f}%)"

            label_y = max(0, y - 38)
            output = self.draw_text_box(
                frame=output,
                text=label,
                position=(x + 4, label_y),
                font=self.font_small,
                text_color=(255, 255, 255),
                outline_color=(0, 0, 0),
                background_color=(0, 90, 0),
                alpha=0.75,
            )

        title_line = self.texts["window_title"]
        hud_line_1 = f"{self.texts['fps_label']}: {self.current_fps:.1f}"
        hud_line_2 = f"{self.texts['faces_label']}: {len(results)}"
        hud_line_3 = self.texts["instruction"]

        output = self.draw_text_box(
            frame=output,
            text=title_line,
            position=(12, 10),
            font=self.font_medium,
            background_color=(0, 0, 0),
            alpha=0.60,
        )
        output = self.draw_text_box(
            frame=output,
            text=hud_line_1,
            position=(12, 46),
            font=self.font_small,
            background_color=(0, 0, 0),
            alpha=0.55,
        )
        output = self.draw_text_box(
            frame=output,
            text=hud_line_2,
            position=(12, 78),
            font=self.font_small,
            background_color=(0, 0, 0),
            alpha=0.55,
        )
        output = self.draw_text_box(
            frame=output,
            text=hud_line_3,
            position=(12, 110),
            font=self.font_small,
            background_color=(0, 0, 0),
            alpha=0.55,
        )

        return output

    def save_screenshot(self, frame: np.ndarray) -> None:
        """
        Saves a screenshot to the project screenshots directory.
        """

        # katalog główny projektu
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        # folder screenshots
        folder = os.path.join(project_root, "screenshots")
        os.makedirs(folder, exist_ok=True)

        emotion = "none"

        if self.last_results:
            emotion = self.last_results[0].dominant_emotion

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        filename = f"{emotion}_{timestamp}.png"
        path = os.path.join(folder, filename)

        cv2.imwrite(path, frame)

        print(f"[INFO] {self.texts['screenshot_saved']}: {path}")

    def run(self) -> None:
        """
        <summary>

        PL
        Glowna petla dzialania programu.

        EN
        Main application loop.

        </summary>
        """
        self.start_camera()

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)

        try:
            while True:
                if self.cap is None:
                    print(f"[ERROR] {self.texts['camera_error']}")
                    break

                ret, frame = self.cap.read()

                if not ret:
                    print(f"[ERROR] {self.texts['frame_error']}")
                    break

                self.frame_counter += 1
                self.calculate_fps()

                if self.frame_counter % self.analysis_interval == 0:
                    self.last_results = self.analyze_frame(frame)

                output_frame = self.draw_results(frame, self.last_results)
                cv2.imshow(self.window_name, output_frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                if key == ord("s"):
                    self.save_screenshot(output_frame)

                if key == ord("l"):
                    self.toggle_language()

        finally:
            self.stop_camera()


def main() -> None:
    """
    <summary>

    PL
    Punkt wejscia programu.

    EN
    Entry point of the application.

    </summary>
    """
    app = EmotionDetectorApp(
        camera_index=0,
        scale_factor=1.1,
        min_neighbors=5,
        min_face_size=(80, 80),
        analysis_interval=10,
        language="pl",
        font_size_small=22,
        font_size_medium=26,
    )
    app.run()


if __name__ == "__main__":
    main()
