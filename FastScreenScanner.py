import os
import time
import cv2
import numpy as np
from mss import mss
import pyautogui

# --- GLOBAL CONSTANTS ---
RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
SUITS = ["H", "D", "C", "S"]

# Baseline resolution where screenshots were captured
BASE_WIDTH = 2560
BASE_HEIGHT = 1440

# Baseline default region for cards on a 2K monitor (left, top, width, height)
BASE_CARD_REGION = (40, 430, 2400, 200)


class FastScreenScanner:
    def __init__(self, card_region=None):
        """
        :param card_region: Tuple (left, top, width, height) specifically for card detection.
        """
        self.sct = mss()
        self.card_templates = {}
        self.ui_templates = {}

        # Store full screen resolution for UI searches
        screen_w, screen_h = pyautogui.size()
        self.full_screen_region = (0, 0, screen_w, screen_h)

        # Calculate resolution scaling ratios (Current Screen vs 2K Reference)
        self.scale_x = screen_w / BASE_WIDTH
        self.scale_y = screen_h / BASE_HEIGHT

        # Automatically scale card region if default reference is used
        if card_region is not None:
            self.card_region = card_region
        else:
            self.card_region = (
                int(BASE_CARD_REGION[0] * self.scale_x),
                int(BASE_CARD_REGION[1] * self.scale_y),
                int(BASE_CARD_REGION[2] * self.scale_x),
                int(BASE_CARD_REGION[3] * self.scale_y)
            )

        self._preload_all_templates()

    def _resize_template(self, img):
        """Helper to scale a template based on resolution difference."""
        if self.scale_x == 1.0 and self.scale_y == 1.0:
            return img

        h, w = img.shape[:2]
        new_w = max(1, int(w * self.scale_x))
        new_h = max(1, int(h * self.scale_y))

        # INTER_AREA is ideal for shrinking; INTER_LINEAR works best for expanding
        interpolation = cv2.INTER_AREA if (self.scale_x < 1.0) else cv2.INTER_LINEAR
        return cv2.resize(img, (new_w, new_h), interpolation=interpolation)

    def _preload_all_templates(self):
        """Pre-loads card and UI button templates into RAM, scaling them automatically."""
        images_dir = os.path.join(os.getcwd(), "images")
        cards_dir = os.path.join(images_dir, "cards")

        # 1. Load UI templates from /images
        if os.path.exists(images_dir):
            for file in os.listdir(images_dir):
                if file.endswith(".png"):
                    name_without_ext = os.path.splitext(file)[0]
                    file_path = os.path.join(images_dir, file)
                    img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        self.ui_templates[name_without_ext] = self._resize_template(img)

        # 2. Load Card templates from /images/cards
        if os.path.exists(cards_dir):
            for suit in SUITS:
                for rank in RANKS:
                    path = os.path.join(cards_dir, suit, f"{rank}.png")
                    if os.path.exists(path):
                        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                        if img is not None:
                            self.card_templates[(rank, suit)] = self._resize_template(img)

        print(
            f"[Init] Loaded & scaled {len(self.ui_templates)} UI images & {len(self.card_templates)} cards for {pyautogui.size()[0]}x{pyautogui.size()[1]}.")

    def get_region_frame(self, region):
        """Grabs a single frame from any specified screen region."""
        left, top, width, height = region
        monitor = {"left": left, "top": top, "width": width, "height": height}
        sct_img = self.sct.grab(monitor)
        return cv2.cvtColor(np.array(sct_img), cv2.COLOR_BGRA2GRAY)

    def detect_cards(self, region=None, confidence=0.90):
        """
        Scans ONLY within the card region (defaults to self.card_region).
        """
        target_region = region if region is not None else self.card_region
        screen_gray = self.get_region_frame(target_region)
        region_left, region_top = target_region[0], target_region[1]

        raw_detections = []

        for (rank, suit), template in self.card_templates.items():
            t_height, t_width = template.shape[:2]

            # Guard against edge cases where template is still larger than cropped area
            if t_height > screen_gray.shape[0] or t_width > screen_gray.shape[1]:
                continue

            res = cv2.matchTemplate(screen_gray, template, cv2.TM_CCOEFF_NORMED)
            loc = np.where(res >= confidence)

            for pt in zip(*loc[::-1]):
                center_x = region_left + pt[0] + (t_width // 2)
                center_y = region_top + pt[1] + (t_height // 2)
                raw_detections.append({
                    "rank": rank,
                    "suit": suit,
                    "pos": (center_x, center_y),
                    "box": (region_left + pt[0], region_top + pt[1], t_width, t_height)
                })

        unique_cards = []
        for card in raw_detections:
            if not any(
                    abs(card["pos"][0] - u["pos"][0]) < 20 and abs(card["pos"][1] - u["pos"][1]) < 20
                    for u in unique_cards
            ):
                unique_cards.append(card)

        unique_cards.sort(key=lambda c: c["pos"][0])
        return unique_cards

    def find_ui_element(self, element_name, region=None, confidence=0.75):
        """
        Scans FULL SCREEN by default for UI elements (congrats, retry, challenge, etc.).
        """
        if element_name not in self.ui_templates:
            return None

        target_region = region if region is not None else self.full_screen_region
        template = self.ui_templates[element_name]
        screen_gray = self.get_region_frame(target_region)

        t_height, t_width = template.shape[:2]

        if t_height > screen_gray.shape[0] or t_width > screen_gray.shape[1]:
            return None

        res = cv2.matchTemplate(screen_gray, template, cv2.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

        if max_val >= confidence:
            center_x = target_region[0] + max_loc[0] + (t_width // 2)
            center_y = target_region[1] + max_loc[1] + (t_height // 2)
            return (center_x, center_y)

        return None

    def wait_for_ui_element(self, element_name, region=None, confidence=0.75, timeout=3.0, poll_interval=0.05):
        """
        Polls the FULL SCREEN continuously until the UI element/banner appears.
        """
        start = time.time()
        while time.time() - start < timeout:
            pos = self.find_ui_element(element_name, region=region, confidence=confidence)
            if pos:
                return pos
            time.sleep(poll_interval)
        return None