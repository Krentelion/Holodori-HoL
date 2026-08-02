from asyncio import wait
from collections import defaultdict
from mss import mss

import pyautogui
import os
import keyboard
import threading
import cv2
import numpy as np
import pytesseract
from PIL import Image
import pydirectinput
import time

from FastScreenScanner import FastScreenScanner

pyautogui.useImageNotFoundException(False)
# pytesseract.pytesseract.tesseract_cmd = r"C:\Users\TheBl\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"

# Global variables
highPosX = 0
highPosY = 0
lowPosX = 0
lowPosY = 0

regionNum1 = 0
regionNum2 = 0
regionNum3 = 0
regionNum4 = 0

# static global arrays to house rank numbers, suits, and values
RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
SUITS = ["H", "D", "C", "S"]

HIGH_VALUED_HANDS = [
    "ROYAL_FLUSH",
    "FIVE_OF_A_KIND",
    "STRAIGHT_FLUSH",
    "QUADS",
    "FULL_HOUSE",
    "FLUSH",
    "STRAIGHT",
    "TRIPS",
    "TWO_PAIR"
]

RANK_VALUES = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
}

# This function is threaded so that whenever the program needs to be abruptly ended, it can be done with F5.
def monitorKillProgram():
    print("[Thread] Listener started. Press 'F5' to quit.")
    keyboard.wait('f5')
    print("[Thread] Listener found kill-switch, exploding peanits now.")
    os._exit(0)

def clickButton(event):
    pydirectinput.moveTo(event.x, event.y)
    pydirectinput.moveRel(10, 0, relative=True)  # sometimes games don't like pydirectinput
    pydirectinput.click()

def printError(text):
    print('\x1b[0;30;41m' + text + '\x1b[0m')



def get_relative_pos(abs_x, abs_y, source_w, source_h):
    return abs_x / source_w, abs_y / source_h

def get_target_pixels(rel_x, rel_y):
    screen_w, screen_h = pyautogui.size()
    # screen_w, screen_h = 1920, 1080
    return int(rel_x * screen_w), int(rel_y * screen_h)

# // Default position for the High & Low buttons respectively on a 2K monitor.
HIGH_BUTTON_POS = (2110, 635)
LOW_BUTTON_POS = (2110, 835)
REGION = (40,430,2400,200)


def detect_cards():
    """Scans the screen for known rank and suit combination templates,
    returning a list of detected cards with their rank, suit, bounding box, and center pos.
    """
    detected_cards = []

    # Iterate over every combination of Suit and Rank
    for suit in SUITS:
        for rank in RANKS:
            # Construct path (e.g., .../images/cards/H/A.png)
            template_file = os.path.join(os.getcwd(), "images", "cards", suit, f"{rank}.png")

            # If using flat filename structure instead (e.g., .../images/cards/A_H.png), use:
            # template_file = os.path.join(os.getcwd(), "images", "cards", f"{rank}_{suit}.png")

            if not os.path.exists(template_file):
                continue

            try:
                # Locate matching card templates in the specified screen REGION
                matches = list(
                    pyautogui.locateAllOnScreen(
                        template_file, confidence=0.95, grayscale=True, region=REGION
                    )
                )

                for box in matches:
                    center_x, center_y = pyautogui.center(box)
                    detected_cards.append(
                        {
                            "rank": rank,
                            "suit": suit,
                            "box": box,  # (left, top, width, height)
                            "pos": (center_x, center_y),  # Center (X, Y) for clicking
                        }
                    )
            except pyautogui.ImageNotFoundException:
                continue

    # Filter out duplicate detections (templates triggering close to each other)
    unique_cards = []
    for card in detected_cards:
        if not any(
                abs(card["pos"][0] - u["pos"][0]) < 20
                and abs(card["pos"][1] - u["pos"][1]) < 20
                for u in unique_cards
        ):
            unique_cards.append(card)

    # Sort detected cards left-to-right based on screen position X
    unique_cards.sort(key=lambda c: c["pos"][0])
    return unique_cards

# Earlier iteration of detect_cards() that only looked for One Pairs and Two Pairs (only their number, not their suit).
# I am using this as the time complexity for this function is significantly faster than the new detect_cards() function
def detect_cards_highlow():
    """Scans the screen for known rank templates and returns a list of detected cards with coordinates."""
    detected_cards = []

    for rank in RANKS:
        template_file = os.getcwd() + f"\images\cards\\{rank}.png"
        try:
            # Locate all matching instances on screen
            # Requires OpenCV (opencv-python) for the confidence parameter
            matches = list(
                pyautogui.locateAllOnScreen(
                    template_file, confidence=0.85, grayscale=True, region=REGION
                )
            )

            for box in matches:
                center_x, center_y = pyautogui.center(box)
                detected_cards.append(
                    {
                        "rank": rank,
                        "box": box,  # (left, top, width, height)
                        "pos": (
                            center_x,
                            center_y,
                        ),  # Center (X, Y) for clicking
                    }
                )
        except pyautogui.ImageNotFoundException:
            continue

    # Filter out duplicate detections (in case templates trigger close to each other)
    unique_cards = []
    for card in detected_cards:
        if not any(
            abs(card["pos"][0] - u["pos"][0]) < 20
            and abs(card["pos"][1] - u["pos"][1]) < 20
            for u in unique_cards
        ):
            unique_cards.append(card)

    # Sort cards left-to-right based on X position
    unique_cards.sort(key=lambda c: c["pos"][0])
    return unique_cards

def evaluate_hand_and_reroll(cards):
    """Evaluates detected cards for all poker hand ranks from highest to lowest.

    Returns:
        hand_type (str): Name of detected hand
        cards_to_keep (list): Cards forming the winning hand
        cards_to_reroll (list): Cards to be replaced
    """
    if not cards:
        return "HIGH_CARD", [], []

    # Group cards by Rank and Suit
    rank_groups = defaultdict(list)
    suit_groups = defaultdict(list)

    for card in cards:
        rank_groups[card["rank"]].append(card)
        suit_groups[card.get("suit", "UNKNOWN")].append(card)

    # Sort unique card values in descending order
    sorted_values = sorted(
        list(set(RANK_VALUES[c["rank"]] for c in cards)), reverse=True
    )

    # Helper function to check for straights
    def get_straight_cards(card_list):
        values = sorted(list(set(RANK_VALUES[c["rank"]] for c in card_list)))
        for i in range(len(values) - 1, 3, -1):
            if values[i] - values[i - 4] == 4:
                straight_vals = set(range(values[i - 4], values[i] + 1))
                return [c for c in card_list if RANK_VALUES[c["rank"]] in straight_vals]
        # Check Low Ace Straight (A-2-3-4-5)
        if {14, 2, 3, 4, 5}.issubset(set(values)):
            low_straight_vals = {14, 2, 3, 4, 5}
            return [c for c in card_list if RANK_VALUES[c["rank"]] in low_straight_vals]
        return []

    # 1. FIVE OF A KIND (Possible in wild-card games or multi-deck sets)
    for rank, group in rank_groups.items():
        if len(group) >= 5:
            keep = group[:5]
            return "FIVE_OF_A_KIND", keep, [c for c in cards if c not in keep]

    # Check Flushes & Straight Flushes
    flush_suit = next((suit for suit, group in suit_groups.items() if len(group) >= 5), None)

    if flush_suit:
        flush_cards = suit_groups[flush_suit]
        sf_cards = get_straight_cards(flush_cards)

        if sf_cards:
            sf_values = [RANK_VALUES[c["rank"]] for c in sf_cards]
            # 2. ROYAL FLUSH (10, J, Q, K, A of same suit)
            if set(sf_values) == {10, 11, 12, 13, 14}:
                return "ROYAL_FLUSH", sf_cards, [c for c in cards if c not in sf_cards]

            # 3. STRAIGHT FLUSH
            return "STRAIGHT_FLUSH", sf_cards, [c for c in cards if c not in sf_cards]

    # 4. QUADS (Four of a Kind)
    for rank, group in rank_groups.items():
        if len(group) == 4:
            keep = group
            return "QUADS", keep, [c for c in cards if c not in keep]

    # 5. FULL HOUSE (Trips + Pair)
    trips = [rank for rank, group in rank_groups.items() if len(group) >= 3]
    pairs = [rank for rank, group in rank_groups.items() if len(group) >= 2]

    if trips:
        trip_rank = trips[0]
        remaining_pairs = [r for r in pairs if r != trip_rank]
        if remaining_pairs:
            pair_rank = remaining_pairs[0]
            keep = rank_groups[trip_rank][:3] + rank_groups[pair_rank][:2]
            return "FULL_HOUSE", keep, [c for c in cards if c not in keep]

    # 6. FLUSH
    if flush_suit:
        keep = suit_groups[flush_suit][:5]
        return "FLUSH", keep, [c for c in cards if c not in keep]

    # 7. STRAIGHT
    straight_cards = get_straight_cards(cards)
    if straight_cards:
        return "STRAIGHT", straight_cards, [c for c in cards if c not in straight_cards]

    # 8. TRIPS (Three of a Kind)
    if trips:
        keep = rank_groups[trips[0]][:3]
        return "TRIPS", keep, [c for c in cards if c not in keep]

    # 9. TWO PAIR
    if len(pairs) >= 2:
        keep = rank_groups[pairs[0]][:2] + rank_groups[pairs[1]][:2]
        return "TWO_PAIR", keep, [c for c in cards if c not in keep]

    # 10. ONE PAIR
    if len(pairs) == 1:
        keep = rank_groups[pairs[0]][:2]
        return "ONE_PAIR", keep, [c for c in cards if c not in keep]

    # 11. HIGH CARD
    return "HIGH_CARD", [], cards

def get_topmost_card(detected_cards):
    """Finds the card furthest to the right (highest X position).

    Since stacked cards overlap left-to-right, the rightmost detected card is
    always on top.
    """
    if not detected_cards:
        return None

    # Pick the card with the maximum X coordinate
    topmost_card = max(detected_cards, key=lambda c: c["pos"][0])
    return topmost_card

def choose_high_or_low(rank):
    """Calculates optimal move based on card probability:

    - 2 through 7  -> Predict HIGH (more remaining cards are higher)
    - 9 through A  -> Predict LOW  (more remaining cards are lower)
    - 8            -> Midpoint tie-breaker (defaults to HIGH)
    """
    value = RANK_VALUES[rank]

    if value < 8:
        return "HIGH"
    elif value > 8:
        return "LOW"
    else:
        return "HIGH"  # 8 is the exact middle ground

def play_high_low_turn(scanner):
    """Scans screen, finds active card, and clicks High or Low."""
    # Step 1: Scan for visible cards using fast in-memory detection
    all_cards = scanner.detect_cards()  # Uses the scaled region set in constructor!

    # Step 2: Get the top card on the stack
    top_card = get_topmost_card(all_cards)

    if not top_card:
        print("Error: Could not detect the top card on screen.")
        return

    rank = top_card["rank"]
    pos = top_card["pos"]
    print(f"Topmost Card Detected: {rank} at screen position {pos}")

    # Step 3: Decide optimal direction
    decision = choose_high_or_low(rank)
    print(f"Card is {rank} -> Decision: {decision}")

    # Step 4: Click the decision button
    if decision == "HIGH":
        print(f"Clicking HIGH at {HIGH_BUTTON_POS}")
        pydirectinput.moveTo(*HIGH_BUTTON_POS)
        pydirectinput.click()
    else:
        print(f"Clicking LOW at {LOW_BUTTON_POS}")
        pydirectinput.moveTo(*LOW_BUTTON_POS)
        pydirectinput.click()

def checkPlayScreen(scanner):
    # Search for the highorlow main screen using pre-loaded templates
    checkingHoLScreen = scanner.wait_for_ui_element("highorlowmain", timeout=2.0)

    if checkingHoLScreen:
        print("I am on the main menu of High or Low.")
        time.sleep(0.5)
        startPlay(scanner)  # Pass scanner forward
    else:
        printError('yo ur not on the main high or low playing screen u fucking dunce')

def startPlay(scanner):
    # Find play button using fast UI detection
    playButton = scanner.wait_for_ui_element("playbutton", timeout=2.0)

    if playButton:
        pydirectinput.moveTo(*playButton)
        pydirectinput.click()
        time.sleep(1.5)
        playRecursion(scanner)  # Pass scanner forward
    else:
        printError('how the FUCK did you get to this step without hitting an error before?? restart the game stupid')


def selectPossibleHand(scanner):
    pydirectinput.moveRel(0, 100, 0.2)

    # Wait dynamically for the 'change card' button animation
    reroll_pos = scanner.wait_for_ui_element("changecardbutton", timeout=2.0)

    # Detect cards using scanner
    cards = scanner.detect_cards()
    hand_type, to_keep, to_reroll = evaluate_hand_and_reroll(cards)
    print(f"Initial Hand Detected: {hand_type}")

    if hand_type != "HIGH_CARD":
        formatted_cards = [f"{c['rank']} of {c['suit']}" for c in to_keep]
        print(f"Holding cards: {formatted_cards}")

        for card in to_keep:
            pydirectinput.moveTo(card["pos"][0], card["pos"][1])
            pydirectinput.click()
            time.sleep(0.15)

    if reroll_pos:
        pydirectinput.moveTo(*reroll_pos)
        pydirectinput.click()
        time.sleep(1.5)


def challengeLoop(scanner):
    winning = True
    finished = False
    print("challenge time")

    time.sleep(1)
    while winning or not finished:
        play_high_low_turn(scanner)

        # Dynamic check for menu elements
        continueButton = scanner.wait_for_ui_element("challenge", timeout=2.0)
        retry = scanner.find_ui_element("retry")
        playagain = scanner.find_ui_element("playagain")
        closed = scanner.find_ui_element("close")

        if continueButton:
            pydirectinput.moveTo(*continueButton)
            time.sleep(0.5)
            pydirectinput.click()
            time.sleep(1)
        elif retry:
            winning = False
        elif playagain or closed:
            finished = True

        if not continueButton and not retry:
            time.sleep(1.5)

        if not winning:
            retry = scanner.find_ui_element("retry")
            if retry:
                pydirectinput.moveTo(*retry)
                time.sleep(0.2)
                pydirectinput.click()
                time.sleep(0.5)
                startPlay(scanner)

    playagain = scanner.find_ui_element("playagain")
    if playagain:
        pydirectinput.moveTo(*playagain)
        time.sleep(0.5)
        pydirectinput.click()
        time.sleep(1)
        startPlay(scanner)


def playRecursion(scanner):
    selectPossibleHand(scanner)
    time.sleep(2.5)

    try:
        retry = scanner.find_ui_element("retry")
        congrats = scanner.find_ui_element("congrats")

        if retry:
            pydirectinput.moveTo(*retry)
            pydirectinput.click()
            time.sleep(1.8)
            startPlay(scanner)
        elif congrats:
            print("\nWe passed the Poker Phase.\n")
            pydirectinput.moveTo(*congrats)
            pydirectinput.click()
            time.sleep(1)

            challenge = scanner.wait_for_ui_element("challenge", timeout=2.0)
            if challenge:
                pydirectinput.moveTo(*challenge)
                time.sleep(0.2)
                pydirectinput.click()
                challengeLoop(scanner)

    except Exception as ex:
        print("Exception caught: ", ex)

# Main function
if __name__ == '__main__':
    # initialize killswitch thread
    kill_thread = threading.Thread(target=monitorKillProgram, daemon=True)
    kill_thread.start()
    time.sleep(2)

    # Setting scaled coordinates based on Developer's original coordinates + screen size into coordinates usable by User in their screen size.
    rel_x, rel_y = get_relative_pos(2110, 635, 2560, 1440)
    highPosX, highPosY = get_target_pixels(rel_x, rel_y)
    rel_x, rel_y = get_relative_pos(2110, 835, 2560, 1440)
    lowPosX, lowPosY = get_target_pixels(rel_x, rel_y)

    HIGH_BUTTON_POS = (highPosX, highPosY)
    LOW_BUTTON_POS = (lowPosX, lowPosY)

    rel_x, rel_y = get_relative_pos(40, 430, 2560, 1440)
    regionNum1, regionNum2 = get_target_pixels(rel_x, rel_y)
    rel_x, rel_y = get_relative_pos(2400, 200, 2560, 1440)
    regionNum3, regionNum4 = get_target_pixels(rel_x, rel_y)

    REGION = (regionNum1,regionNum2,regionNum3,regionNum4)
    scanner = FastScreenScanner(card_region=REGION)

    # Starting function
    checkPlayScreen(scanner)

    # Anything below this comment is strictly for debugging purposes.

    # // This will take a screenshot of a specific part of your screen (see pyautogui region documentation) and save it to your current working directory of the python script.
    # debug_screenshot = pyautogui.screenshot(region=(40,430,2400,200))
    # debug_screenshot.save("debug_screenshot.png")

    # playRecursion()
    # challengeLoop()
    # selectPossibleHand()