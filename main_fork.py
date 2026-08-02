from asyncio import wait
from collections import defaultdict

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

def testOCR():
    img = cv2.imread('testchem.png')

    # 2. Upscale immediately (3x) to make the thin outlines thicker
    img = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    # 3. Convert to HSV (Better for color filtering than RGB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 4. Filter for BLACK/DARK colors (the text outline)
    # We define "dark" as anything with a very low Value (brightness)
    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, 255, 90])  # Adjust '60' if it's still too blobby
    mask = cv2.inRange(hsv, lower_black, upper_black)

    # 5. Invert it (Tesseract likes black text on white background)
    final_text = cv2.bitwise_not(mask)

    # 6. OCR with specific settings
    # --psm 6: Assume a block of text
    # -c preserve_interword_spaces=1: Helps keep the chemical names separate
    custom_config = r'--psm 6 -c preserve_interword_spaces=1'
    text = pytesseract.image_to_string(final_text, config=custom_config)

    print(f"Detected: {text.strip()}")

    # Show the mask so you can see the difference
    cv2.imshow('Cleaned Text', final_text)
    cv2.waitKey(0)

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

def play_high_low_turn():
    """Scans screen, finds active card, and clicks High or Low."""
    # Step 1: Scan for visible cards using template detection
    all_cards = detect_cards_highlow()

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

def checkPlayScreen():
    checkingHoLScreen = pyautogui.locateCenterOnScreen(os.getcwd() + r"\images\highorlowmain.png", confidence=0.95)

    if checkingHoLScreen:
        print("I am on the main menu of High or Low.")
        time.sleep(0.5)
        startPlay()
    else:
        # prints out text in color red
        # print('\x1b[0;30;41m' + 'yo ur not on the main high or low playing screen u fucking dunce' + '\x1b[0m')
        printError('yo ur not on the main high or low playing screen u fucking dunce')

def startPlay():
    playButton = pyautogui.locateCenterOnScreen(os.getcwd() + r"\images\playbutton.png", confidence=0.95)

    # should click the "bet to start" button automatically
    if playButton:
        clickButton(playButton)
        time.sleep(1.5)
        playRecursion()
    else:
        printError('how the FUCK did you get to this step without hitting an error before?? restart the game retard')

def selectPossibleHand():
    pydirectinput.moveRel(0, 100, 0.2)
    time.sleep(0.2)
    changeCardButton = pyautogui.locateCenterOnScreen(os.getcwd() + r"\images\changecardbutton.png", confidence=0.95)
    REROLL_BUTTON_POS = (changeCardButton.x, changeCardButton.y)

    cards = detect_cards()
    hand_type, to_keep, to_reroll = evaluate_hand_and_reroll(cards)
    print(f"Initial Hand Detected: {hand_type}")

    # Hold cards if we have a Pair, Trips, Quads, Flush, Straight, etc.
    if hand_type != "HIGH_CARD":
        # Format each card as "Rank of Suit" (e.g., "A of H" or "10 of S")
        formatted_cards = [f"{c['rank']} of {c['suit']}" for c in to_keep]
        print(f"Holding cards: {formatted_cards}")

        for card in to_keep:
            pydirectinput.moveTo(card["pos"][0], card["pos"][1])
            pydirectinput.click()
            time.sleep(0.15)

    # STEP 2: Reroll
    pydirectinput.moveTo(*REROLL_BUTTON_POS)
    pydirectinput.click()
    time.sleep(1.5)

    # # STEP 3: Re-evaluate
    # new_cards = detect_cards()
    # final_hand_type, final_keep, _ = evaluate_hand_and_reroll(new_cards)
    #
    # if final_hand_type in HIGH_VALUED_HANDS:
    #     print(f"\n🎉 SUCCESS: Ended with {final_hand_type}!")
    # else:
    #     print(f"\nEnded with {final_hand_type}.")

def challengeLoop():
    winning = True
    finished = False
    print("challenge time")

    time.sleep(1)
    while winning == True or finished == False:
        play_high_low_turn()
        time.sleep(2)
        continueButton = pyautogui.locateCenterOnScreen(os.getcwd() + r"\images\challenge.png", confidence=0.95)
        retry = pyautogui.locateCenterOnScreen(os.getcwd() + r"\images\retry.png", confidence=0.95)
        playagain = pyautogui.locateCenterOnScreen(os.getcwd() + r"\images\playagain.png", confidence=0.95)
        closed = pyautogui.locateCenterOnScreen(os.getcwd() + r"\images\close.png", confidence=0.95)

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
            retry = pyautogui.locateCenterOnScreen(os.getcwd() + r"\images\retry.png", confidence=0.95)
            pydirectinput.moveTo(*retry)
            time.sleep(0.2)
            pydirectinput.click()
            time.sleep(0.5)
            startPlay()

    playagain = pyautogui.locateOnScreen(os.getcwd() + r"\images\playagain.png", confidence=0.95)
    pydirectinput.moveTo(*playagain)
    time.sleep(0.5)
    pydirectinput.click()
    time.sleep(1)
    startPlay()

def playRecursion():
    selectPossibleHand()
    time.sleep(2.5)

    try:
        retry = pyautogui.locateOnScreen(os.getcwd() + r"\images\retry.png", confidence=0.95)
        congrats = pyautogui.locateCenterOnScreen(os.getcwd() + r"\images\congrats.png", confidence=0.95)

        if retry:
            pydirectinput.moveTo(*retry)
            pydirectinput.click()
            time.sleep(1.8)
            startPlay()
        if congrats:
            print("\nWe passed the Poker Phase.\n")
            pydirectinput.moveTo(*congrats)
            pydirectinput.click()
            time.sleep(1)
            challenge = pyautogui.locateOnScreen(os.getcwd() + r"\images\challenge.png", confidence=0.95)
            pydirectinput.moveTo(*challenge)
            time.sleep(0.2)
            pydirectinput.click()
            challengeLoop()

    except Exception as ex:
        print("Exception caught: ", ex)

# Main function
if __name__ == '__main__':
    # initialize killswitch thread
    kill_thread = threading.Thread(target=monitorKillProgram, daemon=True)
    kill_thread.start()
    time.sleep(1)

    # Setting scaled coordinates based on Developer's original coordinates + screen size into coordinates usable by User in their screen size.
    rel_x, rel_y = get_relative_pos(2110, 635, 2560, 1440)
    highPosX, highPosY = get_target_pixels(rel_x, rel_y)
    rel_x, rel_y = get_relative_pos(2110, 835, 2560, 1440)
    lowPosX, lowPosY = get_target_pixels(rel_x, rel_y)

    HIGH_BUTTON_POS = (highPosX, highPosY)
    LOW_BUTTON_POS = (lowPosX, lowPosY)

    # Scaling original coordinates from original resolution to user's resolution
    rel_x, rel_y = get_relative_pos(40, 430, 2560, 1440)
    regionNum1, regionNum2 = get_target_pixels(rel_x, rel_y)
    rel_x, rel_y = get_relative_pos(2400, 200, 2560, 1440)
    regionNum3, regionNum4 = get_target_pixels(rel_x, rel_y)

    REGION = (regionNum1,regionNum2,regionNum3,regionNum4)

    # Starting function
    checkPlayScreen()

    # Anything below this comment is strictly for debugging purposes.

    # // This will take a screenshot of a specific part of your screen (see pyautogui region documentation) and save it to your current working directory of the python script.
    # debug_screenshot = pyautogui.screenshot(region=(40,430,2400,200))
    # debug_screenshot.save("debug_screenshot.png")

    # playRecursion()
    # challengeLoop()
    # selectPossibleHand()