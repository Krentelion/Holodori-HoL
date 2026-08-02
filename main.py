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

# static global arrays to house rank numbers & values
RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]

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
    """Evaluates detected cards for Two Pair or One Pair.

    Returns:
        hand_type (str): 'TWO_PAIR', 'ONE_PAIR', or 'HIGH_CARD'
        cards_to_keep (list): Cards forming the pair(s)
        cards_to_reroll (list): Unmatched cards to be replaced
    """
    rank_groups = defaultdict(list)

    # Group detected cards by rank
    for card in cards:
        rank_groups[card["rank"]].append(card)

    # Identify ranks that have 2 or more cards (pairs)
    # Sorted by group size descending, then by rank high-to-low if needed
    paired_ranks = [
        rank for rank, group in rank_groups.items() if len(group) >= 2
    ]

    cards_to_keep = []

    # 1. Check for Two Pair
    if len(paired_ranks) >= 2:
        two_pairs = paired_ranks[:2]
        for rank in two_pairs:
            cards_to_keep.extend(rank_groups[rank][:2])

        # Any card not in cards_to_keep is marked for reroll
        cards_to_reroll = [c for c in cards if c not in cards_to_keep]
        return "TWO_PAIR", cards_to_keep, cards_to_reroll

    # 2. Check for One Pair (Fallback)
    elif len(paired_ranks) == 1:
        pair_rank = paired_ranks[0]
        cards_to_keep.extend(rank_groups[pair_rank][:2])

        # Unmatched cards to reroll
        cards_to_reroll = [c for c in cards if c not in cards_to_keep]
        return "ONE_PAIR", cards_to_keep, cards_to_reroll

    # 3. No Pairs found
    else:
        return "HIGH_CARD", [], cards  # Keep nothing, reroll all cards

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
    all_cards = detect_cards()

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

def selectTwoPair():
    pydirectinput.moveRel(0, 100, 0.2)
    time.sleep(0.2)
    changeCardButton = pyautogui.locateCenterOnScreen(os.getcwd() + r"\images\changecardbutton.png", confidence=0.95)
    REROLL_BUTTON_POS = (changeCardButton.x, changeCardButton.y)

    # ===================================================
    # STEP 1: Scan initial cards & hold any One/Two Pair
    # ===================================================
    print("--- STEP 1: Scanning Initial Hand ---")
    cards = detect_cards()
    print(f"Initial cards: {[c['rank'] for c in cards]}")

    hand_type, to_keep, to_reroll = evaluate_hand_and_reroll(cards)
    print(f"Initial Hand: {hand_type}")

    if hand_type in ["TWO_PAIR", "ONE_PAIR"]:
        print(f"Holding cards to keep: {[c['rank'] for c in to_keep]}")
        for card in to_keep:
            pydirectinput.moveTo(card["pos"][0], card["pos"][1])
            pydirectinput.click()
            time.sleep(0.15)
    else:
        print("No pairs found. Holding nothing.")

    # ===================================================
    # STEP 2: Trigger Reroll
    # ===================================================
    print("\n--- STEP 2: Rerolling Hand ---")
    pydirectinput.moveTo(*REROLL_BUTTON_POS)
    pydirectinput.click()

    # CRITICAL: Wait for the deal/draw animation to completely finish!
    time.sleep(1.5)

    # ===================================================
    # STEP 3: Re-scan the NEW hand to check for Two Pair
    # ===================================================
    print("\n--- STEP 3: Re-scanning Hand Post-Reroll ---")
    new_cards = detect_cards()
    print(f"New cards on board: {[c['rank'] for c in new_cards]}")

    # Re-evaluate the fresh board
    final_hand_type, final_keep, final_reroll = evaluate_hand_and_reroll(
        new_cards
    )

    # Check if the outcome is Two Pair
    if final_hand_type == "TWO_PAIR":
        ranks = set(c["rank"] for c in final_keep)
        print(f"\n🎉 SUCCESS: Got a Two Pair! ({' and '.join(ranks)}s)")

    elif final_hand_type == "ONE_PAIR":
        print(
            f"\nEnded with One Pair of {final_keep[0]['rank']}s. (Missed Two Pair)"
        )

    else:
        print("\nEnded with High Card. (Reroll missed)")

def challengeLoop():
    winning = True
    finished = False
    print("challenge time")

    time.sleep(1)
    while winning or not finished:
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
    selectTwoPair()
    time.sleep(2)

    try:
        retry = pyautogui.locateOnScreen(os.getcwd() + r"\images\retry.png", confidence=0.95)
        congrats = pyautogui.locateCenterOnScreen(os.getcwd() + r"\images\congrats.png", confidence=0.95)

        if retry:
            pydirectinput.moveTo(*retry)
            pydirectinput.click()
            time.sleep(1.5)
            startPlay()
        if congrats:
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

    # Starting function
    checkPlayScreen()

    # Anything below this comment is strictly for debugging purposes.

    # // This will take a screenshot of a specific part of your screen (see pyautogui region documentation) and save it to your current working directory of the python script.
    # debug_screenshot = pyautogui.screenshot(region=(40,430,2400,200))
    # debug_screenshot.save("debug_screenshot.png")

    # playRecursion()
    # challengeLoop()