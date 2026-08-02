# ABOUT

This repo is a collection of attempts at making a python program that'll automatically play High or Low in Hololive Dreams (also known as Holodori).

Why? I got really angry that I kept losing money over and over again, so I made this to have it play for me.

# USAGE

- This program does indeed run on your main monitor. I'm too bad and lazy to figure out how to make it run on another monitor. I also have doubts that Holodori won't be too happy if I hook into the application to take a couple of screenshots.

1. Install dependencies
   ```
   pip install -r requirements.txt
   ```
2. Open the game and sit at the following menu for High or Low.
   ![High or Low main menu.](/example.png)
3. Run `main.py`.
   - Do note that `main.py` will only look for One Pairs or Two Pairs, as that was the first iteration of my code.
   - `main_fork.py` looks for every available hand combinations in the game, but is significantly slower due to my approach.
   - Lastly, `main_fork_timecomplexity.py` in the beta branch does the same thing as main_fork.py, but loads the template images into memory, making it *almost* as fast as the first iteration `main.py`. Also, I haven't had the opportunity to fully test this version yet.
   - And if it wasn't obvious.. **make sure nothing is obscuring Holodori.** This does unfortunately include the Discord overlay, as I've found out the hard way.
4. Watch it do stuff. Occasionally, it'll mess up. Just play that round manually and restart from step 2.
