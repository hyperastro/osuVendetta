# osu! Vendetta

Welcome to the osu! Vendetta!

Our goal is to train an AI model to analyze osu! replays and catch cheaters with a high degree of accuracy.

## How You Can Contribute: 
  - Submit Replays: Help us improve our model by submitting both cheated and non-cheated replays on our Discord server.
  - Contribute to the Codebase: If you're a developer, your contributions to our codebase would be greatly appreciated.

By participating, you'll be playing a crucial role in making osu! a fairer and more enjoyable game for everyone. Thank you for your support!

Join our Discord: https://discord.gg/BDU3W22HEW
   
---

<img width="1094" height="700" alt="image" src="https://github.com/user-attachments/assets/6a04b5dc-5b1f-45a5-a29b-033da32ed3bd" />

---

## 1. Requirements
- .Net 11
- (Optional) Cuda (Linux/Win)

## 2. Usage
  1. Start osuVendetta.CLI.exe
  2. (Optional) Open Settings

Config is located inside .\Config\CLIConfig.cfg

---

## Legacy

**osu! report web scraper script**
- Python 3.10
- Reddit API key
- Depdencies:
    - ``pip install praw``

Running:
- Input your api key in the script and run it.
    - It should return the scoreID of the play followed by the type of cheat
    - you can change the number of messages scraped by changing the limmit value, it is set to 100 by default
