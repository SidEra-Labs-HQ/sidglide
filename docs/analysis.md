# Background: real-time voice and text computer-use agents

SidGlide is an independent project. It is not affiliated with, endorsed by or derived from any other company's
product. This note records the public behaviour that shaped its design. It was written on 15 December 2026 from
public announcements and news coverage only. No proprietary code, prompts, weights or assets were looked at.

## What prompted it

On 14 December 2026 OpenAI announced "Skydive", a mode in the ChatGPT desktop app for macOS that lets the model see
the screen and operate the computer while the user talks or types to it. Sources:

- OpenAI announcement: <https://openai.com/index/meet-skydive/>
- MacRumors: <https://www.macrumors.com/2026/12/14/openai-skydive-real-time-mac-control/>
- CNBC: <https://www.cnbc.com/2026/12/14/openai-rolls-out-skydive-lets-users-control-computer-by-talking-to-it.html>
- OpenAI developer forum post: <https://community.openai.com/t/meet-skydive-use-your-computer-at-the-speed-of-thought/1431315>

## What it does, per public material

- **Input:** a continuous video feed of the desktop rather than occasional screenshots, plus microphone audio fed
  straight into the model. Voice and text can be mixed in one session.
- **Output:** clicks, typing and app navigation. It can also draw annotations on an overlay and reply on screen.
- **Speed:** OpenAI's own figures say its response time is 17x (default) to 26x (fastest tier) faster than their
  earlier computer-use feature, with similar accuracy on the OSWorld benchmark and tasks taking about 2 minutes instead
  of 11. These figures haven't been checked independently.
- **User control:** a stop button, pressing Escape twice, or the start shortcut ends a session. Moving the mouse
  takes over, because user input beats agent input. The user can redirect it mid-task.
- **Review before risky steps:** it pauses and asks before actions such as sending a message or permanently
  deleting files. A separate safety check screens each planned step.
- **Privacy:** screen video and audio are said not to be stored. Transcripts, screen summaries and action records
  may be kept if safety checks flag something.
- **Availability:** macOS only, on paid tiers, drawing on existing usage limits. Windows is promised, with no date.
  There is no developer API.
- **Stated limit:** it still has to wait for slow apps and pages to respond.

## Which features matter most

1. A tight observe → act loop with small payloads, so each step is quick.
2. The user can always stop it or take over, instantly and without needing the agent's window focused.
3. Confirmation before irreversible or outward-facing steps (send, post, buy, pay, delete).
4. Redirecting it mid-task in plain language.
5. Not keeping screen images by default.
6. Waiting for the screen to settle instead of sleeping for a fixed time.

## How SidGlide maps to these

| Feature | SidGlide |
|---|---|
| Continuous screen feed | Fresh screenshot every step, shrunk to a byte budget; settle detection waits for the screen to stop changing, rather than streaming video |
| Fast steps | One model call per step, several actions per call when safe, no reasoning tokens by default, pooled HTTP connections, only the latest image is sent |
| Stop / take over | Double Escape stops from any window (Windows); moving the mouse pauses the agent |
| Redirect mid-task | Type a line in the terminal at any time; it is added to the next step |
| Review before risky steps | Rule-based checks plus a `sensitive` flag the model sets; you must type `y` |
| No secrets typed | Text that looks like an API key, card number or password is refused |
| Privacy | No screenshots saved unless you ask; logs are text only, with secrets redacted |
| Voice | Not included (see README limits) |
| Model | NVIDIA Nemotron vision models via NVIDIA's free API tier, or any local OpenAI-compatible vision model |
