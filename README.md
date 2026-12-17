# SidGlide

**Tell your computer what to do, and watch it happen.**

SidGlide looks at your screen, decides what to click and type, and does it while you watch. You type the task in
plain words. You can stop it, take over, or redirect it at any time. It asks you before anything that sends, buys,
pays or deletes.

It runs on NVIDIA's free Nemotron models through NVIDIA's API, on Google's Gemini through its free tier, or on any
vision model on your own machine through an OpenAI-compatible server (llama.cpp, Ollama, LM Studio, vLLM). It is free and open source under the MIT licence.

```text
> sidglide run "open Notepad and write a shopping list: eggs, milk, bread"
SidGlide 0.1.0 | model: nvidia (nvidia/nemotron-nano-12b-v2-vl) | speed: default
To stop, press Escape twice. Moving the mouse pauses it. Type here at any time to give it guidance.
[1] The desktop is showing; open the Start menu search.
  press win
[2] Search is open; type Notepad and press Enter.
  type 'notepad\n'
[3] Notepad is open with an empty page; type the list.
  type 'Shopping list\neggs\nmilk\nbread\n'
[4] The list is written.

DONE: Opened Notepad and wrote the shopping list.
4 steps in 9.8s (6.1s waiting for the model).
```

(The run above is illustrative; real timings depend on the model and your connection.)

## Setup

You need Python 3.10 or newer.

```powershell
cd SidGlide
pip install -e .
```

On macOS and Linux also install the mouse and keyboard driver: `pip install -e ".[desktop]"`. On Windows nothing
else is needed.

### Option A: NVIDIA's free API (recommended)

1. Sign in at [build.nvidia.com](https://build.nvidia.com) and create an API key. It's free for development use,
   within NVIDIA's rate limits.
2. Put the key in an environment variable. Never paste it into a file or a chat. In PowerShell, for this window only:

   ```powershell
   $k = Read-Host "NVIDIA API key" -AsSecureString
   $env:NVIDIA_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR([Runtime.InteropServices.Marshal]::SecureStringToBSTR($k))
   ```

   To keep it for future windows, use Windows Settings → "Edit environment variables for your account".
3. Check it works:

   ```powershell
   sidglide check
   ```

The default model is `nvidia/nemotron-nano-12b-v2-vl`, a Nemotron vision-language model. To see the Nemotron and
vision models your key can use, run `sidglide models`, then pick one with `--model` or `SIDGLIDE_MODEL`.

### Option B: Google Gemini's free tier

1. Sign in at [aistudio.google.com](https://aistudio.google.com) and create an API key. The free tier has daily
   and per-minute limits, and Google may use free-tier prompts (screenshots included) to improve its products. Read
   its terms before sending anything private.
2. Put it in an environment variable the same way:

   ```powershell
   $k = Read-Host "Gemini API key" -AsSecureString
   $env:GEMINI_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR([Runtime.InteropServices.Marshal]::SecureStringToBSTR($k))
   sidglide check --provider gemini
   ```

The default model is `gemini-flash-latest`, Google's name for its newest Flash model. SidGlide asks it to think
only a little (`SIDGLIDE_GEMINI_EFFORT=low`) so it answers quickly; `--reasoning` asks for more.

### Option C: a model on your own computer

Any OpenAI-compatible server works if its model can read images. With llama.cpp, start `llama-server` with a
vision model and its `--mmproj` file, then:

```powershell
$env:SIDGLIDE_LOCAL_BASE_URL = "http://127.0.0.1:8080/v1"
$env:SIDGLIDE_LOCAL_MODEL = "your-model-name"
sidglide check
```

If more than one is set, SidGlide tries NVIDIA, then Gemini, then the local model, and moves to the next when one
fails (rate limit, network, outage). It keeps using whichever one last worked. Use `--provider nvidia`,
`--provider gemini` or `--provider local` to pick one.

Small local models are much worse than Nemotron at finding the right spot on the screen. Expect more misses.

## Usage

```powershell
sidglide run "rename every .txt file on the desktop to start with 2026-"
sidglide run --dry-run "open the calculator and work out 17 x 23"   # shows its first step, touches nothing
sidglide run --speed fast "..."      # smaller screenshots, no mouse glide
sidglide run --speed careful "..."   # bigger screenshots, more patience with slow apps
sidglide run --grid "..."            # draws a coordinate grid on screenshots to help the model aim
sidglide run --reasoning "..."       # lets Nemotron think before acting: slower, sometimes more accurate
sidglide run --log run.jsonl "..."   # text-only log of every step
sidglide shot what-the-model-sees.jpg
```

Leave the task out (`sidglide run`) and SidGlide asks for it.

A dry run stops after the first step that would click or type, because nothing really happens on screen and the
model would otherwise plan the same step again and again. Steps that would need your OK are marked "would ask you
first" instead of asking. Secrets are still refused.

### You stay in charge

| You want to | Do this |
|---|---|
| Stop | Press **Escape twice** quickly, from any window (Windows). Or press Ctrl+C in the SidGlide window |
| Take over | Move the mouse. SidGlide pauses until you press Enter in its window, or type `stop` |
| Redirect it | Type a line in the SidGlide window at any time, e.g. `use Firefox, not Edge`. It is used from the next step |
| Approve a risky step | SidGlide shows the step and why it was flagged. Type `y` to allow it; anything else skips it |

SidGlide asks before:

- any step the model marks as sensitive (it is told to mark sending, posting, buying, paying and deleting);
- clicks and key presses whose stated purpose mentions sending, submitting, posting, deleting, buying, paying,
  ordering, transferring, confirming and similar words;
- Shift+Delete, Ctrl+Enter, Alt+S, Alt+F4 and Ctrl+Shift+Delete;
- typing anything that looks like a destructive command (`rm -rf`, `del /s`, `format`, `git push --force`, ...).

It refuses to type anything that looks like an API key, access token, private key or payment card number. The model
is told to ask you to type passwords yourself.

### Settings

| Environment variable | Default | Meaning |
|---|---|---|
| `NVIDIA_API_KEY` | none | Your key from build.nvidia.com |
| `SIDGLIDE_MODEL` | `nvidia/nemotron-nano-12b-v2-vl` | Model on NVIDIA's API |
| `SIDGLIDE_NVIDIA_BASE_URL` | `https://integrate.api.nvidia.com/v1` | NVIDIA endpoint |
| `GEMINI_API_KEY` | none | Your key from aistudio.google.com (`GOOGLE_API_KEY` also works) |
| `SIDGLIDE_GEMINI_MODEL` | `gemini-flash-latest` | Model on Gemini's API |
| `SIDGLIDE_GEMINI_EFFORT` | `low` | How much Gemini thinks: `minimal`, `low`, `medium` or `high` |
| `SIDGLIDE_GEMINI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai` | Gemini endpoint |
| `SIDGLIDE_LOCAL_BASE_URL` | none | Local OpenAI-compatible server, e.g. `http://127.0.0.1:8080/v1` |
| `SIDGLIDE_LOCAL_MODEL` | `local` | Model name to send to the local server |
| `SIDGLIDE_LOCAL_API_KEY` | none | Only if your local server wants one |
| `SIDGLIDE_PROVIDER` | `auto` | `auto`, `nvidia`, `gemini` or `local` |
| `SIDGLIDE_SPEED` | `default` | `default`, `fast` or `careful` |
| `SIDGLIDE_MAX_STEPS` | `40` | Give up after this many steps |
| `SIDGLIDE_REASONING` | `false` | Nemotron thinking mode |
| `SIDGLIDE_GRID` | `false` | Coordinate grid on screenshots |
| `SIDGLIDE_MAX_IMAGE_BYTES` | `170000` | Largest screenshot sent, as base64 |
| `SIDGLIDE_TIMEOUT` | `60` | Seconds to wait for the model |

## How it works

Each step SidGlide:

1. takes a screenshot of your main screen and shrinks it to fit a size budget (NVIDIA's API turns away big inline
   images);
2. sends that one image, the task, your guidance and a short text history of earlier steps to the model;
3. reads back a small JSON plan: one sentence of reasoning and up to 5 actions (click, type, key, scroll, drag,
   wait, zoom, ask, done), with positions on a 0-1000 grid;
4. checks each action against the safety rules, asks you where needed, and carries it out;
5. waits for the screen to stop changing, then goes again.

What makes it quick:

- Only the newest screenshot is sent, never the whole history of images.
- The model can batch steps that don't move each other ("click the search box, type, press Enter"). If the screen
  changes under a batch, the rest is dropped and SidGlide looks again, so batching doesn't cause misclicks.
- Thinking mode is off by default (`/no_think`), and replies are capped at a few hundred tokens.
- The HTTP connection is kept open between steps.
- Instead of sleeping for a fixed time after each action, it watches the screen and moves on as soon as it settles.
  If nothing changes within about a third of a second, it moves on straight away.
- Rate limits and server errors are retried with backoff. A failing endpoint is skipped for 30 seconds while the
  other one carries on.

What makes it sturdier:

- Model replies are parsed forgivingly (code fences, `<think>` blocks, trailing commas) but checked strictly
  (known action types, coordinates on the grid, valid key names, text length).
- A reply it can't use is sent back with the reason. Three unusable replies in a row end the run.
- If the same action keeps having no effect, the model is told to try something else. After five times the run
  stops.
- `zoom` lets the model take a closer look at small text or icons before clicking.
- On Windows, screenshots and clicks use the same pixels even on high-DPI screens. Where they differ (for example
  Retina Macs), coordinates are scaled.

Background on the design: [docs/analysis.md](docs/analysis.md).

## Privacy

- Screenshots go to the model you chose: NVIDIA's API (under NVIDIA's terms), Google's Gemini API (under Google's
  terms; free-tier data may be used to improve Google's products) or your own local server. Nothing else
  is sent anywhere.
- Screenshots are kept in memory only. They are written to disk only if you pass `--save-frames DIR`.
- `--log` writes text only (task, model's reasoning, actions, timings), with anything that looks like a key
  redacted.
- Your API key is read from the environment and never written to disk, logged or printed.

## Limits

Please read these before you rely on it.

- **It makes mistakes.** Vision models misread screens and miss small targets. Watch it, and use `--dry-run` for
  anything new. Don't leave it running unattended on anything that matters.
- **The safety rules are a net, not a wall.** They catch common risky steps but not every one. A click on an
  unlabelled button that sends an email will only be caught if the model flags it or says so in its reasoning.
- **No voice input yet.** You type tasks and guidance.
- **Screenshots, not live video.** It looks at the screen once per step, so fast-moving content (video, games) is
  beyond it.
- **Main screen only.** Other monitors aren't seen or clicked.
- **Windows is the main platform.** Escape-twice stop and mouse takeover only work on Windows; on macOS and Linux,
  stop it with Ctrl+C or PyAutoGUI's fail-safe (push the mouse into a screen corner). macOS also needs Screen
  Recording and Accessibility permission for your terminal.
- **Admin windows are off limits.** Windows blocks simulated input into UAC prompts and apps running as
  administrator when SidGlide isn't.
- **Speed depends on the model.** A step usually takes one model call. On NVIDIA's free tier that's typically a
  second or a few, plus rate limits if you run it hard. Local models on a CPU are much slower.
- **Free tier limits.** NVIDIA's and Google's free tiers have rate limits and their terms may change. SidGlide retries politely but
  can't get around them, and doesn't try to.
- **Model names change.** If a default model is retired, run `sidglide models` and set `SIDGLIDE_MODEL` (NVIDIA) or
  `SIDGLIDE_GEMINI_MODEL` (Gemini).

## Development

```powershell
pip install -e ".[test]"
python -m pytest              # about 220 tests, no key or network needed
python -m pytest -m live -rs  # optional: real model calls for each provider whose key or server is set
python -m ruff check src tests
```

The main tests mock the model API with `httpx.MockTransport` and drive a fake screen with a recording input
backend, so they never move your mouse. The live tests also use a fake screen: they check that a real model returns
usable actions, can hit a drawn button, and handle several different prompts (search box, checkbox, menu, save
shortcut).

## License

MIT. See [LICENSE](LICENSE). SidGlide is an independent project by SidEra Labs. It isn't affiliated with or
endorsed by NVIDIA, Google or any other company. "NVIDIA" and "Nemotron" are trademarks of NVIDIA Corporation;
"Gemini" is a trademark of Google LLC.
