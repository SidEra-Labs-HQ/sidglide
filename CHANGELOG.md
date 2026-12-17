# Changelog

## Unreleased

- Google Gemini is now a third model provider, next to NVIDIA Nemotron and local models. Set `GEMINI_API_KEY` (free
  at aistudio.google.com) and use `--provider gemini`, or leave `auto` to try NVIDIA, then Gemini, then local.
  Default model `gemini-flash-latest`, asked to think only a little (`SIDGLIDE_GEMINI_EFFORT=low`) for quick answers.
  `sidglide check` now takes `--provider`. Google API keys are blocked from being typed and redacted from logs.
- New optional live tests run four different prompts (search box, checkbox, menu, save shortcut) against fake
  screens for each configured provider.

- If you move the mouse while the model is deciding and its answer is "done", the run now finishes as done instead of
  stopping. "done" sends no input. Any click or typing planned before it is still held back, and Escape twice still
  stops the run. If you take over while earlier actions in the same reply are still running, "done" isn't claimed,
  because that work may not have finished; SidGlide pauses instead.

- Batched actions now wait for the screen to settle between steps. Before, after pressing Win, SidGlide typed straight
  away, before the Start menu had opened, so the text and the Enter went to the wrong place. Key presses get up to
  0.6 s to show a change; other actions 0.35 s; anything that settles sooner moves on sooner.
- Typing that ends in a single Enter ("notepad" + Enter) now types the text, waits for results to appear, then
  presses Enter, so Enter doesn't pick a half-loaded result.

- `--dry-run` now stops after the first step that would click or type and reports it, instead of planning the same
  step until the step limit. Steps that would need your OK are marked rather than asked about. A dry run that plans a
  step exits with success.

## 0.1.0

First version.

- `sidglide run "task"`: looks at the screen and clicks, types, scrolls and drags to do the task.
- Uses NVIDIA Nemotron vision models through NVIDIA's API, or any local OpenAI-compatible vision model, with
  automatic fallback between them.
- Escape twice stops it from any window; moving the mouse pauses it; typed lines redirect it mid-task (Windows).
- Asks before sending, posting, buying, paying, deleting and similar steps; refuses to type keys, tokens and card
  numbers.
- Speed: one image per step, batched actions, screen-settle detection, pooled connections, retries with backoff.
- `--dry-run`, `--log`, `--save-frames`, `--grid`, `--reasoning`, `--speed default|fast|careful`.
- `sidglide check`, `sidglide models`, `sidglide shot`.
