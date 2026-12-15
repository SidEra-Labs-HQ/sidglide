# Changelog

## Unreleased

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
