# Human README

This is basically an AI-powered IFTTT (If This Then That) I wanted to write to exist between [Frigate](https://github.com/blakeblackshear/frigate) and [Home Assistant](https://github.com/home-assistant), to bridge more advanced chains/checks using increasingly powerful self-hosted AI models as needed. No testing has been done with cloud models.

It's possible some of this functionality might already be natively included in those open source projects, I just wanted to build on it and use some spare computer hardware I have at home.

This is a work in progress. The Frigate side is a stub, the Home Assistant webhook works but I have not wired an automation to it yet. I was testing with 2 clips from my own camera footage (one of a family member arriving in their Tacoma, another of the amazon delivery guy dropping something off), looping and pretending to be a live RTSP stream like a Eufy/Wyze/Reolink Cam. Integration functionality is not guaranteed.

Use cases I'm working on:
- Hand gestures to control smart home stuff, like 2 fingers to turn on TV and open Netflix, 3 fingers for Prime Video, "ok" hand gesture to turn it all off (basic CPU or iGPU model can handle this)
- Using the specific make/model of vehicle to determine who has arrived. Facial detection at a distance with mediocre quality video can't tell my wife apart from her sister, but she has a black Tacoma and we don't. Escalating to a smarter model to determine the exact vehicle allows me to be notified her sister is at the door, without it erroneously triggering every time my wife walks up.
- Further escalation can be made to a model that can actually "watch videos", sound included, which is cheaper per second of footage and a lot simpler than frame by frame "seeing" plus some separate audio "hearing" model. For this I tested with Nemotron-3-Nano-Omni-30B-A3B-Reasoning. This part gets _much_ slower on my hardware. I use it for checking someone delivered a package versus stealing one, and it hears the doorbell too (see Limitations for what that cost to get working).

The AI written README below gets into much more detail on how this works.

# lookout

Tiered AI escalation for home camera feeds. A cheap local detector watches every
frame, a rules file says which detections deserve a closer look and what
question to ask, a priority scheduler decides who gets the scarce VLM time
first, and answers turn into Home Assistant actions.

```
camera ──► YOLO (CPU, ~20 ms/frame) ──► "a car arrived" ──► chain
                                                              │
        ┌─────────────────────────────────────────────────────┘
        ▼
  step 1  image          → small VLM   "grey van, black Tacoma, or other?"
  step 2  image_sequence → small VLM   "did someone in a vest take a package toward the house?"
  step 3  video_clip     → omni model  "did they set it down, or pick one up?"
        │
        ▼
  action: notify / HA webhook
```

Each tier only runs when the tier below genuinely can't answer. A COCO detector
can say `car`. It cannot say `black Tacoma`, cannot say which door the
passenger used, and cannot tell a delivery from a porch theft. Those are
prompts, not models: adding a condition is a config edit.

## Status

Working end to end against a live RTSP camera, with real models behind a
LiteLLM proxy. See *Limitations* for the honest list of rough edges.

## Run it

Everything below needs Python 3.11+ and [uv](https://docs.astral.sh/uv/).
The checked-in `.python-version` selects Python 3.14 for development and CI;
all Docker stages inherit the same Python 3.14/Trixie base. Python 3.15 is held
until OpenVINO and CPU torch/torchvision wheels support it. Update the Docker
base and `.python-version` together when lifting that hold.

```
uv sync
uv run pytest
```

### 1. Offline, no camera, no GPU, no network

The engine, scheduler, and chains on a virtual clock with canned events and a
scripted model. This is the fastest way to see the whole state machine work.

```
uv run python -m lookout replay \
  --config config/chains.example.json \
  --events fixtures/sample/driveway-replay.jsonl \
  --answers fixtures/sample/fake-vlm-answers.json
```

Seventy seconds of "footage" replays in milliseconds. The trace shows every
trigger, dispatch, answer, retry, and action.

The same thing in Docker:

```
docker build -t lookout .
docker run --rm lookout
```

The image carries the detector already exported to OpenVINO, so the live
commands below run in it with no network access to fetch weights and no
writable models directory. It has no torch in it: lookout runs the export on
the OpenVINO runtime directly.

Every trusted branch push now audits all locked dependencies (including the
export-only extra), runs pytest, builds the complete Linux image and exercises
the shipped detector and offline replay without network access, as a non-root
user with a read-only filesystem. It also checks the system and certifi CA
bundles for the compromised emSign/AAA trust paths. Only a validated `main`
build pushes `lookout:main`; a branch build never publishes that tag. The
registry and runner still come from the `REGISTRY` and `RUNNER` repository
variables, with registry credentials supplied by the private runner.

Renovate refreshes transitive lock pins on weekdays. A separate weekday run
of the same workflow audits the lock against OSV without building or publishing
an image. Run that check locally with `uv audit --locked --preview-features audit-command`
(uv's built-in OSV audit, still marked experimental).
The certifi, Pillow and urllib3 constraints in `pyproject.toml` record security
floors. Advisory matches include build-only and other-platform dependencies;
they do not establish exploitability in the running service.

### 2. A real camera, or a fake one

lookout reads anything OpenCV can open: a file path, an RTSP URL, a device
index. To develop without a camera, loop a clip through
[MediaMTX](https://github.com/bluenviron/mediamtx) with the config in
`fixtures/sample/mediamtx.yml`. That also gives you the recorder the video
steps fetch clips from.

Watch the detector alone, no models involved:

```
uv run python -m lookout tier1 --config config/chains.example.json \
  --camera driveway --source rtsp://<host>:8554/driveway --max-seconds 120
```

Outside the image, the first run needs the OpenVINO export, and making it
needs Ultralytics and torch, which are an optional extra (so is
`"backend": "torch"` in the config). Once:

```
uv sync --extra torch
```

The first detector run then exports `yolov8n_openvino_model/` into
`--models-dir` (default: the working directory), and from then on only the
export is used. Point `--models-dir` at an existing export to skip all this.

### 2b. Frigate instead of the built-in detector

If a [Frigate](https://frigate.video) NVR already watches the camera, lookout
can take its triggers from Frigate's object tracker instead of running YOLO
itself (`"tier1": "frigate"` on the camera). Frigate publishes every tracked
object to `frigate/events` over MQTT; lookout raises one event per object, the
first time it is stationary in one of the camera's `zones` *and* has travelled
at least `min_travel` box sizes since lookout first saw it. Passing traffic
never stops in the zone, and a car parked when Frigate or lookout restarted
never travels, so neither fires. The step's image is Frigate's snapshot of
that object, cropped to it (`crop: false` for the whole frame).

```json
"frigate": {
  "url": "http://<frigate>:5000",
  "mqtt": { "host": "<broker>", "username": "lookout", "password_env": "LOOKOUT_MQTT_PASSWORD" }
},
"cameras": {
  "driveway": { "tier1": "frigate", "frigate": { "camera": "outside", "zones": ["driveway"] } }
}
```

A Frigate camera supplies one snapshot per arrival, not a frame stream, so
only `image` steps can run on it; config load rejects the others. No detector
is loaded unless some camera uses `"tier1": "yolo"`. Watch arrivals alone,
saving each snapshot:

```
uv run python -m lookout tier1 --config config/frigate.local.json \
  --camera driveway --save-snapshots /tmp/arrivals
```

### 3. The whole thing

Point the models registry at an OpenAI-compatible endpoint that serves the
capabilities your chains use. The demo uses a LiteLLM proxy in front of two
llama.cpp servers; which cards, quants, and hosts sit behind it is the proxy's
business, not this repo's.

```
cp config/chains.example.json config/chains.local.json   # gitignored; edit endpoints and cameras
uv run python -m lookout check --config config/chains.local.json
uv run python -m lookout run --config config/chains.local.json --stop-after-actions 1
```

## Configuration

One JSON file. `python -m lookout check` validates it and prints what it
defines. Every cross-reference is checked at load time, so a bad model swap is
a startup error with a message naming the chain, step, and value, never a
runtime surprise.

| Section | What it holds |
|---|---|
| `models` | name → endpoint, model id, `capabilities` (`image`, `image_sequence`, `video_clip`), optional `api_key_env` |
| `cameras` | name → `source` URI, optional `clips` (a MediaMTX playback endpoint and path, required by any `video_clip` step); or `"tier1": "frigate"` with a `frigate` block (camera name in Frigate, zones, `min_travel`, `crop`) |
| `frigate` | Frigate's API `url` and its MQTT broker (`host`, `port`, `username`, `password_env`, `topic_prefix`); required by any Frigate camera |
| `tier1` | detector model and backend, confidence thresholds, debounce, analysis and buffer frame rates |
| `actions` | `sink`: `mock` (logs what it would do) or `ha_webhook` with `ha_webhook_url`, or `ha_webhook_url_env` naming a variable that holds it |
| `chains` | trigger, steps, windows, outcomes; or `on_trigger` for a chain with no steps |

### A chain

```json
{
  "id": "driveway-arrivals",
  "camera": "driveway",
  "trigger": { "label": ["car", "truck"], "priority": 10 },
  "window":  { "before_s": 2, "after_s": 8, "frames": 6 },
  "max_age_s": 900,
  "steps": [ ... ]
}
```

- **trigger** matches a detector label (or any of several: COCO flips a pickup
  between `car` and `truck`). `priority` orders competing chain starts.
- **window** is how much stream a step looks at, relative to the trigger:
  `before_s` back, `after_s` forward, sampled into `frames`. A step cannot
  dispatch until `after_s` has elapsed, because that footage doesn't exist
  yet. An elderly visitor who takes thirty seconds to get out is
  `"after_s": 30`.
- **max_age_s** bounds a run. A step that keeps answering "not yet" would
  otherwise hold the chain forever and block the next real arrival.

### A step

```json
{
  "id": "check-driver",
  "model": "qwen3-vl",
  "payload": "image_sequence",
  "priority": 60,
  "timeout_s": 60,
  "prompt": "These frames follow a grey van parking. Does a person in a reflective vest take a package from the van and head toward the house? Answer exactly one of: DELIVERY_IN_PROGRESS, PERSON_NO_PACKAGE, NOBODY_YET.",
  "outcomes": {
    "DELIVERY_IN_PROGRESS": { "next": "confirm-delivery" },
    "PERSON_NO_PACKAGE":    { "action": { "type": "notify", "message": "Unknown grey van in driveway" } },
    "NOBODY_YET":           { "retry_in_s": 5 }
  }
}
```

- **payload** must be in the model's declared `capabilities`, or the config
  fails to load. That's the gate that makes swapping models safe.
- **priority** is the queue priority of the inference job. Higher wins. A
  gesture chain at 100 jumps ahead of a driveway classification at 50; nothing
  is preempted mid-call.
- **outcomes** map the model's answer to exactly one of: `next` step, `end`,
  fire an `action`, or `retry_in_s` seconds later on a fresh window. Answers
  are matched exactly, then case-insensitively, then as a whole word inside
  prose, since models like to explain themselves. An answer only counts if it
  names exactly one outcome: "DELIVERED or TAKEN" and "not DELIVERED" are not
  answers. When a reply runs over several lines, its last line decides.
- **unclear** (optional) names the outcome to take when the answer can't be
  read that way, typically the step's "keep watching" retry. Without it, an
  unreadable answer resets the chain. It may not name an outcome that fires
  an action; the config fails to load if it does.

### A chain with no steps

```json
{
  "id": "tv-off",
  "camera": "living-room",
  "trigger": { "label": "gesture:ok_sign", "held_frames": 8, "priority": 100 },
  "steps": [],
  "on_trigger": { "action": { "type": "ha_webhook", "service": "tv_off" } }
}
```

Finger counting is cheap-model territory (MediaPipe on a CPU), so these chains
escalate to nothing: the action fires at tier one, with `held_frames` as the
intent filter. The tier boundary is empirical and movable in both directions.
(The gesture source itself is not built yet; the chains show the schema.)

## How it works

- **`tier1.py`** — YOLOv8n exported to OpenVINO (baked into the image at build
  time; exported on first run outside it) over an OpenCV capture. The export
  runs on the OpenVINO runtime with lookout's own letterbox and NMS, the same
  arithmetic as Ultralytics' predictor, so neither Ultralytics nor torch is
  needed at runtime; PyTorch through Ultralytics stays as the optional `torch`
  backend. Detections become events through
  count-rise hysteresis per label group (car, truck and bus count as one,
  because COCO flips a parked pickup between car and truck): fire when the
  count rises above its baseline and stays there, let the baseline follow the
  count back down. A parked car is scenery, not an arrival. Objects are
  counted down to a low confidence so they don't flicker, but only a
  confident newcomer fires. And a newcomer that lands on a *known spot*, one
  where something sat for `settle_s` within the last `memory_s`, is a parked
  car coming back from a detection dropout and is absorbed, not fired. On
  the first real-camera soak that was 94% of all triggers; the same 19
  minutes of footage went from 42 events to 10, while the delivery van and
  the Tacoma still fired on their clips.
- **`frames.py`** — a per-camera ring buffer of JPEG frames, sized from the
  config, and the window sampler.
- **`engine.py`** — the chain state machine. One active run per chain. Time
  is injected, so the same engine runs on a virtual clock for replay and the
  wall clock live.
- **`scheduler.py`** — one priority heap per model, a worker that sleeps on a
  condition and drains the queues for the models it serves. A second host
  serving one model is a second worker with a shorter list.
- **`vlm.py`** — the OpenAI-compatible client. Sequences interleave a text
  part between images because llama.cpp merges consecutive images into one
  video input. Clips go as an OpenAI-style `video_url` part (a
  `data:video/mp4` URL), which LiteLLM passes through.
- **`clips.py`** — fetches a time range from a MediaMTX recorder as MP4,
  audio track included. Whether the server actually uses that track is the
  server's business; see *Limitations* for the one I tested against.
- **`metrics.py`** — every inference call, detector frames included, is timed
  into a Prometheus histogram labelled by model and tier, served at
  `/metrics` when `metrics.port` is set.
- **`actions.py`** — the mock sink logs what it would do; the Home Assistant
  sink POSTs each action as flat JSON to a webhook trigger, so an automation
  on the HA side decides what "notify" means in that house.

## Why not a cheap model all the way down

Three honest points.

1. The demo conditions need reasoning a detector doesn't have: make and colour
   of a vehicle, which door someone used, whether they carried a package
   toward the house, whether a package was set down or picked up. Those are
   relational, fine-grained, or temporal questions.
2. Where a specialised small model could encroach, gesture recognition being
   the honest example, the VLM buys open-vocabulary configuration. A new
   condition is a prompt edit, not a data collection and retraining cycle.
3. The tier boundary is a config decision, not an architectural one. When a
   cheap model proves sufficient for a condition, promoting it down to tier
   one is exactly what the steps-less chains do. The design treats that as
   the expected outcome, not a refutation.

## Limitations

- The built-in detector has no object tracking. Passing traffic still fires:
  each car crossing the street at a fresh spot is a count rise, and the VLM's
  "other, end" outcome absorbs the cost (about 30 an hour on this camera in
  daylight). The Frigate source doesn't have this problem (it fires on
  tracked objects that stop in a zone); the built-in path would need its own
  stationarity check, which is not built.
- The Frigate source's arrival needs Frigate to call the object stationary,
  which takes a few seconds after it stops (Frigate's
  `detect.stationary.threshold`). And it only triggers image steps.
- The spot memory can't tell a returning car from its twin: a different car
  parking where another one sat within `memory_s` is absorbed.
- A looping fake camera has a seam where the scene cuts; the debouncer sees
  an arrival there. Real cameras don't do that.
- Capture-to-event lag is about two seconds at 1080p on a laptop CPU.
- Clip steps fetch the MP4 on the engine's tick thread. A few MB over a LAN;
  fine at this scale, not at fifty cameras.
- `video_clip` steps rely on a server that accepts a `video_url` part.
  llama.cpp's server does from release b11136 on (#27921, an alias of its own
  `input_video`), and so does vLLM. Upstream llama.cpp feeds frames only; true
  audio and temporal video for Nemotron Omni need the `llama.cpp-omni` fork,
  which predates b11136, so that change has to be backported onto it.
  `input_video` itself would be simpler for the server, but LiteLLM's message
  validation rejects any content type outside the OpenAI set, and `video_url`
  is in it.
- The audio only just made it. The fork's build I first ran logged "failed to
  decode the video's audio track — audio track skipped, frames only" for every
  recorder clip, so the first round of live Nemotron answers was reached from
  frames alone. The cause was in the fork, not here: its audio pass demuxed a
  buffer over ffmpeg's `cache:pipe:0` with the video discarded, and the mov
  demuxer's seeks yield no samples for a well-formed MP4. A 30-line patch that
  spools the buffer to a temp file fixed it. Verified on a recorder clip: asked
  only what it heard, the model answered "a man speaks the words 'alarm' and
  'doorbell' while a doorbell chimes". Audio costs about 12 prompt tokens per
  second of clip on top of the video and roughly 5% more wall time.
- Clips are slow. Thirty seconds of video at the fork's sampling is about
  5,000 prompt tokens; on a 32 GB MI50 over Vulkan that's two and a half
  minutes. The video step is the slow tier by design: low priority, long
  timeout, dispatched only after the cheap steps have earned it.
- The gesture tier-one source is not implemented; those chains are config only.
- Single worker, single process. Multi-host is a design property, not a
  tested feature.
