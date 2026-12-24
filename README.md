<p align="center">
  <a href="https://memorysync.io">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/memorysyncio/.github/main/assets/logo-mark-white.png">
      <img src="https://raw.githubusercontent.com/memorysyncio/.github/main/assets/logo-mark-black.png" alt="MemorySync" height="44">
    </picture>
  </a>
</p>

<h1 align="center">MemorySync for Pipecat</h1>

<p align="center"><b>Long-term memory for Pipecat voice agents.</b></p>

<p align="center">
  <a href="https://pypi.org/project/pipecat-memorysync/"><img src="https://img.shields.io/pypi/v/pipecat-memorysync?label=pypi&color=black" alt="PyPI version"></a>
  <a href="https://github.com/memorysyncio/memorysync-pipecat/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-black" alt="MIT license"></a>
  <a href="https://docs.memorysync.io/guides/pipecat"><img src="https://img.shields.io/badge/docs-memorysync-black" alt="Docs"></a>
</p>

<p align="center">
  <a href="https://docs.memorysync.io/guides/pipecat">Documentation</a> ·
  <a href="https://memorysync.io">Website</a> ·
  <a href="https://x.com/memorysyncio">X</a>
</p>

Your voice agent remembers callers across calls. `pipecat-memorysync` is one frame processor. It recalls what a caller said before, under a strict time budget, and saves the facts they share now in the background.

MemorySync's memory engine runs as a managed service. This repository is the open-source Pipecat integration for it.

## Installation

```bash
pip install pipecat-memorysync
```

You need Python 3.11 or later, `pipecat-ai` 1.x and a MemorySync API key. [Create an account](https://app.memorysync.io/register) (there is a free plan), select a project in the dashboard header, then create a key on the **My API Keys** page with **Read** and **Write** selected.

## Quickstart

Put the service between the user context aggregator and the LLM:

```python
from pipecat_memorysync import MemorySyncMemoryService

memory = MemorySyncMemoryService(
    api_key="ms_...",      # or set MEMORYSYNC_API_KEY
    user_id="caller-42",   # a stable id for this caller
)

pipeline = Pipeline([
    transport.input(),
    stt,
    context_aggregator.user(),
    memory,
    llm,
    tts,
    transport.output(),
    context_aggregator.assistant(),
])
```

Take `user_id` from your own system, such as an account id. A new id on every run starts from zero.

## Try it

[`examples/foundational.py`](examples/foundational.py) is a complete voice agent built on Deepgram, OpenAI and Cartesia. It needs `pipecat-ai` 1.3.0 or later.

```bash
git clone https://github.com/memorysyncio/memorysync-pipecat
cd memorysync-pipecat
pip install pipecat-memorysync "pipecat-ai[deepgram,cartesia,openai,silero,runner,webrtc]>=1.3.0"

export MEMORYSYNC_API_KEY=ms_...
export DEEPGRAM_API_KEY=...
export CARTESIA_API_KEY=...
export OPENAI_API_KEY=...

python examples/foundational.py
```

1. Open `http://localhost:7860/client`, connect and say: "My name is Alex and my favorite color is teal."
2. Disconnect and wait about 10 seconds. Facts are extracted in the background.
3. Refresh the page, connect again and ask: "Do you remember anything about me?"

On a slow home connection, raise `recall_timeout` (to `6.0`, for example) while you develop.

## How it works

- **Recall has a time budget.** By default a turn waits at most 1.2 seconds for memories. If they are late, the reply goes ahead without them.
- **Only new caller turns are sent.** MemorySync extracts the durable facts and stores those, not the turn text. The assistant's last message goes along as context, so "the window one, please" makes sense. It is never stored.
- **Every turn is sent right away.** It is on its way before the LLM replies. On `EndFrame`, pending sends get up to 3 seconds to finish. On `CancelFrame`, half a second.
- **Retries are safe.** A retried turn is recognized and not processed twice.
- **Errors stay out of the pipeline.** A timeout, an HTTP error or a plan limit means no memories for that turn. A rejected key is logged once as a warning.

## Configuration

`MemorySyncMemoryService(...)`

| Option | Default | Description |
| --- | --- | --- |
| `user_id` | required | The caller. Memories are stored and recalled under this id. |
| `api_key` | env `MEMORYSYNC_API_KEY` | Your MemorySync API key. |
| `session_id` | random | Groups the facts from one call. |
| `project_id` | none | Needed only when the key is not bound to a project. |
| `base_url` | env `MEMORYSYNC_BASE_URL`, else `https://api.memorysync.io` | API address. |
| `params` | defaults below | A `MemorySyncMemoryService.InputParams(...)`. |

`MemorySyncMemoryService.InputParams(...)`

| Option | Default | Description |
| --- | --- | --- |
| `top_k` | `6` | Memories recalled per turn, 1 to 20. |
| `recall_timeout` | `1.2` | Seconds a turn waits for recall. |
| `min_prompt_chars` | `8` | Skip recall for shorter messages. |
| `position` | `1` | Where the memory block goes in the context's message list. `1` is after the first message. |
| `add_as_system_message` | `True` | Add the block as a `system` message. `False` adds it as a `user` message. |
| `system_prompt` | built-in header | First line of the memory block. |

The service can be reused across pipeline runs. Call `await memory.aclose()` when your application shuts down.

## Documentation and support

- [Pipecat guide](https://docs.memorysync.io/guides/pipecat): the full example, billing and troubleshooting
- [Changelog](CHANGELOG.md) and [issues](https://github.com/memorysyncio/memorysync-pipecat/issues)
- [Other integrations](https://memorysync.io/integrations) that share the same memory
- Email: [rafay@memorysync.io](mailto:rafay@memorysync.io)

## Contributing

Issues and pull requests are welcome. Start with the [contributing guide](https://github.com/memorysyncio/.github/blob/main/CONTRIBUTING.md). To run the tests:

```bash
pip install -e . pytest pytest-asyncio
python -m pytest tests -q
```

## License

[MIT](https://github.com/memorysyncio/memorysync-pipecat/blob/main/LICENSE)
