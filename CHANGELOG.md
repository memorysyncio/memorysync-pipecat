# Changelog

All notable changes to `pipecat-memorysync` are documented here.

## 1.3.0 — 2026-12-03

Sends the optional `context` field of `POST /v1/memory/add_turn`, which
the MemorySync API takes since 3 December 2026. A server that does not
know the field ignores it, and everything else works.

- **Changed: the default `system_prompt` (the header of the recalled
  block)** is "Relevant memories (via MemorySync): what the user said
  before, and what their organization has stored:". Recall also returns the
  organization's memories (its connectors' and the web crawler's), which the
  old header ("Relevant memories from previous conversations") presented as
  the caller's own words. Code that matched on the old text should match on
  the new one, or set `system_prompt`.
- **A caller's utterance reaches the server whole.** A voice aggregator
  closes a user message at every pause, so "I'm allergic to" and "peanuts
  and shellfish" arrived as two turns and were extracted apart. Consecutive
  user messages are now ONE turn: when a new one arrives the run is sent
  joined, and the new piece is never sent alone. (The piece that came first
  was already sent on its own when it was the newest message; holding it
  back is what lost turns in 1.1.0. The joined turn carries the sentence.)
- **The assistant's question goes along as context.** The assistant message
  before a turn is sent in `context` (its end, 1,000 characters at most), so
  that "the window one, please" can be understood. It is never sent as a
  turn; the server takes no fact from it and stores nothing of it.
- **One memory block in the context, not one per turn.** The block of an
  earlier turn is taken out before the new one is inserted. Before, every
  caller turn with a recall hit added another block.
- **A failed send is tried again three times at most**, and a refusal that
  another try cannot cure (a key without write scope, a key without a
  project) is sent once. Before, every later frame sent every failed
  message again, without end.
- **A refusal the developer can fix is said once, at warning level**:
  `400 PROJECT_ID_REQUIRED` (the key has no project: pass `project_id=`),
  and 401/403. Before, a failed recall was logged nowhere and a failed send
  at debug level, so a wrong key looked like "no memories".
- The own memory block is told by its last line as well as its first:
  `system_prompt=""` no longer switches capture off, and a header that
  begins with a blank no longer lets the block out as a caller turn
  (`add_as_system_message=False`).
- A message in the context that is not a plain dict is passed over (it used
  to switch enrichment and capture off for the frame).
- `AsyncV1Api.add_turn` takes an optional `context`.
- Tests: 27. The fake server knows `context`, answers 403 on
  `GET /org/projects` for a key without `projects:read` and
  `400 PROJECT_ID_REQUIRED` for a key without a project when a test says
  so, and refuses an empty `user_id`.

## 1.2.1 — 2026-10-01

- Published the same day as 1.2.0. What separates the two was not written
  down at the time; the behaviour of 1.2.x is the one described under 1.2.0.

## 1.2.0 — 2026-10-01

- **Only the caller's turns are sent, as plain text.** Each new user message
  goes to `POST /v1/memory/add_turn` as it is, with `role: "user"` and no
  role prefix in the text. The idempotency seed is unchanged, so a turn an
  earlier version already sent is recognised and not extracted again.
- **Assistant messages are no longer sent.** The server stores only the
  durable facts it extracts from what the caller said; an assistant turn
  stores nothing and counts as one add, so sending it bought nothing.
- The turn text itself is not stored by the server: `memory_id` in the
  answer is always `null`, and the facts get their own ids.
- A key that cannot list projects (`GET /org/projects` answers 401/403: a
  dashboard-made key, an evaluation key) works through the tenant
  `"default"`, which the server binds to the key's own tenant.

## 1.1.1 — 2026-08-29

- **Immediate, loss-proof capture.** 1.1.0's turn-complete merging
  deferred the current utterance until the turn completed — on a browser
  disconnect that deferral raced the brief cancel salvage window and
  could lose the newest (usually most important) turn over slow
  networks. Capture is immediate again: every new user/assistant message
  is in flight the moment its frame passes, BEFORE the LLM replies.
  Junk filtering and fact extraction now happen server-side (the
  platform's low-value gate + conversational ingestion), so client-side
  merging is unnecessary. Suite: 17 checks on Pipecat v1.8.1, including
  the exact disconnect sequence that previously lost data.

## 1.1.0 — 2026-08-29

- **Turn-complete capture.** Voice aggregators split one utterance across
  several context messages at speech pauses; those fragments previously
  stored as separate rows ("and", "dinner", …). Consecutive new user
  fragments now merge into ONE verbatim turn, stored when the assistant
  reply completes the turn; an in-progress utterance is flushed as one
  merged turn at end of call. Assistant turns still store immediately,
  and a failed store releases its fragments for retry on the next frame.
- Delta-only and idempotency guarantees unchanged; suite grows to 17
  checks on Pipecat v1.8.1 (fragment merging, end-of-call tail flush,
  failed-store retry).

## 1.0.1 — 2026-08-29

- Metadata only: the source repository moved to
  `https://github.com/memorysyncio/memorysync-pipecat`; project URLs updated.
  No code changes.

## 1.0.0 — 2026-08-29

Initial release.

- `MemorySyncMemoryService`, a `FrameProcessor` for the position between the
  user context aggregator and the LLM service.
- Budgeted memory recall (default 1.2 s hard timeout) injected into every
  `LLMContextFrame` as a guarded system message — a slow or unreachable
  backend degrades to an unenriched frame, never a stalled reply.
- Delta-only capture with deterministic idempotency seeds: only turns not
  seen before are persisted, with role fidelity for user and assistant.
- Injection exclusion: the injected memory block is never re-captured.
- Graceful `EndFrame` flush (bounded 3 s window) and `CancelFrame` salvage.
- Tested with Pipecat v1.8.1 through `pipecat.tests.utils.run_test`
  (14-test suite).
