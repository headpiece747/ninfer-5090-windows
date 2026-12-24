# Application State Machines

Inventory of explicit and implicit state machines across serving (`src/serve/`), runtime/engine (`src/runtime/engine/`), executors (`src/runtime/executor/`), and model sessions/frontends (`src/models/`), together with invariants, transition tables, and confirmed reachable invalid states/transitions.

---

## 1. Serving & HTTP Transport (`src/serve/`)

### 1.1 `HttpServer::RequestLifecycle` (`src/serve/http_server.h`, `src/serve/http_server.cpp`)
- **States:** `Pending`, `Done`, `Error` (`enum class State : std::uint8_t`, `http_server.h:61-65`).
- **State variables:** `std::atomic<State> state_{State::Pending}` (`http_server.h:71`), `owner_`, `context_`.
- **Invariants:**
  - Constructor records `record_request_start(context_)` (`http_server.cpp:245-248`).
  - `claim(terminal)` uses a single `compare_exchange_strong(Pending -> terminal, acq_rel)` (`http_server.cpp:250-253`), so at most one of `done()` or `failure()` transitions out of `Pending`.
  - `response_failure()` does not mutate `state_`; it logs post-generation transport/render/store errors (`http_server.cpp:263-265`).

| From | Event / Guard | To | Action |
|---|---|---|---|
| `(init)` | `begin_request(ctx)` | `Pending` | `record_request_start(ctx)` (`http_server.cpp:245-248, 273-275`) |
| `Pending` | `done(outcome)` / `claim(Done)` | `Done` | `record_request_done(ctx, outcome)` (`http_server.cpp:255-257`) |
| `Pending` | `failure(err)` / `claim(Error)` | `Error` | `record_request_failure(ctx, err)` (`http_server.cpp:259-261`) |
| `Done \| Error` | `done()` / `failure()` / `!claim(...)` | `(unchanged)` | No-op (`http_server.cpp:250-261`) |
| `Pending \| Done \| Error` | `response_failure(err)` | `(unchanged)` | `record_response_failure(ctx.id, err)` (`http_server.cpp:263-265`) |

### 1.2 `SseTransport` & `HttpGenerationStream` (`src/serve/http_transport.h`, `src/serve/http_transport.cpp`)
- **State variables:** `started` (`std::atomic<bool>{false}`), `cancelled` (`std::atomic<bool>{false}`) (`http_transport.h:25-26`), `last_write_`.
- **Invariants:** Both `started` and `cancelled` are monotone `false -> true`.

| From | Event / Guard | To | Action |
|---|---|---|---|
| `started=false` | chunked provider entry / `!started.exchange(true)` | `started=true` | Enter stream loop (`openai_chat_http.cpp:129`) |
| `cancelled=false` | `write()` / `!sink_.write(...)` | `cancelled=true` | `mark_cancelled()`, throw `ClientDisconnected` (`http_transport.cpp:102-108`) |
| `cancelled=false` | `poll()` / `!sink_.is_writable()` or heartbeat write fails | `cancelled=true` | `mark_cancelled()`, return `true` (`http_transport.cpp:114-124`) |

### 1.3 `MonitorEvents` & `ServiceObservations` (`src/serve/observations.h`, `src/serve/observations.cpp`)
- **States:** `MonitorEvents::closed_` (`bool`), `Subscription::closed_` (`std::atomic<bool>`), `ServiceObservations::requests_[id].preparing` (`bool`).
- **Invariants:** `closed_` flags are monotone `false -> true`. When `Subscription::closed_ == true`, `queue_` is empty and `queued_bytes_ == 0`.

### 1.4 `ToolStreamState` & Stream Encoders (`src/serve/tool_stream_state.h`, `openai_responses_response.cpp`, `anthropic_messages_response.cpp`)
- **States:** `Empty` -> `ActiveTool` (`calls_.back().status == InProgress`) <-> `BetweenTools` -> `Verified`.
- **Invariants:** `start(ev)` requires `ev.index == calls_.size()` and no active tool (`tool_stream_state.h:14-19`); `append(ev)` requires `calls_[ev.index].status == InProgress` (`:21-23`).

### 1.5 `OpenAIResponsesStore` (`src/serve/openai_responses_store.h`, `src/serve/openai_responses_store.cpp`)
- **Invariants:** `records_.size() == lru_.size() <= max_records_`, `current_bytes_ <= max_bytes_`, context DAG nodes are refcounted along parent chains.

---

## 2. Engine Request & Scheduler (`src/runtime/engine/`)

### 2.1 `EngineRequestState` (`src/runtime/engine/request_record.h`, `engine_schedule.inl`, `engine_execution.inl`, `engine_requests.inl`)
- **States (`request_record.h:126-136`):** `Waiting`, `Materializing`, `Prefill`, `Replay`, `Pausing`, `Paused`, `DecodeReady`, `ControlReady`, `ModelFinished`.
- **Invariants:**
  - `Waiting`: in `pending_`; `lane`, `sequence`, `residency` unset (`engine_core.h:243`).
  - `Materializing`: `materializing_->request == req`; absent from `pending_`, `paused_`, `slots_`.
  - `Prefill` / `Replay` / `DecodeReady` / `ControlReady`: resident in `slots_[lane->value]`, `sequence` and `residency` set.
  - `Pausing`: resident in `slots_[lane->value]` and `context_owner_ == req`.
  - `Paused`: in `paused_`, `suspended` set, `lane`/`residency`/`sequence` reset.
  - `ModelFinished`: terminal; `outstanding_` decremented once `response_done && consumer_released`.

| From | Event / Guard | To | Action |
|---|---|---|---|
| `(new)` | `EngineCore::submit` | `Waiting` | Increment `outstanding_`, push `pending_` (`engine_core.h:177-247`) |
| `Waiting` | `try_admit_one(false)` / `start_binding` | `Materializing` | Erase `pending_`, set `materializing_` (`engine_schedule.inl:921-936`) |
| `Materializing` | `resolve_context_progress` / `published` | `Replay` / `resume_phase` / `Prefill` | Set `slots_[lane]`, `sequence`, `residency` (`engine_schedule.inl:342-379`) |
| `Prefill` / `DecodeReady` / `ControlReady` | `commit_pending` / `!terminal` | `ControlReady` / `DecodeReady` | Based on `ContinuationAction` (`engine_execution.inl:225-245`) |
| `ControlReady` | `resolve_control` / `!fail_output` | `DecodeReady` | Commit control tokens (`engine_execution.inl:465-467`) |
| `Replay` | `poll_execution` (`ReplayProgress`) / `complete` | `resume_phase` | Increment `replay_restores`, emit `ReplayComplete` (`engine_execution.inl:564-569`) |
| `Prefill` / `Replay` / `DecodeReady` / `ControlReady` | `pause_resident` | `Pausing` | Save `resume_phase`, set `context_owner_` (`engine_schedule.inl:484-591`) |
| `Pausing` | `resolve_context_progress` / `published` | `Paused` | Move to `paused_`, clear slot (`engine_schedule.inl:391-402`) |
| `Paused` | `try_admit_one(true)` / `start_binding` | `Materializing` | Erase `paused_`, set `materializing_` (`engine_schedule.inl:918-928`) |
| Any active | `commit_pending` terminal / `cancel_active_requests` / `fail_all` | `ModelFinished` | Set `terminal_reason`/`terminal_error` |

### 2.2 `Scheduler` & `CycleStep` (`src/runtime/engine/scheduler.h`, `engine_schedule.inl`)
- **States:** `CycleStep::{Boundary, Control, Decode, Prefill, Complete}` (`engine_schedule.inl:1182-1231`).
- **Invariants:** `begin_cycle` runs only at `CycleStep::Boundary && !compute_pending()`. `progress_owner()` returns `service_order_.front()` iff `pressure_ && !service_order_.empty()`.

---

## 3. Executors, Worker Loop & Pool (`src/runtime/executor/`)

### 3.1 `ExecutionPool` (`src/runtime/executor/execution_pool.h`)
- **States:** `Free`, `Reserved`, `Submitted` (`execution_pool.h:122`).
- **Invariants:** `Free` has no active `ExecutionReservation` matching `slot.generation`; `Reserved` is owned by one `ExecutionReservation`; `Submitted` has `reservation.owner_ == nullptr`.

### 3.2 `InputTransfers` (`src/runtime/executor/input.h`, `input.cpp`)
- **States:** `Begin`, `Chunks`, `End`, `AwaitReady`, `Ready` (`input.h:39`).
- **Invariants:** `pending` caches unsent `wire::Message` across `try_send == false` backpressure retries, preserving `(phase, part, offset)`.

### 3.3 `LocalExecutor`, `DistributedExecutor` & `WorkerLoop` (`local_executor.h`, `distributed_executor.h`, `worker_loop.h`)
- **States:**
  - `LocalExecutor::Phase` / `WorkerLoop::Phase`: `Empty`, `Running`, `Decision`, `Result`, `Retiring`, `Discarding`.
  - `DistributedExecutor::Phase`: `Empty`, `Inputs`, `Running`, `Decision`, `Result`, `Retiring`, `Discarding`.
- **Invariants:**
  - `phase == Empty` iff slot is not `Submitted` in `ExecutionPool`.
  - `Context` frames never enter `Result`; they self-retire on `WorkerLoop` after `ResultReady`.
  - Once `Discarding`, late `DecisionNeeded` / `ResultReady` events must be ignored until `DeviceRetired` transitions to `Empty`.

---

## 4. Model Sessions, Speculative Controller & Frontend Parser (`src/models/`)

### 4.1 `qwen3_5` & `qwen4` Sessions (`src/models/qwen3_5/session/`, `src/models/qwen4/session/`)
- `qwen3_5`: `Lifecycle::{Empty, Binding, Prefilling, Replaying, Active, Pending, Finishable, Pausing}` (`internal.h:47-56`). At most one `context_operation_` and one `execution` active.
- `qwen4`: `Phase::{Prefill, Replay, Active, Pending, Finished}` (`internal.h:59`).

### 4.2 `ToolCallParser` (`src/models/common/qwen/frontend/tool_call_parser.cpp`)
- **States (`:220-230`):** `Text`, `Header`, `Parameters`, `ValueStart`, `Value`, `ToolClose`, `Between`, `Plain`, `Failed`.
- **Invariants:** `calls.back().status == InProgress` iff started in `Header` and not ended in `ToolClose` or `fail()`/`finish()`.

### 4.3 `SequenceSpeculativeState` (`src/models/common/speculative/controller.h`, `controller.cpp`)
- **State variables:** `attempts_[15]`, `accepts_[15]`, `last_target_top1_prob_`, `last_draft_confidences_[15]`, `last_draft_count_`.

---

## 5. Confirmed Invalid States & Prioritized Issues

| Issue | Priority | Location | Reachable Bug / Evidence | Status |
|---|---|---|---|---|
| **Issue 1A** | **P0** | `src/runtime/engine/engine_execution.inl:612-618` | `ReplayProgress` with both `capture_ready` and `complete`: `reserve_active_capture(request, Replay)` sets `post_capture_state = Replay`, then `replay->complete` sets `model_state = resume_phase`; when capture completes in `resolve_context_progress`, `model_state` is overwritten back to `Replay`. | **Fixed** (update `model_state` before `reserve_active_capture(request, request->model_state)`) |
| **Issue 1B** | **P0** | `src/runtime/engine/scheduler.h:435-445`, `engine_schedule.inl:467` | `preemption_candidates` and `pause_resident` do not check `!request->capture_pending`, allowing a request with a deferred capture (`has_context_operation() == false`) to be paused and resumed with stale `capture_pending` / `post_capture_state`. | **Fixed** (`!request->capture_pending` guard + regression test in `tests/runtime/test_scheduler.cpp`) |
| **Issue 2A** | **P0** | `src/runtime/executor/worker_loop.h:296-315`, `distributed_executor.h:525-545` | `WorkerLoop::consume(DecisionNeeded)` does not check `flight.phase == Phase::Discarding`, overwriting `Discarding -> Decision` so `DeviceRetired` throws `"worker retired an unresolved frame"`. `consume(ResultReady)` in both `WorkerLoop` and `DistributedExecutor` also lacks `phase == Phase::Running` guard. | **Fixed** (`Phase::Discarding` & `Phase::Running` guards added) |
| **Issue 2B** | **P0** | `src/runtime/executor/distributed_executor.h:103-112, 529-548` | `DistributedExecutor::supply()` / `DecisionConsumed` never clears `f.decision`, `f.consumed`, `f.consumed_published`, causing a second `DecisionNeeded` in the same execution to throw `"decision request arrived out of order"`; `DecisionConsumed` also lacked `Phase::Discarding` guard. | **Fixed** (clears `decision`/`consumed` after `DecisionConsumed` completes across owners + `Phase::Discarding` guard) |
| **Issue 2C** | **P0** | `src/runtime/executor/distributed_executor.h:135-145` | `DistributedExecutor::discard()` on `Context` frames after `Inputs` vs `WorkerLoop` self-retiring `Context` frames. | **Fixed** (matched `LocalExecutor::discard()` semantics; `WorkerLoop` guards late events) |
| **Issue 3A** | **P1** | `src/serve/openai_responses_response.cpp:399-425`, `anthropic_messages_response.cpp:303-307` | `OpenAIResponsesEventStream::reasoning_delta`/`content_delta` omit `reasoning_done`/`message_done` guards (emitting deltas after `output_item.done`). `AnthropicMessagesStream::content_delta` omits `!tool_indices_.empty()` guard. | **Fixed** (guards added + regression test in `tests/test_openai_responses.cpp`) |
| **Issue 3B** | **P1** | `src/serve/http_server.{h,cpp}`, `{openai_chat,openai_responses,anthropic_messages}_http.cpp` | `observations_.preparing()` runs before `service_->prepare()`, and `begin_request()` runs after `prepare()`, leaking `preparing=true` if an exception occurs before `begin_request()`. | **Fixed** (RAII `PreparingScope` automatically calls `observations_.rejected(id)` on unhandled exit) |
| **Issue 4A** | **P1** | `src/models/qwen3_5/session/session.cpp`, `qwen4/session/{checkpoints,commit}.cpp` | `qwen3_5` and `qwen4` `finish()`/`abort()` did not clear `pause_reservation_`; `qwen4` `start_pause` skipped `s.phase` validation when `pause_reservation` was populated (`host_victims` release is intentionally performed by `EngineCore::pause_resident` between `prepare_pause` and `start_pause`). | **Fixed** (`finish`/`abort` clear `pause_reservation_`; `qwen4::start_pause` validates `s.phase` first) |
| **Issue 4B** | **P1** | `src/models/common/speculative/controller.cpp:486-500` | `observe_speculative_round` with empty `draft_confidences` leaves stale `last_draft_confidences_` / `last_draft_count_` from an earlier round. | **Fixed** (`last_draft_count_ = 0` when empty + regression test in `tests/models/common/test_speculative_controller.cpp`) |
