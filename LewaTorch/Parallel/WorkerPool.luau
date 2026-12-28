--!strict
--////////////////////////////////////////////////////////////////////
-- Parallel.WorkerPool  round-robin Actor dispatch with ordered gather
--
-- Submit fans tasks out over ready workers and collects results in
-- submit order. Timeouts and missing results are loud errors so the
-- Scheduler can fall back to in-thread partitions. Stats() exposes how
-- work actually ran, so tests can assert real Actor usage in play mode.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)
local ActorBootstrap = require(script.Parent.ActorBootstrap)
local WorkerPool = {}
local pool: {Types.ActorHandle} = {}
local ready = false
local tasksRun = 0
local tasksSucceeded = 0
local lastError: string? = nil
-- Task 802: unique wire ids across concurrent Submits. Two threads can yield
-- inside Submit at the same time; reusing task.id (always 1..n per call) let
-- one Submit collect the other's outbox replies and corrupt its output.
local nextSubmitId = 0
-- Task 802: one owner of pool lifecycle. Ensure yields while workers boot,
-- so a second cold Ensure must wait instead of resetting the first pool;
-- Ensure/Reset/Clear also wait for or skip in-flight Submits.
local ensuring = false
local activeSubmits = 0
local function rawReset()
    pcall(function() ActorBootstrap.Shutdown() end)
    pool = {}
    ready = false
end
function WorkerPool.LastError(): string?
    return lastError
end
function WorkerPool.Ensure(n: number): boolean
    if ready and #pool == n then return true end
    while ensuring or activeSubmits > 0 do task.wait(0.05) end
    if ready and #pool == n then return true end
    ensuring = true
    rawReset()
    local ok, res = pcall(ActorBootstrap.EnsurePool, n)
    if not ok then
        lastError = tostring(res)
        ensuring = false
        return false
    end
    lastError = nil
    pool = res :: {Types.ActorHandle}
    ready = true
    ensuring = false
    return true
end
function WorkerPool.IsReady(): boolean
    return ready
end
function WorkerPool.Submit(tasks: {Types.ActorTask}, timeout: number?): {Types.ActorResult}
    assert(ready and #pool > 0, "WorkerPool not ready")
    if #tasks == 0 then return {} end
    activeSubmits += 1
    local limit = timeout or 120
    local results: {[number]: Types.ActorResult} = {}
    local expected: {[number]: boolean} = {}
    local sendIds: {number} = {}
    local pending = 0
    local conns: {RBXScriptConnection} = {}
    local function collect(taskId: number | string, ok: boolean, payload: string)
        -- Ignore string replies such as late "__ping" pongs and any reply
        -- that does not belong to this Submit (stale timed-out tasks).
        if type(taskId) ~= "number" then return end
        if expected[taskId] ~= true or results[taskId] ~= nil then return end
        results[taskId] = {ok = ok, payload = payload}
        pending -= 1
    end
    for _, w in ipairs(pool) do
        table.insert(conns, w.outbox.Event:Connect(function(taskId: number | string, ok: boolean, payload: string)
            collect(taskId, ok, payload)
        end))
    end
    local okSend, errSend = pcall(function()
        for i, task in ipairs(tasks) do
            nextSubmitId += 1
            local sendId = nextSubmitId
            sendIds[i] = sendId
            expected[sendId] = true
            local w = pool[((i - 1) % #pool) + 1]
            pending += 1
            w.actor:SendMessage("LewaTorchTask", sendId, task)
        end
    end)
    if not okSend then
        for _, c in ipairs(conns) do c:Disconnect() end
        activeSubmits -= 1
        error("WorkerPool: send failed: " .. tostring(errSend))
    end
    local t0 = os.clock()
    while pending > 0 do
        if os.clock() - t0 > limit then break end
        task.wait(0.05)
    end
    for _, c in ipairs(conns) do c:Disconnect() end
    if pending > 0 then
        activeSubmits -= 1
        error("WorkerPool: timeout waiting for " .. tostring(pending) .. " tasks")
    end
    activeSubmits -= 1
    local ordered: {Types.ActorResult} = {}
    for i = 1, #tasks do
        local r = results[sendIds[i]]
        assert(r ~= nil, "WorkerPool: missing result")
        ordered[i] = r
    end
    local succeeded = 0
    for _, r in ipairs(ordered) do if r.ok then succeeded += 1 end end
    tasksRun += #tasks
    tasksSucceeded += succeeded
    return ordered
end
function WorkerPool.Stats(): {ready: boolean, workers: number, tasksRun: number, tasksSucceeded: number}
    return {ready = ready, workers = #pool, tasksRun = tasksRun, tasksSucceeded = tasksSucceeded}
end
function WorkerPool.Reset()
    if ensuring or activeSubmits > 0 then return end
    rawReset()
end
function WorkerPool.Clear(): number
    if ensuring or activeSubmits > 0 then return 0 end
    local n = #pool
    rawReset()
    tasksRun = 0
    tasksSucceeded = 0
    lastError = nil
    return n
end
return WorkerPool