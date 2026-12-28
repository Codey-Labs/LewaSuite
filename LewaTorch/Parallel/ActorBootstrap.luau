--!strict
--////////////////////////////////////////////////////////////////////
-- Parallel.ActorBootstrap  builds worker Actors idempotently at runtime
--
-- Worker Actors live as direct children of Parallel (named LewaTorchWorkerN)
-- so the worker program can use relative requires. Each Actor gets a clone
-- of the edit-time LewaTorchWorkerTemplate Script plus a fresh Outbox event.
-- Cloning (never writing Script.Source: that needs PluginOrOpenCloud
-- capability, which game servers lack) keeps dynamic worker counts working
-- in live experiences. Workers exist only at runtime; Shutdown removes
-- exactly those Actor instances. Play mode only: in Edit mode Ensure
-- errors and callers fall back to in-thread partitions.
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)

local Bootstrap = {}
local function isPlay(): boolean
    local ok, rs = pcall(function() return game:GetService("RunService") end)
    if not ok or rs == nil then return false end
    local ok2, running = pcall(function() return (rs :: RunService):IsRunning() end)
    return ok2 and running == true
end
local function ping(w: Types.ActorHandle, timeout: number): boolean
    local got: { boolean | string }? = nil
    local conn = w.outbox.Event:Connect(function(taskId: number | string, ok: boolean, payload: string)
        if taskId == "__ping" then got = { ok, payload } end
    end)
    -- A freshly parented Actor needs time to boot its isolated VM and bind
    -- the worker handler; a ping sent before then can be dropped. A freshly
    -- parented Actor can also briefly reject SendMessage until the engine
    -- registers it. Resend the ping every PING_RESEND seconds inside the
    -- budget so boot waits one resend interval instead of a full timeout.
    local PING_RESEND = 0.5
    local t0 = os.clock()
    local sent = false
    local lastSend = -math.huge
    local sendErr: string? = nil
    while got == nil and os.clock() - t0 < timeout do
        local now = os.clock()
        if now - lastSend >= PING_RESEND then
            local ok, err = pcall(function()
                w.actor:SendMessage("LewaTorchTask", "__ping", {id = "__ping", kernel = "__ping"})
            end)
            if ok then
                sent = true
            else
                sendErr = tostring(err)
            end
            lastSend = now
        end
        task.wait(0.05)
    end
    conn:Disconnect()
    if got ~= nil and got[1] == true and got[2] == "pong" then return true end
    if not sent then error("ActorBootstrap: send failed: " .. tostring(sendErr)) end
    return false
end
local function pingAll(handles: {Types.ActorHandle})
local aliveFlags: {[number]: boolean} = {}
local aliveErrors: {[number]: string} = {}
for idx, w in ipairs(handles) do
local ww = w
local ii = idx
task.spawn(function()
local alive = false
local lastErr: string? = nil
for _ = 1, 5 do
local okPing, pinged = pcall(ping, ww, 10)
if okPing and pinged == true then alive = true; break end
if not okPing then lastErr = tostring(pinged) end
task.wait(1)
end
if not alive and lastErr ~= nil then aliveErrors[ii] = lastErr end
aliveFlags[ii] = alive
end)
end
local t0 = os.clock()
while os.clock() - t0 < 90 do
local done = true
for idx = 1, #handles do
if aliveFlags[idx] == nil then done = false; break end
end
if done then break end
task.wait(0.2)
end
for idx = 1, #handles do
if aliveErrors[idx] ~= nil then
error("ActorBootstrap: worker ping failed: " .. tostring(idx) .. ": " .. (aliveErrors[idx] :: string))
end
assert(aliveFlags[idx] == true, "ActorBootstrap: worker silent: " .. tostring(idx))
end
end
function Bootstrap.EnsurePool(n: number): {Types.ActorHandle}
    assert(n >= 1, "ActorBootstrap: need at least 1 worker")
    if not isPlay() then error("ActorBootstrap: actors require play mode") end
    local t0 = os.clock()
    local home = script.Parent
    local have: {Actor} = {}
    for _, child in ipairs(home:GetChildren()) do
        if child:IsA("Actor") and string.match(child.Name, "^LewaTorchWorker%d+$") ~= nil then
            table.insert(have, child :: Actor)
        end
    end
    if #have == n then
            local handles: {Types.ActorHandle} = {}
            for i, actor in ipairs(have) do
                local outbox = actor:FindFirstChild("Outbox")
                assert(outbox ~= nil, "ActorBootstrap: worker missing events")
                table.insert(handles, {id = i, actor = actor, outbox = outbox :: BindableEvent})
            end
            pingAll(handles)
            print(string.format("[LewaTorch] actor pool ready: %d workers (reused) in %.1fs", #handles, os.clock() - t0))
            return handles
        else
            for _, child in ipairs(have) do child:Destroy() end
        end
    local template = home:FindFirstChild("LewaTorchWorkerTemplate")
    assert(template ~= nil and template:IsA("Script"), "ActorBootstrap: missing LewaTorchWorkerTemplate")
    local handles: {Types.ActorHandle} = {}
    for i = 1, n do
        local actor = Instance.new("Actor")
        actor.Name = "LewaTorchWorker" .. tostring(i)
        local outbox = Instance.new("BindableEvent")
        outbox.Name = "Outbox"
        outbox.Parent = actor
        local s = ((template :: Script):Clone() :: Script)
        s.Name = "LewaTorchWorker"
        s.Disabled = false
        s.Parent = actor
        actor.Parent = home
        assert(actor.Parent == home and actor:IsDescendantOf(game), "ActorBootstrap: actor did not attach")
        table.insert(handles, {id = i, actor = actor :: Actor, outbox = outbox :: BindableEvent})
    end
    pingAll(handles)
    print(string.format("[LewaTorch] actor pool ready: %d workers (created) in %.1fs", #handles, os.clock() - t0))
    return handles
end
function Bootstrap.Shutdown()
    local home = script.Parent
    for _, child in ipairs(home:GetChildren()) do
        if child:IsA("Actor") and string.match(child.Name, "^LewaTorchWorker%d+$") ~= nil then
            child:Destroy()
        end
    end
end
return Bootstrap
