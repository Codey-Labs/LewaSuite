--!strict
--////////////////////////////////////////////////////////////////////
-- Parallel.Worker  per-actor handle: identity plus messaging endpoints
--////////////////////////////////////////////////////////////////////
local Types = require(script.Parent.Parent.Types)

type WorkerState = { id: number, actor: Actor, inbox: BindableEvent, outbox: BindableEvent, tasks: number }

local Worker = {}
Worker.__index = Worker
function Worker.new(id: number, actor: Actor, inbox: BindableEvent, outbox: BindableEvent): WorkerState
    return setmetatable({id = id, actor = actor, inbox = inbox, outbox = outbox, tasks = 0}, Worker) :: WorkerState
end
function Worker:Submit(taskId: number, task: Types.ActorTask)
    local selfState = self :: WorkerState
    selfState.inbox:Fire(taskId, task)
    selfState.tasks += 1
end
return Worker
