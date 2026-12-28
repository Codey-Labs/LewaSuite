--!strict
--////////////////////////////////////////////////////////////////////
-- Parallel.Backend  routes via Scheduler
--////////////////////////////////////////////////////////////////////
local Scheduler = require(script.Parent.Scheduler)
local Backend = {}
function Backend.Execute(kernel, ctx)
    Scheduler.Execute(kernel, ctx)
end
return Backend
