--!optimize 2
-- Client-side runner script
local runnerModule = script.Parent:WaitForChild("RunnerModule") :: ModuleScript
local runner = require(runnerModule)

runner()