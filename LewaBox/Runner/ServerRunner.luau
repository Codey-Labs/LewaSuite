--!optimize 2
-- Server-side runner script
local runnerModule = script:WaitForChild("RunnerModule") :: ModuleScript
local runner = require(runnerModule)

runner()