--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Serialization.Version
--////////////////////////////////////////////////////////////////////
local Mod = {}
function Mod.Save(tensor) return tensor:to_buffer() end
function Mod.Load(buffer, shape) local Tensor=require(game.Workspace.LewaTorch.Core.Tensor.Tensor); local t=Tensor.new(shape); local n=t.numel; for i=0,n-1 do local v=buffer.readf64 and buffer.readf64(buffer, i*8) or 0; t:set_({i+1}, v) end; return t end
function Mod.Version() return "6.0.0" end
return Mod
