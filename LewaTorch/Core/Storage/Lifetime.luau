--!strict
--////////////////////////////////////////////////////////////////////
-- Storage.Lifetime  ref tracking (stub but correct)
--////////////////////////////////////////////////////////////////////
local Lifetime = {}
function Lifetime.Retain(handle) handle:Retain() end
function Lifetime.Release(handle) handle:Release() end
return Lifetime
