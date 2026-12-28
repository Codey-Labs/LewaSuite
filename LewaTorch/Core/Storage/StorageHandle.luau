--!strict
--////////////////////////////////////////////////////////////////////
-- Storage.StorageHandle  refcounted handle
--////////////////////////////////////////////////////////////////////

local Types = require(script.Parent.Parent.Parent.Types)
type Storage = Types.Storage

local StorageHandle = {}
StorageHandle.__index = StorageHandle

export type StorageHandle = typeof(setmetatable({} :: {
    storage: Storage,
    _refCount: number,
}, StorageHandle))

function StorageHandle.new(storage: Storage): StorageHandle
    local self = setmetatable({
        storage = storage,
        _refCount = 1,
        _hver = 0,
    }, StorageHandle)
    return self
end

function StorageHandle:Retain()
    self._refCount += 1
end

function StorageHandle:Release()
    self._refCount -= 1
    assert(self._refCount >= 0, "StorageHandle:Release refcount negative")
    -- Task 174di: on the last release, hand large storages back to the Allocator pool so the
    -- next same-size allocation reuses the buffer instead of waiting for a GC that Studio will
    -- not run on demand (collectgarbage("collect") is refused in Roblox).
    if self._refCount == 0 then
        local ok, Allocator = pcall(require, script.Parent.Allocator)
        if ok and type(Allocator.Release) == "function" then
            Allocator.Release(self.storage)
        end
    end
end

function StorageHandle:GetRefCount(): number
    return self._refCount
end

function StorageHandle:GetStorage(): Storage
    return self.storage
end

return StorageHandle
