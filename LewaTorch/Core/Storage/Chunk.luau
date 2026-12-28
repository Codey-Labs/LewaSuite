--!strict
--!optimize 2
--////////////////////////////////////////////////////////////////////
-- Storage.Chunk
--////////////////////////////////////////////////////////////////////

local Chunk = {}
Chunk.__index = Chunk

export type Chunk = typeof(setmetatable({} :: {
    buffer: buffer,
    byteSize: number,
    index: number,
}, Chunk))

function Chunk.new(index: number, byteSize: number): Chunk
    assert(index >= 1, "Chunk index must be >= 1")
    assert(byteSize > 0 and byteSize % 8 == 0 or byteSize > 0, "Chunk size must be > 0 (multiple of 8 recommended)")
    local self: Chunk = setmetatable({
        buffer = buffer.create(byteSize),
        byteSize = byteSize,
        index = index,
    }, Chunk)
    return self
end

function Chunk:GetBuffer(): buffer
    return self.buffer
end

function Chunk:GetByteSize(): number
    return self.byteSize
end

function Chunk:GetIndex(): number
    return self.index
end

return Chunk
